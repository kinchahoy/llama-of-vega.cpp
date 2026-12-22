// part of speculative.cpp, included there

// Replay the first `count` deferred prompt chunks: bound the wait to the rows
// being read (per-ubatch readiness events, falling back to a full target
// synchronize), then the same per-chunk encode+inject sequence as the eager
// path, reading the tap rows from the position-indexed accum. Chunk sizes and
// order are preserved, so the draft KV content is identical. With count <
// pending.size() (the lag-one path) the target keeps computing the newest
// chunk while the draft works.
bool common_speculative_impl_draft_dflash::flush_pending_upto(size_t count) {
    if (!replay_join()) {
        return false;
    }
    count = std::min(count, pending.size());
    if (count == 0) {
        return true;
    }
    auto * ctx_tgt = params.ctx_tgt;

    // The replay exists to give the draft a KV cache over the prompt, but the
    // draft only proposes a few tokens ahead and attends causally, so rows far
    // behind the head contribute little. Encoding all of them is the single
    // largest cost the drafter adds to prefill and it grows with the prompt.
    // Keep the newest window and drop the rest: the draft then sees a sliding
    // context instead of the whole prompt. Positions stay absolute, so the
    // skipped span is simply absent from its cache rather than misaligned.
    // 0 keeps every row. Default 4096: on Qwen3.8 DFlash2 with 8-12k prompts it kept acceptance
    // (2.90 -> 2.90, 2.98 -> 2.95) and cut the replay that lands in the first draft.
    constexpr int32_t draft_window = 4096;
    if (count > 1 && n_seq == 1) {
        const auto & newest = pending[count - 1];
        const llama_pos keep_from = newest.p0 + newest.n - draft_window;
        size_t drop = 0;
        while (drop + 1 < count && pending[drop].p0 + pending[drop].n <= keep_from) {
            drop++;
        }
        if (drop > 0) {
            pending.erase(pending.begin(), pending.begin() + drop);
            count -= drop;
        }
        // trim the oldest kept chunk to the window; the accum is position indexed
        auto & first = pending.front();
        if (first.p0 < keep_from && keep_from < first.p0 + first.n) {
            first.n  -= keep_from - first.p0;
            first.p0  = keep_from;
        }
    }

    // one wait covers every chunk in scope - stream order means the event of
    // the last one implies all earlier rows have arrived
    {
        common_time_meas tm_tgtsync(t_pp_tgtsync_us, !gen_perf);
        const auto & last = pending[count - 1];
        if (!llama_layer_inp_accum_wait_epoch(ctx_tgt, last.epoch)) {
            llama_synchronize(ctx_tgt);
        }
    }

    std::vector<pending_chunk> chunks(pending.begin(), pending.begin() + count);
    std::vector<std::vector<const float *>> accums;
    for (const auto & pc : chunks) {
        accums.push_back(accum_ptrs(pc));
    }
    pending.erase(pending.begin(), pending.begin() + count);
    return replay_chunks(chunks, accums);
}

// gather the tap rows of each chunk and run the fused encode + inject decode on the draft
bool common_speculative_impl_draft_dflash::replay_chunks(const std::vector<pending_chunk> & chunks, const std::vector<std::vector<const float *>> & accums) {
    auto * ctx_dft = params.ctx_dft;
    // One fused decode per chunk. Upstream folds the DFlash encode into the
    // injecting decode, so the old split - all encodes, then all injects - has
    // nothing left to separate. That grouping existed only because alternating
    // llama_encode and llama_decode on the draft context swapped its graph every
    // call and re-allocated (measured inject 48 -> 1112 ms). With a single call
    // type per chunk the graph stays warm by construction.
    for (size_t c = 0; c < chunks.size(); ++c) {
        const auto & pc    = chunks[c];
        const auto & accum = accums[c];

        // gather straight into the inject batch at n_embd_enc - the features are
        // the fused decode's input, so there is no draft-width hidden state to
        // stage between an encode and an inject
        features_buf.resize((size_t) pc.n * n_embd_enc);
        {
            common_time_meas tm_gather(t_pp_gather_us, !gen_perf);
            for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                for (int32_t i = 0; i < pc.n; ++i) {
                    float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                    const float * src = accum[k] + (size_t) ((pc.p0 + i) % accum_cap) * n_embd_tgt;
                    std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                }
            }
        }

        batch_inject.clear();
        for (int32_t i = 0; i < pc.n; ++i) {
            // deferred chunks are contiguous by construction: they were recorded
            // only after process() checked pos[rows[...]] ran p0, p0+1, ... so the
            // absolute position is p0 + i and needs no rows[] lookup here
            const llama_pos p = pc.p0 + i;
            const llama_pos pos_arr[4] = { p, p, p, 0 };
            batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, pc.seq_id, false);
        }

        int32_t rc;
        {
            // fused encode + inject
            common_time_meas tm_inject(t_pp_inject_us, !gen_perf);
            rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
        }
        if (rc != 0) {
            LOG_ERR("%s: deferred llama_decode(ctx_dft) failed rc=%d (n_tokens=%d, p0=%d)\n",
                    __func__, rc, (int) pc.n, (int) pc.p0);
            return false;
        }
        store_context_features(pc.seq_id, pc.n);
    }

    return true;
}

bool common_speculative_impl_draft_dflash::flush_pending() {
    if (swa_bound > 0) {
        if (!replay_join()) {
            return false;
        }
        trim_pending();
        // a trimmed prompt leaves a gap behind the cached rows, and all of those are out of the window
        auto * mem = llama_get_memory(params.ctx_dft);
        std::vector<bool> seen(n_seq, false);
        for (const auto & pc : pending) {
            if (seen[pc.seq_id]) {
                continue;
            }
            seen[pc.seq_id] = true;
            const llama_pos p_last = llama_memory_seq_pos_max(mem, pc.seq_id);
            if (p_last >= 0 && pc.p0 > p_last + 1) {
                llama_memory_seq_rm(mem, pc.seq_id, -1, -1);
            }
        }
    }
    return flush_pending_upto(pending.size());
}

// drop the deferred rows that are out of the draft window
void common_speculative_impl_draft_dflash::trim_pending() {
    std::vector<llama_pos> keep_from(n_seq, 0);
    for (const auto & pc : pending) {
        keep_from[pc.seq_id] = std::max(keep_from[pc.seq_id], pc.p0 + pc.n - swa_bound);
    }
    for (auto & pc : pending) {
        const llama_pos n_drop = std::min(std::max(keep_from[pc.seq_id] - pc.p0, 0), pc.n);
        pc.p0 += n_drop;
        pc.n  -= n_drop;
    }
    pending.erase(std::remove_if(pending.begin(), pending.end(), [](const pending_chunk & pc) { return pc.n == 0; }), pending.end());
}
