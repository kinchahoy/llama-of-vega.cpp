// part of speculative.cpp, included there

// Build the MTP draft KV for the whole prompt in one pass, after the target prefill
// completed. The target pre-norm hidden for every prompt position is already in
// prefill_accum (filled async during prefill via the context accum buffer). A single
// synchronize drains those copies, then each buffered prompt chunk is mirrored into
// ctx_dft exactly as the per-chunk path would have, producing an identical draft KV.
bool common_speculative_impl_draft_mtp::finish_deferred_prefill() {
    auto * ctx_tgt = this->params.ctx_tgt;
    auto * ctx_dft = this->params.ctx_dft;

    // one synchronize drains the accumulated async pre-norm copies and returns the base
    const float * base = llama_get_embeddings_pre_norm_accum(ctx_tgt);

    // Phase 2b: the replay only needs the head's prompt K/V stored (its attention/FFN/logits
    // output is discarded - verify_h/pending_h come from the trunk hidden). Arm KV-only on the
    // draft context so graph_mtp builds the cheap store-only graph. Disabled by setting
    // LLAMA_MTP_NO_KV_ONLY (escape hatch). Cleared after the replay so generation drafting (which
    // needs the head logits) uses the full graph.
    const bool kv_only = ctx_dft && getenv("LLAMA_MTP_NO_KV_ONLY") == nullptr;
    if (kv_only) {
        llama_set_mtp_prefill_kv_only(ctx_dft, true);
    }

    bool ok = base != nullptr || prefill_chunks.empty();
    const size_t hidden_cap = llama_n_ctx(ctx_tgt);
    std::vector<float> hidden_scratch;
    if (base != nullptr) {
        for (auto & ch : prefill_chunks) {
            const int32_t nt = (int32_t) ch.tok.size();
            if (nt <= 0) {
                continue;
            }

            bool contiguous = ch.pos[0] >= 0 && (size_t) ch.pos[0] < hidden_cap;
            for (int32_t i = 1; i < nt; ++i) {
                contiguous = contiguous && ch.pos[i] == ch.pos[0] + i &&
                    (size_t) ch.pos[i] < hidden_cap;
            }

            const float * h_tgt = nullptr;
            if (contiguous) {
                h_tgt = base + (size_t) ch.pos[0] * n_embd;
            } else {
                hidden_scratch.resize((size_t) nt * n_embd);
                for (int32_t i = 0; i < nt; ++i) {
                    if (ch.pos[i] < 0 || (size_t) ch.pos[i] >= hidden_cap) {
                        ok = false;
                        break;
                    }
                    std::memcpy(hidden_scratch.data() + (size_t) i * n_embd,
                                base + (size_t) ch.pos[i] * n_embd,
                                (size_t) n_embd * sizeof(float));
                }
                h_tgt = hidden_scratch.data();
            }

            if (!ok || !process_decode(nt, ch.tok.data(), ch.pos.data(), ch.seq.data(), h_tgt)) {
                ok = false;
                break;
            }
        }
    }

    if (kv_only) {
        llama_set_mtp_prefill_kv_only(ctx_dft, false);
    }

    prefill_chunks.clear();
    llama_set_embeddings_pre_norm_accum(ctx_tgt, 0); // disable and free the pinned buffer
    prefill_accum_base = nullptr;
    prefilling = false;
    return ok;
}

void common_speculative_impl_draft_mtp::finish_lazy_prefill() {
    if (!lazy_begun) {
        return;
    }
    lazy_begun = false;
    if (deferred_prefill && prefilling && !finish_deferred_prefill()) {
        deferred_prefill_failed = true;
        SPC_ERR("%s", "deferred MTP prefill replay failed; disabling MTP drafts\n");
    }
}
