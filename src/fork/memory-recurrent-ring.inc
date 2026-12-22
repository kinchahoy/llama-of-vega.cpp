// part of llama-memory-recurrent.cpp, included there

void llama_memory_recurrent::reset_ring(llama_seq_id seq_id) {
    auto reset_one = [&](size_t i) {
        plane_head[i]  = 0;
        valid_depth[i] = 1;
        ring_valid[i]  = true;
        rs_idx[i]      = 0;
        rs_target[i]   = -1;
        pass_touched[i] = false;
    };

    if (seq_id < 0) {
        for (size_t i = 0; i < rs_idx.size(); ++i) {
            reset_one(i);
        }
        pass_staged = false;
        return;
    }

    GGML_ASSERT((size_t) seq_id < rs_idx.size());
    reset_one((size_t) seq_id);
    pass_staged = std::any_of(pass_touched.begin(), pass_touched.end(), [](bool touched) { return touched; });
}

void llama_memory_recurrent::stage_rs_seq(llama_seq_id seq_id) {
    if (!ring_enabled || seq_id < 0) {
        return;
    }

    GGML_ASSERT((size_t) seq_id < ring_valid.size());
    GGML_ASSERT(ring_valid[seq_id] && "using an invalid recurrent snapshot ring");

    if (!pass_staged) {
        std::fill(pass_touched.begin(), pass_touched.end(), false);
        pass_staged = true;
    }
    pass_touched[seq_id] = true;
}

void llama_memory_recurrent::finish_rs_pass(bool success) {
    if (!pass_staged) {
        return;
    }

    if (!success) {
        size_t n_invalid = 0;
        for (size_t i = 0; i < pass_touched.size(); ++i) {
            if (!pass_touched[i]) {
                continue;
            }
            ring_valid[i]  = false;
            valid_depth[i] = 0;
            rs_idx[i]      = 0;
            rs_target[i]   = -1;
            ++n_invalid;
        }
        LLAMA_LOG_ERROR("%s: graph compute failed; invalidated %zu recurrent snapshot ring sequence(s)\n",
                __func__, n_invalid);
    }

    std::fill(pass_touched.begin(), pass_touched.end(), false);
    pass_staged = false;
}

void llama_memory_recurrent::advance_planes(llama_seq_id seq_id, uint32_t n_new) {
    if (!ring_enabled || seq_id < 0 || (size_t) seq_id >= plane_head.size() || n_new == 0) {
        return;
    }

    stage_rs_seq(seq_id);

    const uint32_t n_ring = n_planes();
    n_new = std::min(n_new, n_ring);
    plane_head[seq_id] = (plane_head[seq_id] + n_ring - n_new % n_ring) % n_ring;
    valid_depth[seq_id] = std::min(n_ring, valid_depth[seq_id] + n_new);
}

void llama_memory_recurrent_context::plan_snapshot_writes(
        int32_t * dst, uint32_t n_seqs, uint32_t n_snap) const {
    GGML_ASSERT(mem->ring_enabled);
    GGML_ASSERT(dst != nullptr);
    GGML_ASSERT(n_snap > 0 && n_snap <= mem->n_planes());
    GGML_ASSERT(mem->head + n_seqs <= mem->cells.size());

    for (uint32_t j = 0; j < n_seqs; ++j) {
        const uint32_t cell_idx = mem->head + j;
        GGML_ASSERT(!mem->cells[cell_idx].seq_id.empty());
        const llama_seq_id seq = *mem->cells[cell_idx].seq_id.begin();
        GGML_ASSERT(seq >= 0 && (size_t) seq < mem->plane_head.size());

        mem->advance_planes(seq, n_snap);
        const uint32_t head = mem->plane_head[seq];
        for (uint32_t snap = 0; snap < n_snap; ++snap) {
            const uint32_t plane = (head + snap) % mem->n_planes();
            dst[j + n_seqs * snap] = (int32_t) (plane * mem->size + cell_idx);
        }
    }
}
