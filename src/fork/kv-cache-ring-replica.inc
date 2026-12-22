// part of llama-kv-cache.cpp, included there

uint32_t llama_kv_cache::get_n_kv_pos_contiguous(const slot_info & sinfo, const llama_ubatch & ubatch, uint32_t * out_ring_q0_p1) const {
    if (out_ring_q0_p1) {
        *out_ring_q0_p1 = 0;
    }
    if (sinfo.n_stream() != 1 || ubatch.n_seqs_unq != 1 || ubatch.n_tokens == 0 ||
        ubatch.pos == nullptr || ubatch.n_seq_id == nullptr ||
        ubatch.seq_id == nullptr || ubatch.seq_id[0] == nullptr) {
        return 0;
    }

    const llama_seq_id seq_id = ubatch.seq_id[0][0];
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return 0;
    }

    const uint32_t stream = seq_to_stream[seq_id];
    if (sinfo.strm[0] < 0 || (uint32_t) sinfo.strm[0] != stream || stream >= v_cells.size()) {
        return 0;
    }

    const auto & cells = v_cells[stream];
    const llama_pos pos_min = cells.seq_pos_min(seq_id);
    const llama_pos pos_max = cells.seq_pos_max(seq_id);

    if (pos_min < 0 || pos_max < pos_min) {
        return 0;
    }
    const uint64_t n_pos64 = (uint64_t) (pos_max - pos_min) + 1;
    if (n_pos64 < ubatch.n_tokens || n_pos64 > cells.size()) {
        return 0;
    }
    const uint32_t n_pos = (uint32_t) n_pos64;

    // the banded op aligns Q to the tail of K: the ubatch must be that monotonic tail, else dense bias
    const llama_pos pos_start = pos_max + 1 - ubatch.n_tokens;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.pos[i] != pos_start + (llama_pos) i ||
            ubatch.n_seq_id[i] < 1 || ubatch.seq_id[i] == nullptr || ubatch.seq_id[i][0] != seq_id) {
            return 0;
        }
    }

    // locate cell c0 holding pos_min for seq_id
    uint32_t c0 = cells.size();
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.is_empty(i) && cells.pos_get(i) == pos_min && cells.seq_has(i, seq_id)) {
            c0 = i;
            break;
        }
    }
    if (c0 == cells.size()) {
        return 0;
    }

    // Case 1: unwrapped contiguous run c0 .. c0 + n_pos - 1 (covers both pos_min == 0 and evicted SWA prefixes)
    if ((uint64_t) c0 + n_pos <= cells.size()) {
        for (uint32_t d = 0; d < n_pos; ++d) {
            const uint32_t i = c0 + d;
            if (cells.is_empty(i) || cells.pos_get(i) != pos_min + (llama_pos) d || !cells.seq_has(i, seq_id)) {
                return 0;
            }
        }
        return c0 + n_pos;
    }

    // Case 2: cyclic ring-wrapped SWA run (c0 + d) % R; requires caller to opt in via out_ring_q0_p1
    if (out_ring_q0_p1 == nullptr) {
        return 0;
    }
    const uint32_t R = cells.size();
    for (uint32_t d = 0; d < n_pos; ++d) {
        const uint32_t i = (c0 + d) % R;
        if (cells.is_empty(i) || cells.pos_get(i) != pos_min + (llama_pos) d || !cells.seq_has(i, seq_id)) {
            return 0;
        }
    }
    const uint32_t c_q0 = (uint32_t) (((uint64_t) c0 + (uint64_t) (pos_start - pos_min)) % R);
    *out_ring_q0_p1 = c_q0 + 1;
    return R;
}

bool llama_kv_cache::has_replicas() const {
    return !replicas.empty();
}

int32_t llama_kv_cache::get_replica_id(int32_t il) const {
    const auto it = map_replica_ids.find(il);

    return it == map_replica_ids.end() ? -1 : it->second;
}

int32_t llama_kv_cache::get_replica_owner(int32_t ir) const {
    return (int32_t) replicas.at(ir).il;
}

std::vector<ggml_tensor *> llama_kv_cache::get_k_replica_storage() const {
    std::vector<ggml_tensor *> res;
    res.reserve(replicas.size());

    for (const auto & rep : replicas) {
        res.push_back(rep.k);
    }

    return res;
}
