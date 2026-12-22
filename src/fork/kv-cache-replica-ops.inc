// part of llama-kv-cache.cpp, included there

ggml_tensor * llama_kv_cache::get_k_replica(ggml_context * ctx, int32_t ir, uint32_t n_kv, const slot_info & sinfo) const {
    const auto & rep = replicas.at(ir);

    return get_k_view(ctx, rep.k, rep.il, n_kv, sinfo);
}

ggml_tensor * llama_kv_cache::get_v_replica(ggml_context * ctx, int32_t ir, uint32_t n_kv, const slot_info & sinfo) const {
    const auto & rep = replicas.at(ir);

    return get_v_view(ctx, rep.v, rep.il, n_kv, sinfo);
}

ggml_tensor * llama_kv_cache::cpy_k_replica(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t ir) const {
    return cpy_k_into(ctx, replicas.at(ir).k, k_cur, k_idxs);
}

ggml_tensor * llama_kv_cache::cpy_v_replica(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t ir) const {
    return cpy_v_into(ctx, replicas.at(ir).v, v_cur, v_idxs);
}

void llama_kv_cache::sync_replicas(uint32_t strm, uint32_t r0, uint32_t r1) {
    std::vector<uint8_t> buf;

    // a transposed V keeps one column per embedding element, so its rows are not contiguous and the whole stream is copied
    const auto sync = [&](const ggml_tensor * src, ggml_tensor * dst, bool whole) {
        if (!src || !dst || r1 <= r0) {
            return;
        }
        const size_t offs = whole ? 0 : r0*src->nb[1];
        const size_t size = whole ? ggml_nbytes(src) : (r1 - r0)*src->nb[1];
        buf.resize(size);
        ggml_backend_tensor_get(src, buf.data(), offs, size);
        ggml_backend_tensor_set(dst, buf.data(), offs, size);
    };

    for (const auto & rep : replicas) {
        const auto & owner = layers[map_layer_ids.at(rep.il)];

        sync(owner.k_stream[strm], rep.k_stream[strm], false);
        sync(owner.v_stream[strm], rep.v_stream[strm], v_trans);
    }
}
