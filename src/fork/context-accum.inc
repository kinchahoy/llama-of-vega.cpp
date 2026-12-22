// part of llama-context.cpp, included there

float * llama_context::set_embeddings_pre_norm_accum(int32_t n_tokens_cap) {
    if (buf_pre_norm_accum != nullptr) {
        synchronize();
    }
    if (n_tokens_cap <= 0) {
        buf_pre_norm_accum.reset();
        embd_pre_norm_accum      = nullptr;
        embd_pre_norm_accum_size = 0;
        return nullptr;
    }

    const uint32_t n_embd   = model.hparams.n_embd_nextn(); // match the t_h_nextn extract stride
    const size_t   nfloats  = (size_t) n_tokens_cap * n_embd;
    const size_t   nbytes   = nfloats * sizeof(float);

    // Pinned host buffer so the per-chunk pre-norm D2H stays truly asynchronous (a D2H
    // into pageable memory blocks the stream). Same buffer type as the output buffer.
    auto * buft = ggml_backend_cpu_buffer_type();
    auto * output_dev = model.dev_output();
    auto * host_buft  = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
    if (host_buft) {
        buft = host_buft;
    }

    buf_pre_norm_accum.reset(ggml_backend_buft_alloc_buffer(buft, nbytes));
    if (buf_pre_norm_accum == nullptr) {
        LLAMA_LOG_ERROR("%s: failed to allocate pre-norm accum buffer of size %.2f MiB\n",
                __func__, nbytes / (1024.0 * 1024.0));
        embd_pre_norm_accum      = nullptr;
        embd_pre_norm_accum_size = 0;
        return nullptr;
    }

    // Clear so any prompt position that is not extracted (e.g. served from the prompt
    // cache without a fresh decode) reads as zero rather than garbage / NaN, which would
    // otherwise poison the draft and trip the non-finite fallback.
    ggml_backend_buffer_clear(buf_pre_norm_accum.get(), 0);

    embd_pre_norm_accum      = (float *) ggml_backend_buffer_get_base(buf_pre_norm_accum.get());
    embd_pre_norm_accum_size = nfloats;
    embd_pre_norm_accum_ub   = 0;
    return embd_pre_norm_accum;
}

float * llama_context::get_embeddings_pre_norm_accum() {
    synchronize();
    return embd_pre_norm_accum;
}

float * llama_context::set_embeddings_layer_inp_accum(int32_t n_tokens_cap) {
    if (buf_layer_inp_accum != nullptr) {
        synchronize();
    }
    buf_layer_inp_accum.reset();
    layer_inp_accum     = nullptr;
    layer_inp_accum_cap = 0;
    layer_inp_accum_n_seq = 0;
    layer_inp_accum_idx.assign(cparams.embeddings_layer_inp.size(), -1);
    layer_inp_accum_row_epoch.clear();
    layer_inp_accum_row_pos.clear();
    layer_inp_accum_epoch = 0;
    tap_readback_waits.clear();
    layer_inp_accum_events_free();

    if (n_tokens_cap <= 0) {
        return nullptr;
    }

    int32_t n_regions = 0;
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il]) {
            layer_inp_accum_idx[il] = n_regions++;
        }
    }
    if (n_regions == 0) {
        return nullptr;
    }

    const uint32_t n_embd  = model.hparams.n_embd; // matches the t_layer_inp row stride
    const int32_t  n_seq   = (int32_t) cparams.n_seq_max;
    const size_t   nfloats = (size_t) n_regions * n_seq * n_tokens_cap * n_embd;
    const size_t   nbytes  = nfloats * sizeof(float);

    // Pinned host buffer so the per-ubatch tap D2H stays truly asynchronous (a D2H
    // into pageable memory blocks the stream). Same buffer type as the output buffer.
    auto * buft = ggml_backend_cpu_buffer_type();
    auto * output_dev = model.dev_output();
    auto * host_buft  = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
    if (host_buft) {
        buft = host_buft;
    }

    buf_layer_inp_accum.reset(ggml_backend_buft_alloc_buffer(buft, nbytes));
    if (buf_layer_inp_accum == nullptr) {
        LLAMA_LOG_ERROR("%s: failed to allocate layer-inp accum buffer of size %.2f MiB\n",
                __func__, nbytes / (1024.0 * 1024.0));
        layer_inp_accum_idx.assign(cparams.embeddings_layer_inp.size(), -1);
        return nullptr;
    }

    LLAMA_LOG_INFO("%s: layer-inp accum: %d regions x %d seq x %d tokens, %.2f MiB pinned\n",
            __func__, n_regions, n_seq, n_tokens_cap, nbytes / (1024.0 * 1024.0));

    // Clear so any prompt position that is never extracted (e.g. served from the
    // prompt cache without a fresh decode) reads as zero rather than garbage.
    ggml_backend_buffer_clear(buf_layer_inp_accum.get(), 0);

    layer_inp_accum     = (float *) ggml_backend_buffer_get_base(buf_layer_inp_accum.get());
    layer_inp_accum_cap = n_tokens_cap;
    layer_inp_accum_n_seq = n_seq;
    layer_inp_accum_ub  = 0;
    layer_inp_accum_row_epoch.assign((size_t) n_seq * n_tokens_cap, 0);
    layer_inp_accum_row_pos.assign((size_t) n_seq * n_tokens_cap, -1);
    return layer_inp_accum;
}

const float * llama_context::get_embeddings_layer_inp_accum_seq(uint32_t lid, llama_seq_id seq_id) {
    if (!layer_inp_accum || lid >= layer_inp_accum_idx.size() || layer_inp_accum_idx[lid] < 0) {
        return nullptr;
    }
    if (seq_id < 0 || seq_id >= layer_inp_accum_n_seq) {
        return nullptr;
    }
    const uint32_t n_embd = model.hparams.n_embd;
    const size_t region_seq = (size_t) layer_inp_accum_idx[lid] * layer_inp_accum_n_seq + seq_id;
    return layer_inp_accum + region_seq * layer_inp_accum_cap * n_embd;
}

uint64_t llama_context::layer_inp_accum_span_epoch(
        llama_seq_id seq_id, llama_pos p0, int32_t n_tokens) const {
    if (seq_id < 0 || seq_id >= layer_inp_accum_n_seq || p0 < 0 || n_tokens <= 0 ||
            n_tokens > layer_inp_accum_cap) {
        return 0;
    }

    uint64_t epoch = 0;
    const size_t offset = (size_t) seq_id * layer_inp_accum_cap;
    for (int32_t i = 0; i < n_tokens; ++i) {
        const size_t   row       = offset + (p0 + i) % layer_inp_accum_cap;
        const uint64_t row_epoch = layer_inp_accum_row_epoch[row];
        if (row_epoch == 0 || layer_inp_accum_row_pos[row] != p0 + i) {
            return 0;
        }
        epoch = std::max(epoch, row_epoch);
    }
    return epoch;
}

void llama_context::layer_inp_accum_events_free() {
    for (auto & ev : layer_inp_accum_events) {
        for (auto & backend_ev : ev.events) {
            if (backend_ev.event) {
                ggml_backend_event_free(backend_ev.event);
            }
        }
        ev.events.clear();
    }
    layer_inp_accum_events.clear();
    layer_inp_accum_ev_next = 0;
}

bool llama_context::layer_inp_accum_wait_epoch(uint64_t epoch) {
    if (epoch == 0) {
        return false;
    }
    const layer_inp_accum_ev * best = nullptr;
    for (const auto & ev : layer_inp_accum_events) {
        if (!ev.events.empty() && ev.epoch >= epoch && (!best || ev.epoch < best->epoch)) {
            best = &ev;
        }
    }
    if (!best) {
        return false;
    }
    for (const auto & backend_ev : best->events) {
        ggml_backend_event_synchronize(backend_ev.event);
    }
    return true;
}

bool llama_context::layer_inp_accum_ready_epoch(uint64_t epoch) {
    if (epoch == 0) {
        return false;
    }
    for (const auto & ev : layer_inp_accum_events) {
        if (ev.events.empty() || ev.epoch < epoch) {
            continue;
        }
        bool ready = true;
        for (const auto & backend_ev : ev.events) {
            ready = ready && ggml_backend_event_query(backend_ev.event);
        }
        if (ready) {
            return true;
        }
    }
    return false;
}
