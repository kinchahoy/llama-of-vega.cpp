// part of ggml-backend-meta.cpp, included there

static void ggml_backend_meta_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    auto * ev_ctx = (ggml_backend_meta_event_context *) event->context;
    const size_t n = ggml_backend_meta_n_backends(backend);
    GGML_ASSERT(ev_ctx->simple_events.size() == n);
    for (size_t j = 0; j < n; j++) {
        ggml_backend_event_record(ev_ctx->simple_events[j], ggml_backend_meta_simple_backend(backend, j));
    }
}

static void ggml_backend_meta_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    auto * ev_ctx = (ggml_backend_meta_event_context *) event->context;
    const size_t n = ggml_backend_meta_n_backends(backend);
    GGML_ASSERT(ev_ctx->simple_events.size() == n);
    for (size_t j = 0; j < n; j++) {
        ggml_backend_event_wait(ggml_backend_meta_simple_backend(backend, j), ev_ctx->simple_events[j]);
    }
}

// All lanes run the same nodes, so the first lane plans the fusions for all of them on the meta graph.
static void ggml_backend_meta_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_META_GRAPH_OPTIMIZE");
        return env == nullptr || atoi(env) != 0;
    }();
    ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, 0);
    if (!enabled || simple_backend->iface.graph_optimize == nullptr) {
        return;
    }
    // the other backends do not know fusion_only
    const char * reg_name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backend)));
    if (strcmp(reg_name, "CUDA") != 0 && strcmp(reg_name, "ROCm") != 0) {
        return;
    }
    ggml_backend_graph_optimize_params simple_params = *params;
    simple_params.fusion_only = true;
    simple_backend->iface.graph_optimize(simple_backend, cgraph, &simple_params);
}
