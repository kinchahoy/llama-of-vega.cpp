// part of ggml-backend-meta.cpp, included there

struct ggml_backend_meta_event_context {
    std::vector<ggml_backend_event_t> simple_events;
};

static ggml_backend_event_t ggml_backend_meta_device_event_new(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    auto * ev_ctx = new ggml_backend_meta_event_context();
    ev_ctx->simple_events.reserve(meta_dev_ctx->simple_devs.size());
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_event_t simple_ev = ggml_backend_event_new(simple_dev);
        if (simple_ev == nullptr) {
            for (ggml_backend_event_t e : ev_ctx->simple_events) {
                ggml_backend_event_free(e);
            }
            delete ev_ctx;
            return nullptr;
        }
        ev_ctx->simple_events.push_back(simple_ev);
    }
    return new ggml_backend_event{dev, ev_ctx};
}

static void ggml_backend_meta_device_event_free(ggml_backend_dev_t /*dev*/, ggml_backend_event_t event) {
    auto * ev_ctx = (ggml_backend_meta_event_context *) event->context;
    for (ggml_backend_event_t e : ev_ctx->simple_events) {
        ggml_backend_event_free(e);
    }
    delete ev_ctx;
    delete event;
}

static void ggml_backend_meta_device_event_synchronize(ggml_backend_dev_t /*dev*/, ggml_backend_event_t event) {
    auto * ev_ctx = (ggml_backend_meta_event_context *) event->context;
    for (ggml_backend_event_t e : ev_ctx->simple_events) {
        ggml_backend_event_synchronize(e);
    }
}

static bool ggml_backend_meta_device_event_query(ggml_backend_dev_t /*dev*/, ggml_backend_event_t event) {
    auto * ev_ctx = (ggml_backend_meta_event_context *) event->context;
    for (ggml_backend_event_t e : ev_ctx->simple_events) {
        if (e->device->iface.event_query != nullptr && !e->device->iface.event_query(e->device, e)) {
            return false;
        }
    }
    return true;
}
