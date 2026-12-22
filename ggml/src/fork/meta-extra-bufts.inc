// part of ggml-backend-meta.cpp, included there

static ggml_backend_buffer_type_t * ggml_backend_meta_device_get_extra_bufts(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    const size_t n_bufs = meta_dev_ctx->simple_devs.size();

    static std::mutex mutex;
    static std::map<ggml_backend_dev_t, std::vector<ggml_backend_buffer_type_t>> cache;
    std::lock_guard<std::mutex> lock(mutex);

    auto & result = cache[dev];
    if (!result.empty()) {
        return result.data();
    }

    // fetch each lane's NULL-terminated extra buft list once
    std::vector<std::vector<ggml_backend_buffer_type_t>> per_lane(n_bufs);
    size_t n_slots = SIZE_MAX;
    for (size_t k = 0; k < n_bufs; k++) {
        ggml_backend_dev_t simple_dev = meta_dev_ctx->simple_devs[k];
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(simple_dev);
        auto fn = reg ? (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts") : nullptr;
        if (fn != nullptr) {
            for (ggml_backend_buffer_type_t * e = fn(simple_dev); e != nullptr && *e != nullptr; e++) {
                per_lane[k].push_back(*e);
            }
        }
        n_slots = std::min(n_slots, per_lane[k].size());
    }

    // slot-wise composition: repack on EVERY lane, or not offered at all
    for (size_t s = 0; s < n_slots; s++) {
        std::vector<ggml_backend_buffer_type_t> slot_bufts;
        slot_bufts.reserve(n_bufs);
        for (size_t k = 0; k < n_bufs; k++) {
            slot_bufts.push_back(per_lane[k][s]);
        }
        result.push_back(ggml_backend_meta_buffer_type_from_simple(dev, std::move(slot_bufts), /*repack=*/true));
    }

    result.push_back(nullptr);
    GGML_LOG_DEBUG("meta extra bufts: dev=%p n_bufs=%zu n_slots=%zu result[0]=%s\n",
        (void *) dev, n_bufs, n_slots, result.size() > 1 ? ggml_backend_buft_name(result[0]) : "(none)");
    return result.data();
}
