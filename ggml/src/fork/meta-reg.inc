// part of ggml-backend-meta.cpp, included there

static const char * ggml_backend_meta_reg_get_name(ggml_backend_reg_t) {
    return "Meta";
}

static size_t ggml_backend_meta_reg_get_device_count(ggml_backend_reg_t) {
    return 0;
}

static ggml_backend_dev_t ggml_backend_meta_reg_get_device(ggml_backend_reg_t, size_t) {
    return nullptr;
}

static bool ggml_backend_meta_argmax_rows(ggml_backend_t backend, const ggml_tensor * tensor, int32_t * out_ids);

static void * ggml_backend_meta_reg_get_proc_address(ggml_backend_reg_t, const char * name) {
    if (strcmp(name, "ggml_backend_dev_get_extra_bufts") == 0) {
        return (void *) ggml_backend_meta_device_get_extra_bufts;
    }
    if (strcmp(name, "ggml_backend_meta_argmax_rows") == 0) {
        return (void *) ggml_backend_meta_argmax_rows;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_meta_reg_iface = {
    /* .get_name          = */ ggml_backend_meta_reg_get_name,
    /* .get_device_count  = */ ggml_backend_meta_reg_get_device_count,
    /* .get_device        = */ ggml_backend_meta_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_meta_reg_get_proc_address,
};

static ggml_backend_reg ggml_backend_meta_reg = {
    /* .api_version = */ GGML_BACKEND_API_VERSION,
    /* .iface       = */ ggml_backend_meta_reg_iface,
    /* .context     = */ nullptr,
};
