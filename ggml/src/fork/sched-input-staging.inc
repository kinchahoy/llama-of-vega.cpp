// part of ggml-backend.cpp, included there

static int ggml_backend_sched_default_n_copies(ggml_backend_t * backends, int n_backends, bool parallel) {
    if (!parallel) {
        return 1;
    }

    // The ring depth bounds how many ubatches can be in flight. Every slot costs another copy of the graph inputs.
    size_t n_devices = 0;
    for (int i = 0; i < n_backends; i++) {
        if (ggml_backend_dev_type(ggml_backend_get_device(backends[i])) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            n_devices++;
        }
    }

    size_t n_copies = std::max<size_t>(4, n_devices);

    return (int) std::min<size_t>(n_copies, GGML_SCHED_MAX_COPIES);
}

static void ggml_backend_sched_free_input_staging(ggml_backend_sched_t sched) {
    for (int i = 0; i < sched->n_input_staging; i++) {
        ggml_backend_buffer_free(sched->input_staging[i].buffer);
    }
    free(sched->input_staging);
    sched->input_staging = nullptr;
    sched->n_input_staging = 0;
    sched->input_staging_capacity = 0;
}

static ggml_backend_sched_input_staging * ggml_backend_sched_get_input_staging(
        ggml_backend_sched_t sched,
        size_t tensor_id,
        int backend_id,
        int copy_id,
        size_t size) {
    GGML_ASSERT(size > 0);

    ggml_backend_sched_input_staging * slot = nullptr;
    for (int i = 0; i < sched->n_input_staging; i++) {
        ggml_backend_sched_input_staging * cur = &sched->input_staging[i];
        if (cur->tensor_id == tensor_id && cur->backend_id == backend_id && cur->copy_id == copy_id) {
            slot = cur;
            break;
        }
    }

    if (slot == nullptr) {
        if (sched->n_input_staging == sched->input_staging_capacity) {
            sched->input_staging_capacity = sched->input_staging_capacity == 0 ? 16 : sched->input_staging_capacity*2;
            sched->input_staging = (ggml_backend_sched_input_staging *) realloc(
                sched->input_staging,
                sched->input_staging_capacity * sizeof(sched->input_staging[0]));
            GGML_ASSERT(sched->input_staging != nullptr);
        }

        slot = &sched->input_staging[sched->n_input_staging++];
        *slot = {
            /* .tensor_id  = */ tensor_id,
            /* .backend_id = */ backend_id,
            /* .copy_id    = */ copy_id,
            /* .size       = */ 0,
            /* .buffer     = */ nullptr,
        };
    }

    if (slot->buffer == nullptr || slot->size < size) {
        // Grow in geometric steps rather than to the exact size. Pinned host
        // allocation and free synchronize the device, so a slot that grows by
        // one ubatch worth of mask on every prefill step drains the pipeline
        // once per step. Rounding up amortizes that to O(log n) reallocations
        // over a prefill.
        size_t alloc_size = 1024*1024;
        while (alloc_size < size) {
            alloc_size *= 2;
        }
        size = alloc_size;

        ggml_backend_buffer_free(slot->buffer);

        ggml_backend_dev_t dev = ggml_backend_get_device(sched->backends[backend_id]);
        ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
        if (buft == nullptr) {
            buft = ggml_backend_cpu_buffer_type();
        }

        slot->buffer = ggml_backend_buft_alloc_buffer(buft, size);
        GGML_ASSERT(slot->buffer != nullptr);
        slot->size = size;
    }

    return slot;
}

static bool ggml_backend_sched_backend_is_multi_meta(ggml_backend_t backend) {
    return ggml_backend_is_meta(backend) && ggml_backend_meta_n_backends(backend) > 1;
}

static size_t ggml_backend_sched_input_staging_type_max_size(ggml_backend_t backend, enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_I32:
            return 16*1024;
        case GGML_TYPE_I64:
            return 64;
        case GGML_TYPE_F32:
            return ggml_backend_sched_backend_is_multi_meta(backend) ? (size_t) 4096 : (size_t) 0;
        case GGML_TYPE_F16:
            // f16 kq masks are the largest per-ubatch inputs (n_kv x n_ubatch).
            // The unstaged fallback copies them synchronously, which blocks the
            // host on the lane stream behind the whole in-flight graph and
            // serializes prefill chunks. Stage them like the other inputs.
            return ggml_backend_sched_backend_is_multi_meta(backend) ? (size_t) 512*1024*1024 : (size_t) 0;
        default:
            return 0;
    }
}

static size_t ggml_backend_sched_non_graph_input_staging_max_size(ggml_backend_t backend) {
    return ggml_backend_sched_backend_is_multi_meta(backend) ? (size_t) 32768 : (size_t) 0;
}

static bool ggml_backend_sched_should_stage_input(ggml_backend_t backend, const ggml_tensor * input, size_t size) {
    const bool backend_ok = ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_META;

    const size_t max_size = ggml_backend_sched_input_staging_type_max_size(backend, input->type);
    return size > 0 &&
        size <= max_size &&
        backend_ok;
}

static bool ggml_backend_sched_should_stage_non_graph_input(
        ggml_backend_t input_backend,
        ggml_backend_t backend,
        const ggml_tensor * input,
        size_t size) {
    const size_t max_size = ggml_backend_sched_non_graph_input_staging_max_size(backend);
    return size > 0 &&
        size <= max_size &&
        input->type == GGML_TYPE_F32 &&
        input->buffer != nullptr &&
        ggml_backend_buffer_is_host(input->buffer) &&
        ggml_backend_dev_type(ggml_backend_get_device(input_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU &&
        ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_META;
}
