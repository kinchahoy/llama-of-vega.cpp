// part of allreduce.cu, included there

int ggml_cuda_ar_prepare(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors) {
    GGML_ASSERT(p != nullptr && p->n_devices == 2);

    const ggml_type input_type = tensors[0]->type;
    if (input_type != GGML_TYPE_F32 && input_type != GGML_TYPE_F16 && input_type != GGML_TYPE_BF16) {
        return -1;
    }
    const int64_t ne = ggml_nelements(tensors[0]);
    const bool use_bf16 = input_type == GGML_TYPE_F32 && p->bf16_threshold > 0 && ggml_nbytes(tensors[0]) >= p->bf16_threshold;
    const size_t type_size = ggml_type_size(use_bf16 ? GGML_TYPE_BF16 : input_type);

    // Only a single chunked launch per rank; the copy-engine path needs host-side event handshakes.
    const size_t nbytes = (size_t) ne * type_size;
    if (ne <= 0 || (p->copy_threshold > 0 && nbytes >= p->copy_threshold) || nbytes > p->buf_bytes) {
        return -1;
    }

    for (int i = 0; i < p->n_devices; ++i) {
        p->plan.backends[i] = backends[i];
        p->plan.data[i]     = tensors[i]->data;
        p->plan.compute[i]  = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }
    p->plan.type     = input_type;
    p->plan.use_bf16 = use_bf16;
    p->plan.ne       = ne;
    return p->n_devices;
}

void ggml_cuda_ar_launch_rank(ggml_cuda_ar_pipeline * p, int rank) {
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(p->plan.backends[rank]->context);
    GGML_ASSERT(cuda_ctx->device == p->devices[rank]);
    ggml_cuda_set_device(p->devices[rank]);
    cudaStream_t stream = cuda_ctx->stream();

    if (!p->plan.compute[rank]) {
        CUDA_CHECK(cudaMemsetAsync(p->plan.data[rank], 0, (size_t) p->plan.ne * ggml_type_size(p->plan.type), stream));
    }
    ggml_cuda_ar_launch_chunk(p, rank, stream, p->plan.data[rank], (size_t) p->plan.ne, p->plan.type, p->plan.use_bf16);
}
