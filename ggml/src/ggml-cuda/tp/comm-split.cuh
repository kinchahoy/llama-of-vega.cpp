// part of ggml-cuda.cu, included there

// Split entry points for the meta backend's fused lane dispatch.
//   returns < 0 : not eligible, caller must use ggml_backend_comm_allreduce_tensor
//   returns   0 : eligible, nothing to launch
//   returns > 0 : number of ranks the caller must issue via launch_rank
static bool ggml_backend_cuda_comm_try_allreduce_internal(ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors);

static int ggml_backend_cuda_comm_allreduce_prepare(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return -1;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    // The host-staged chunked kernel stages inside the kernel, so it is safe to prepare ahead of the lanes.
    if (comm_ctx->ar_pipeline != nullptr && comm_ctx->try_allreduce == ggml_backend_cuda_comm_try_allreduce_internal) {
        const int nr = ggml_cuda_ar_prepare(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
        if (nr > 0) {
            return nr;
        }
    }
    return -1;
}

static void ggml_backend_cuda_comm_allreduce_launch_rank(void * comm_ctx_v, int rank) {
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    ggml_cuda_ar_launch_rank(comm_ctx->ar_pipeline, rank);
}
