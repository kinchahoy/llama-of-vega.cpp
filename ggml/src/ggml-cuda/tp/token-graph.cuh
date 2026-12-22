// part of ggml-cuda.cu, included there

// Turn this backend's own graph cache off for good.
// An owner that records and replays a whole token per lane calls it, because the per-subgraph captures underneath cover the same kernels and never amortize.
bool ggml_backend_cuda_ar_slab_mark(ggml_backend_t backend, ggml_tensor * t);

static void ggml_backend_cuda_graph_cache_disable(ggml_backend_t backend) {
#ifdef USE_CUDA_GRAPH
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    cuda_ctx->graphs_owner_disabled = true;
#else
    GGML_UNUSED(backend);
#endif
}

// Begin recording every kernel this thread issues on `backend`'s stream.
// ThreadLocal mode so the N lanes can capture their own streams concurrently.
static bool ggml_backend_cuda_token_capture_begin(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    g_cuda_outer_capture = true;
    if (cudaStreamBeginCapture(cuda_ctx->stream(), AR_CAPTURE_MODE_TL) != cudaSuccess) {
        g_cuda_outer_capture = false;
        return false;
    }
    return true;
}

// Finish the recording and instantiate it. Returns nullptr on failure, in which
// case the caller must fall back to ordinary per-subgraph dispatch.
static void * ggml_backend_cuda_token_capture_end(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    cudaGraph_t captured = nullptr;
    const cudaError_t e = cudaStreamEndCapture(cuda_ctx->stream(), &captured);
    g_cuda_outer_capture = false;
    if (e != cudaSuccess || captured == nullptr) {
        return nullptr;
    }
    cudaGraphExec_t exec = nullptr;
    if (cudaGraphInstantiate(&exec, captured, nullptr, nullptr, 0) != cudaSuccess) {
        CUDA_CHECK(cudaGraphDestroy(captured));
        return nullptr;
    }
    CUDA_CHECK(cudaGraphDestroy(captured));
    return (void *) exec;
}

static void ggml_backend_cuda_token_graph_launch(ggml_backend_t backend, void * exec) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    CUDA_CHECK(cudaGraphLaunch((cudaGraphExec_t) exec, cuda_ctx->stream()));
}

static void ggml_backend_cuda_token_graph_free(ggml_backend_t backend, void * exec) {
    GGML_UNUSED(backend);
    if (exec != nullptr) {
        CUDA_CHECK(cudaGraphExecDestroy((cudaGraphExec_t) exec));
    }
}
