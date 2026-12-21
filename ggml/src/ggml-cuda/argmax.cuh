#include "common-context.cuh"

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_argmax_val_f32_async(ggml_backend_t backend, const ggml_tensor * tensor, void * host_pairs);
