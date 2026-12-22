#include "../../common-context.cuh"
#include "ggml.h"

void ggml_cuda_op_clip_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
