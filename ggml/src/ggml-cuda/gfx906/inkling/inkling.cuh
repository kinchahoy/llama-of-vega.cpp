// CUDA dispatch of the Inkling 2 fused ops, included by ggml-cuda.cu
// GGML_GFX906_INKLING=OFF leaves the kernels out, the model then builds the separate upstream ops
#pragma once

#include "fattn-banded.cuh"
#include "clip-rows.cuh"
#include "res-mix.cuh"
#include "loop-ctrl.cuh"
#include "sconv-res.cuh"

static void ggml_cuda_inkling_compute(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#ifdef GGML_GFX906_INKLING
    switch (dst->op) {
        case GGML_OP_FLASH_ATTN_EXT_BANDED: ggml_cuda_flash_attn_ext_banded(ctx, dst); return;
        case GGML_OP_CLIP_ROWS:             ggml_cuda_op_clip_rows(ctx, dst);          return;
        case GGML_OP_RES_MIX:               ggml_cuda_op_res_mix(ctx, dst);            return;
        case GGML_OP_LOOP_GATE:             ggml_cuda_op_loop_gate(ctx, dst);          return;
        case GGML_OP_RMS_NORM_CAT:          ggml_cuda_op_rms_norm_cat(ctx, dst);       return;
        case GGML_OP_SCONV_RES:             ggml_cuda_op_sconv_res(ctx, dst);          return;
        default: break;
    }
#endif // GGML_GFX906_INKLING
    GGML_UNUSED(ctx);
    GGML_ABORT("unsupported Inkling op: %s", ggml_op_name(dst->op));
}

static bool ggml_cuda_inkling_supports_op(const int device, const ggml_tensor * op) {
#ifdef GGML_GFX906_INKLING
    if (op->op == GGML_OP_FLASH_ATTN_EXT_BANDED) {
        return ggml_cuda_flash_attn_ext_banded_supported(device, op);
    }

    // clip_rows, res_mix, loop_gate, rms_norm_cat, sconv_res
    if (op->type != GGML_TYPE_F32) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC && op->src[i]; ++i) {
        if (op->src[i]->type != GGML_TYPE_F32 || !ggml_is_contiguous(op->src[i])) {
            return false;
        }
    }
    switch (op->op) {
        case GGML_OP_CLIP_ROWS:    return op->src[0]->ne[0] <= 1024;
        case GGML_OP_RES_MIX:      return true;
        case GGML_OP_LOOP_GATE:
        case GGML_OP_RMS_NORM_CAT: return ggml_is_contiguous(op);
        case GGML_OP_SCONV_RES:    return ggml_is_contiguous(op) && op->src[1]->ne[0] == 4;
        default:                   return false;
    }
#else
    GGML_UNUSED(device);
    GGML_UNUSED(op);
    return false;
#endif // GGML_GFX906_INKLING
}
