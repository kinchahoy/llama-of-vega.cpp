#include <algorithm>
#include <cstdint>

#include "argmax.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "ggml-backend-impl.h"
#include "sum.cuh"

static __global__ void argmax_f32(
        const float * __restrict__ x, int32_t * __restrict__ dst,
        const int32_t ncols, const int64_t s00, const int64_t s01) {
    const int64_t row = blockIdx.x;

    float maxval = -INFINITY;
    // 0, not -1: NaN comparisons never update the running max, so an all-NaN row
    // would otherwise return -1 - which downstream gathers use as a row index
    int   argmax = 0;
    const float * rowx = x + row * s01;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        const float val = rowx[col * s00];
        if (val > maxval || (argmax < 0 && val == maxval)) {
            maxval = val;
            argmax = col;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            }
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                if (val > maxval) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax;
    }
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_matrix(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    const int64_t num_blocks = nrows;
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    GGML_ASSERT(ne00 <= INT32_MAX - num_threads);
    const dim3 blocks_dim(num_threads, 1, 1);
    const dim3 blocks_num(num_blocks, 1, 1);

    argmax_f32<<<blocks_num, blocks_dim, 0, stream>>>(
        src0_d, dst_d, ne00, src0->nb[0] / sizeof(float), src0->nb[1] / sizeof(float));
}

struct ggml_cuda_argmax_pair {
    float   val;
    int32_t idx;
};

static __global__ void argmax_val_f32(
        const float * __restrict__ x,
        ggml_cuda_argmax_pair * __restrict__ dst,
        const int64_t ncols) {
    const int64_t row = blockIdx.x;
    const float * rowx = x + row * ncols;

    float   maxval  = -INFINITY;
    int32_t argmax  = 0;
    bool    has_val = false;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        const float val = rowx[col];
        if (!isnan(val) && (!has_val || val > maxval || (val == maxval && col < argmax))) {
            maxval  = val;
            argmax  = col;
            has_val = true;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float   val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int32_t col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        const int     hv  = ggml_cuda_shfl_xor((int) has_val, offset, WARP_SIZE);
        if (hv && (!has_val || val > maxval || (val == maxval && col < argmax))) {
            maxval  = val;
            argmax  = col;
            has_val = true;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int max_warps = 1024 / WARP_SIZE;
        __shared__ float   shared_maxval[max_warps];
        __shared__ int32_t shared_argmax[max_warps];
        __shared__ int     shared_hasval[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
            shared_hasval[warp_id] = (int) has_val;
        }
        __syncthreads();
        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval  = shared_maxval[lane_id];
                argmax  = shared_argmax[lane_id];
                has_val = shared_hasval[lane_id] != 0;
            } else {
                maxval  = -INFINITY;
                argmax  = 0;
                has_val = false;
            }
#pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                const float   val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int32_t col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                const int     hv  = ggml_cuda_shfl_xor((int) has_val, offset, WARP_SIZE);
                if (hv && (!has_val || val > maxval || (val == maxval && col < argmax))) {
                    maxval  = val;
                    argmax  = col;
                    has_val = true;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row].val = has_val ? maxval : -INFINITY;
        dst[row].idx = has_val ? argmax : -1;
    }
}

bool ggml_cuda_argmax_val_f32_async(ggml_backend_t backend, const ggml_tensor * tensor, void * host_pairs) {
    if (!backend || !tensor || !host_pairs || tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor)) {
        return false;
    }
    const int64_t ncols = tensor->ne[0];
    const int64_t nrows = ggml_nrows(tensor);
    if (ncols <= 0 || nrows <= 0) {
        return false;
    }

    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx->device);
    cudaStream_t stream = ctx->stream();

    ggml_cuda_pool_alloc<ggml_cuda_argmax_pair> dev_pairs(ctx->pool(), nrows);
    const int warp_size = ggml_cuda_info().devices[ctx->device].warp_size;
    const int num_threads = (int) std::min<int64_t>(1024, ((ncols + warp_size - 1) / warp_size) * warp_size);
    argmax_val_f32<<<(unsigned) nrows, num_threads, 0, stream>>>(
            (const float *) tensor->data, dev_pairs.get(), ncols);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(host_pairs, dev_pairs.get(), (size_t) nrows * sizeof(ggml_cuda_argmax_pair),
            cudaMemcpyDeviceToHost, stream));
    return true;
}
