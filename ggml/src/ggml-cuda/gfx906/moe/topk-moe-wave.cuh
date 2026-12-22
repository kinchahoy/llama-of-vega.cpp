// part of topk-moe.cu, included there

#if defined(GGML_USE_HIP)
// fmaxf for float (same NaN handling as topk_moe_cuda) or min for int
template <bool is_max, typename T>
static __device__ __forceinline__ T topk_moe_combine(const T a, const T b) {
    if constexpr (is_max) {
        return fmaxf(a, b);
    } else {
        return min(a, b);
    }
}

// Max or min over a 32-lane logical warp (half of a wave64), same value on every lane.
template <bool is_max, typename T>
static __device__ __forceinline__ T topk_moe_warp_minmax(T x) {
#if defined(__GFX9__)
    // DPP: quad xor1, quad xor2, half mirror (8 lanes), mirror (16 lanes), then xor16 through a shuffle
#define TOPK_MOE_DPP_STEP(ctrl) \
    x = topk_moe_combine<is_max>(x, __builtin_bit_cast(T, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), ctrl, 0xF, 0xF, false)));
    TOPK_MOE_DPP_STEP(0xB1)
    TOPK_MOE_DPP_STEP(0x4E)
    TOPK_MOE_DPP_STEP(0x141)
    TOPK_MOE_DPP_STEP(0x140)
#undef TOPK_MOE_DPP_STEP
    return topk_moe_combine<is_max>(x, ggml_cuda_shfl_xor(x, 16, WARP_SIZE));
#else
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
        x = topk_moe_combine<is_max>(x, ggml_cuda_shfl_xor(x, off, WARP_SIZE));
    }
    return x;
#endif // defined(__GFX9__)
}

/*
    One 32-lane warp per row (two rows per wave64), no groups, no delayed softmax, n_used <= 16.
    Same results as topk_moe_cuda, with the winner chosen by lowest expert id among equal values.
    The k loop is rolled: for a single wave the cold instruction fetch costs more than the loop overhead.
*/
template <int n_experts, int n_used, bool has_bias>
__launch_bounds__(TOPK_MOE_ROWS_PER_BLOCK * WARP_SIZE, 1)
__global__ void topk_moe_wave_cuda(const float *         logits,
                                   float *               weights,
                                   int32_t *             ids,
                                   const float *         bias,
                                   const int             n_rows,
                                   const float           clamp_val,
                                   const float           scale_val,
                                   const topk_moe_config config) {
    static_assert(WARP_SIZE == 32 && n_experts == 512 && n_used >= 1 && n_used <= 16, "unsupported shape");
    constexpr int ept = n_experts / WARP_SIZE;

    const int row  = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    if (row >= n_rows) {
        return;
    }

    logits  += n_experts * row;
    weights += n_used * row;
    ids     += n_experts * row;

    float wt[ept];
#pragma unroll
    for (int i = 0; i < ept; i++) {
        wt[i] = logits[lane + i * WARP_SIZE];
    }

    // Weights and IDs can alias logits, so wait until every row in the block reads its logits.
    __syncthreads();

    if (!config.delayed_softmax) {
        if (config.use_sigmoid) {
            sigmoid_warp_inplace<ept, false>(wt, n_experts, lane);
        } else if (config.use_sqrt_softplus) {
            sqrt_softplus_warp_inplace<ept, false>(wt, n_experts, lane);
        } else {
            float lmax = wt[0];
#pragma unroll
            for (int i = 1; i < ept; i++) {
                lmax = fmaxf(lmax, wt[i]);
            }
            const float max_val = topk_moe_warp_minmax<true>(lmax);

            float g[ept];
#pragma unroll
            for (int i = 0; i < ept; i++) {
                wt[i] = expf(wt[i] - max_val);
                g[i]  = warp_reduce_sum(wt[i]);
            }

            // g[i] is the same on all lanes; this is the butterfly order of the second reduction in topk_moe_cuda (16 groups)
            float x[8];
#pragma unroll
            for (int l = 0; l < 8; l++) {
                x[l] = g[l] + g[l + 8];
            }
            const float sum     = ((x[0] + x[4]) + (x[2] + x[6])) + ((x[1] + x[5]) + (x[3] + x[7]));
            const float inv_sum = 1.0f / sum;
#pragma unroll
            for (int i = 0; i < ept; i++) {
                wt[i] *= inv_sum;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < ept; i++) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    // with a bias: select on wt + bias, return the weight without the bias
    [[maybe_unused]] float prob[has_bias ? ept : 1];
    if constexpr (has_bias) {
#pragma unroll
        for (int i = 0; i < ept; i++) {
            prob[i] = wt[i];
            wt[i]  += bias[lane + i * WARP_SIZE];
            if (__isnanf(wt[i])) {
                wt[i] = -FLT_MAX;
            }
        }
    }

    float out_w  = 0.f;
    int   out_id = 0;

    // not unrolled: single-wave kernels are bound by cold instruction fetch
#pragma unroll 1
    for (int k = 0; k < n_used; k++) {
        float lmax = wt[0];
#pragma unroll
        for (int i = 1; i < ept; i++) {
            lmax = fmaxf(lmax, wt[i]);
        }
        const float m = topk_moe_warp_minmax<true>(lmax);

        int e = INT_MAX;
#pragma unroll
        for (int i = 0; i < ept; i++) {
            e = wt[i] == m ? min(e, lane + i * WARP_SIZE) : e;
        }
        e = topk_moe_warp_minmax<false>(e);

        float p = m;
        if constexpr (has_bias) {
            p = -INFINITY;
#pragma unroll
            for (int i = 0; i < ept; i++) {
                p = lane + i * WARP_SIZE == e ? prob[i] : p;
            }
            p = topk_moe_warp_minmax<true>(p);
        }

#pragma unroll
        for (int i = 0; i < ept; i++) {
            if (lane == (e & (WARP_SIZE - 1)) && i == e / WARP_SIZE) {
                wt[i] = -INFINITY;
            }
        }

        if (lane == k) {
            out_w  = p;
            out_id = e;
        }
    }

    if (config.with_norm) {
        float wt_sum = warp_reduce_sum(out_w); // lanes past n_used hold 0
        wt_sum = fmaxf(wt_sum, clamp_val) + config.norm_bias;
        out_w /= wt_sum;
    }

    if (lane < n_used) {
        weights[lane] = out_w * scale_val;
        ids[lane]     = out_id;
    }
}
#endif // defined(GGML_USE_HIP)
