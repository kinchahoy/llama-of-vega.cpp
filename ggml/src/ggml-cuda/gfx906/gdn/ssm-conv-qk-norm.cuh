// part of ssm-conv.cu, included there

template <size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_silu_qk_norm_f32(
        const float * __restrict__ src0,
        const float * __restrict__ src1,
        const int src0_nb1, const int src0_nb2, const int src1_nb1,
        float * __restrict__ v_dst, const int dst_nb0, const int dst_nb1, const int dst_nb2,
        float * __restrict__ q_dst,
        float * __restrict__ k_dst,
        const int64_t num_k_heads,
        const int64_t n_t,
        const float   eps,
        const float   scale_val) {
    constexpr int WS = ggml_cuda_get_physical_warp_size();
    static_assert(split_d_inner % WS == 0, "split_d_inner must be a multiple of warp size");
    constexpr int NWARPS = split_d_inner / WS;

    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) v_dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    __shared__ float s_sq[NWARPS];
    const bool is_q = bidy < num_k_heads;
    const bool is_k = !is_q && bidy < 2 * num_k_heads;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;
        if (i == 0) {
#pragma unroll
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = x_block[tid * stride_x + j];
            }
        } else {
            x[(i - 1) % d_conv] = x_block[tid * stride_x + i + d_conv - 1];
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        const float val = ggml_cuda_op_silu_single(sumf);

        if (is_q || is_k) {
            float sq = warp_reduce_sum<WS>(val * val);
            if (tid % WS == 0) {
                s_sq[tid / WS] = sq;
            }
            __syncthreads();
            float total_sq = 0.0f;
#pragma unroll
            for (int ww = 0; ww < NWARPS; ++ww) {
                total_sq += s_sq[ww];
            }
            const float inv = rsqrtf(total_sq / (float) split_d_inner + eps) * scale_val;
            const int64_t h = is_q ? bidy : (bidy - num_k_heads);
            float * out_ptr = is_q ? q_dst : k_dst;
            out_ptr[((bidx * n_t + i) * num_k_heads + h) * split_d_inner + tid] = val * inv;
            if (i + 1 < n_t) {
                __syncthreads();
            }
        } else {
            y_block[i * stride_y + tid] = val;
        }
    }
}

void ggml_cuda_op_ssm_conv_silu_qk_norm(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * conv_dst,
        ggml_tensor * silu_dst,
        ggml_tensor * q_dst,
        ggml_tensor * k_dst,
        int64_t       num_k_heads,
        float         eps,
        float         scale_val) {
    const ggml_tensor * src0 = conv_dst->src[0];
    const ggml_tensor * src1 = conv_dst->src[1];
    const int64_t nr  = src0->ne[1];
    const int64_t n_t = silu_dst->ne[1];
    const int64_t n_s = silu_dst->ne[2];
    if (n_t == 0 || n_s == 0 || nr == 0) {
        return;
    }

    constexpr int threads = 128;
    GGML_ASSERT(src1->ne[0] == 4);
    GGML_ASSERT(nr % threads == 0);
    GGML_ASSERT(n_t <= 32);

    const dim3 blocks(n_s, nr / threads, 1);
    ssm_conv_silu_qk_norm_f32<threads, 4><<<blocks, threads, 0, ctx.stream()>>>(
            (const float *) src0->data, (const float *) src1->data,
            src0->nb[1], src0->nb[2], src1->nb[1],
            (float *) silu_dst->data, silu_dst->nb[0], silu_dst->nb[1], silu_dst->nb[2],
            (float *) q_dst->data, (float *) k_dst->data,
            num_k_heads, n_t, eps, scale_val);
    CUDA_CHECK(cudaGetLastError());
}
