// part of norm.cu, included there

template <int block_size, bool is_silu>
static __global__ void rms_norm_mul_gate_f32(
        const float * __restrict__ x,
        const float * __restrict__ w,
        const float * __restrict__ gate,
        float * __restrict__ dst,
        const int ncols,
        const int nchannels,
        const int nsamples,
        const int64_t x_s1, const int64_t x_s2, const int64_t x_s3,
        const int64_t g_s1, const int64_t g_s2, const int64_t g_s3,
        const float eps) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x    + sample*x_s3 + channel*x_s2 + row*x_s1;
            const float * gc   = gate + sample*g_s3 + channel*g_s2 + row*g_s1;
            float       * dstc = dst  + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f;
            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                tmp += xi * xi;
            }
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
            const float scale = rsqrtf(tmp / ncols + eps);

            for (int col = tid; col < ncols; col += block_size) {
                const float zi = gc[col];
                const float g  = is_silu ? (zi / (1.0f + expf(-zi))) : (1.0f / (1.0f + expf(-zi)));
                dstc[col] = scale * xc[col] * w[col] * g;
            }
            if constexpr (block_size > WARP_SIZE) {
                __syncthreads();
            }
        }
    }
}

void ggml_cuda_op_rms_norm_mul_gate(ggml_backend_cuda_context & ctx,
                                    const ggml_tensor *         rms_norm,
                                    const ggml_tensor *         w,
                                    const ggml_tensor *         gate_in,
                                    ggml_tensor *               dst,
                                    bool                        is_silu) {
    const ggml_tensor * src0 = rms_norm->src[0];
    if (ggml_nelements(dst) == 0) {
        return;
    }

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const int ncols     = src0->ne[0];
    const int nrows     = src0->ne[1];
    const int nchannels = src0->ne[2];
    const int nsamples  = src0->ne[3];

    const int64_t x_s1 = src0->nb[1] / sizeof(float);
    const int64_t x_s2 = src0->nb[2] / sizeof(float);
    const int64_t x_s3 = src0->nb[3] / sizeof(float);
    const int64_t g_s1 = gate_in->nb[1] / sizeof(float);
    const int64_t g_s2 = gate_in->nb[2] / sizeof(float);
    const int64_t g_s3 = gate_in->nb[3] / sizeof(float);

    const dim3 grid(nrows, std::min(nchannels, 65535), std::min(nsamples, 65535));
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    cudaStream_t stream = ctx.stream();

    if (ncols <= 256) {
        if (warp_size == 64) {
            if (is_silu) {
                rms_norm_mul_gate_f32<64, true><<<grid, 64, 0, stream>>>(
                        (const float *) src0->data, (const float *) w->data, (const float *) gate_in->data,
                        (float *) dst->data, ncols, nchannels, nsamples, x_s1, x_s2, x_s3, g_s1, g_s2, g_s3, eps);
            } else {
                rms_norm_mul_gate_f32<64, false><<<grid, 64, 0, stream>>>(
                        (const float *) src0->data, (const float *) w->data, (const float *) gate_in->data,
                        (float *) dst->data, ncols, nchannels, nsamples, x_s1, x_s2, x_s3, g_s1, g_s2, g_s3, eps);
            }
        } else {
            if (is_silu) {
                rms_norm_mul_gate_f32<32, true><<<grid, 32, 0, stream>>>(
                        (const float *) src0->data, (const float *) w->data, (const float *) gate_in->data,
                        (float *) dst->data, ncols, nchannels, nsamples, x_s1, x_s2, x_s3, g_s1, g_s2, g_s3, eps);
            } else {
                rms_norm_mul_gate_f32<32, false><<<grid, 32, 0, stream>>>(
                        (const float *) src0->data, (const float *) w->data, (const float *) gate_in->data,
                        (float *) dst->data, ncols, nchannels, nsamples, x_s1, x_s2, x_s3, g_s1, g_s2, g_s3, eps);
            }
        }
    } else {
        const size_t shmem = 32 * sizeof(float);
        if (is_silu) {
            rms_norm_mul_gate_f32<256, true><<<grid, 256, shmem, stream>>>(
                    (const float *) src0->data, (const float *) w->data, (const float *) gate_in->data,
                    (float *) dst->data, ncols, nchannels, nsamples, x_s1, x_s2, x_s3, g_s1, g_s2, g_s3, eps);
        } else {
            rms_norm_mul_gate_f32<256, false><<<grid, 256, shmem, stream>>>(
                    (const float *) src0->data, (const float *) w->data, (const float *) gate_in->data,
                    (float *) dst->data, ncols, nchannels, nsamples, x_s1, x_s2, x_s3, g_s1, g_s2, g_s3, eps);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}
