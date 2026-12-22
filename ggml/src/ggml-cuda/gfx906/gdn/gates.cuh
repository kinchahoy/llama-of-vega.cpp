// part of unary.cu, included there

/* fused GDN gates: gate = softplus(alpha + dt) * a [, beta_out = sigmoid(beta)] */

static __global__ void gdn_gates_f32_kernel(
        const float * __restrict__ alpha,
        const float * __restrict__ dt,
        const float * __restrict__ ssm_a,
        float       * __restrict__ gate_dst,
        const float * __restrict__ beta,
        float       * __restrict__ beta_dst,
        const int64_t H,
        const int64_t n_t,
        const int64_t n_total,
        const int64_t a_s1, const int64_t a_s2,
        const int64_t b_s2, const int64_t b_s3) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_total) {
        return;
    }
    const int64_t h   = idx % H;
    const int64_t tmp = idx / H;
    const int64_t t   = tmp % n_t;
    const int64_t s   = tmp / n_t;

    const float a_val = alpha[s * a_s2 + t * a_s1 + h] + dt[h];
    gate_dst[idx] = op_softplus(a_val) * ssm_a[h];
    if (beta_dst != nullptr) {
        const float b_val = beta[s * b_s3 + t * b_s2 + h];
        beta_dst[idx] = op_sigmoid(b_val);
    }
}

void ggml_cuda_op_gdn_gates(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * alpha,
        const ggml_tensor * ssm_dt,
        const ggml_tensor * ssm_a,
        ggml_tensor       * gate_dst,
        const ggml_tensor * beta,
        ggml_tensor       * beta_dst) {
    const int64_t n_total = ggml_nelements(gate_dst);
    if (n_total == 0) {
        return;
    }
    const int64_t H   = alpha->ne[0];
    const int64_t n_t = alpha->ne[1];
    const int64_t a_s1 = alpha->nb[1] / sizeof(float);
    const int64_t a_s2 = alpha->nb[2] / sizeof(float);
    const int64_t b_s2 = beta ? beta->nb[2] / sizeof(float) : 0;
    const int64_t b_s3 = beta ? beta->nb[3] / sizeof(float) : 0;

    const int threads = 256;
    const int blocks  = (int) ((n_total + threads - 1) / threads);
    gdn_gates_f32_kernel<<<blocks, threads, 0, ctx.stream()>>>(
            (const float *) alpha->data, (const float *) ssm_dt->data, (const float *) ssm_a->data,
            (float *) gate_dst->data,
            beta ? (const float *) beta->data : nullptr,
            beta_dst ? (float *) beta_dst->data : nullptr,
            H, n_t, n_total, a_s1, a_s2, b_s2, b_s3);
    CUDA_CHECK(cudaGetLastError());
}

/* fused MoE shared expert glue: dst = moe_out + shexp * sigmoid(gate_in) */

static __global__ void moe_shared_gate_add_f32_kernel(
        const float * __restrict__ moe_out,
        const float * __restrict__ shexp,
        const float * __restrict__ gate_in,
        float       * __restrict__ dst,
        const int64_t ncols,
        const int64_t n_total) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_total) {
        return;
    }
    const int64_t row = idx / ncols;
    dst[idx] = moe_out[idx] + shexp[idx] * op_sigmoid(gate_in[row]);
}

void ggml_cuda_op_moe_shared_gate_add(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * moe_out,
        const ggml_tensor * shexp,
        const ggml_tensor * gate_in,
        ggml_tensor       * dst) {
    const int64_t n_total = ggml_nelements(dst);
    if (n_total == 0) {
        return;
    }
    const int64_t ncols = dst->ne[0];
    const int threads = 256;
    const int blocks  = (int) ((n_total + threads - 1) / threads);
    moe_shared_gate_add_f32_kernel<<<blocks, threads, 0, ctx.stream()>>>(
            (const float *) moe_out->data, (const float *) shexp->data, (const float *) gate_in->data,
            (float *) dst->data, ncols, n_total);
    CUDA_CHECK(cudaGetLastError());
}
