// part of ops.cpp, included there

// ggml_compute_forward_clip_rows

void ggml_compute_forward_clip_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * a     = dst->src[0];
    const ggml_tensor * scale = dst->src[1];

    GGML_ASSERT(a->type == GGML_TYPE_F32 && ggml_is_contiguous(a));
    GGML_ASSERT(scale == nullptr || (scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale)));

    const int64_t ne0   = a->ne[0];
    const int64_t nrows = ggml_nrows(a);

    const float threshold = ggml_get_op_params_f32(dst, 0);

    for (int64_t ir = params->ith; ir < nrows; ir += params->nth) {
        const float * x = (const float *) a->data + ir*ne0;
        const float * s = scale ? (const float *) scale->data + (ir % a->ne[1])*ne0 : nullptr;
        float *       y = (float *) dst->data + ir*ne0;

        float ss = 0.0f;
        for (int64_t i = 0; i < ne0; ++i) {
            const float v = s ? x[i]*s[i] : x[i];
            ss += v*v;
        }
        const float factor = std::min(std::max(threshold/(sqrtf(ss) + 1e-6f), 0.0f), 1.0f);
        for (int64_t i = 0; i < ne0; ++i) {
            y[i] = (s ? x[i]*s[i] : x[i])*factor;
        }
    }
}

// ggml_compute_forward_res_mix

void ggml_compute_forward_res_mix(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * query = dst->src[0];

    const int64_t n_embd   = query->ne[0];
    const int64_t n_q      = query->ne[1];
    const int64_t n_tokens = dst->ne[2];
    int n_states = 0;
    while (n_states + 1 < GGML_MAX_SRC && dst->src[n_states + 1]) {
        n_states++;
    }

    for (int64_t ir = params->ith; ir < n_q*n_tokens; ir += params->nth) {
        const int64_t q = ir % n_q;
        const int64_t t = ir / n_q;
        const float * qv = (const float *) query->data + q*n_embd;

        float score[GGML_MAX_SRC];
        float inv_rms[GGML_MAX_SRC];
        float max_s = -INFINITY;
        for (int s = 0; s < n_states; ++s) {
            const float * x = (const float *) dst->src[s + 1]->data + t*n_embd;
            float ss  = 0.0f;
            float dot = 0.0f;
            for (int64_t i = 0; i < n_embd; ++i) {
                ss  += x[i]*x[i];
                dot += x[i]*qv[i];
            }
            inv_rms[s] = 1.0f/sqrtf(ss/n_embd + 1e-6f);
            score[s]   = dot*inv_rms[s]/sqrtf((float) n_embd);
            max_s = std::max(max_s, score[s]);
        }
        float sum = 0.0f;
        for (int s = 0; s < n_states; ++s) {
            score[s] = expf(score[s] - max_s);
            sum += score[s];
        }
        for (int s = 0; s < n_states; ++s) {
            score[s] = score[s]/sum*inv_rms[s];
        }

        float * y = (float *) dst->data + (t*n_q + q)*n_embd;
        for (int64_t i = 0; i < n_embd; ++i) {
            float acc = 0.0f;
            for (int s = 0; s < n_states; ++s) {
                acc += score[s]*((const float *) dst->src[s + 1]->data)[t*n_embd + i];
            }
            y[i] = acc;
        }
    }
}

// ggml_compute_forward_loop_gate

void ggml_compute_forward_loop_gate(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const float * cur     = (const float *) dst->src[0]->data;
    const float * message = (const float *) dst->src[1]->data;
    const float * gain    = (const float *) dst->src[2]->data;
    const float * forget  = (const float *) dst->src[3]->data;
    float * y = (float *) dst->data;

    const int64_t n = ggml_nelements(dst);
    for (int64_t i = params->ith; i < n; i += params->nth) {
        y[i] = cur[i] - tanhf(forget[i])*cur[i] + tanhf(gain[i])*message[i];
    }
}

// ggml_compute_forward_rms_norm_cat

void ggml_compute_forward_rms_norm_cat(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const int64_t n = dst->src[0]->ne[0];
    float eps;
    memcpy(&eps, dst->op_params, sizeof(eps));

    for (int64_t t = params->ith; t < dst->ne[1]; t += params->nth) {
        for (int k = 0; k < 2; ++k) {
            const float * x = (const float *) dst->src[k]->data + t*n;
            float * y = (float *) dst->data + t*2*n + k*n;
            float ss = 0.0f;
            for (int64_t i = 0; i < n; ++i) {
                ss += x[i]*x[i];
            }
            const float scale = 1.0f/sqrtf(ss/n + eps);
            for (int64_t i = 0; i < n; ++i) {
                y[i] = x[i]*scale;
            }
        }
    }
}

// ggml_compute_forward_sconv_res

void ggml_compute_forward_sconv_res(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weight  = dst->src[1];
    const ggml_tensor * cur     = dst->src[2];
    const ggml_tensor * dynamic = dst->src[3];

    const int64_t n_conv       = weight->ne[0];
    const int64_t n_channels   = dst->ne[0];
    const int64_t n_tokens     = dst->ne[1];
    const int64_t n_seq_tokens = n_tokens/x->ne[2];
    const int64_t n_heads      = dynamic ? dynamic->ne[0]/n_conv : 1;
    float scale;
    memcpy(&scale, dst->op_params, sizeof(scale));

    for (int64_t tok = params->ith; tok < n_tokens; tok += params->nth) {
        const int64_t s = tok/n_seq_tokens;
        const int64_t t = tok%n_seq_tokens;
        for (int64_t c = 0; c < n_channels; ++c) {
            const float * xc = (const float *) x->data + (s*n_channels + c)*x->ne[0] + t;
            const float * w  = (const float *) weight->data + c*n_conv;
            float conv = 0.0f;
            for (int64_t j = 0; j < n_conv; ++j) {
                conv += xc[j]*w[j];
            }
            float acc = ((const float *) cur->data)[tok*n_channels + c] + conv;
            if (dynamic) {
                const float * d = (const float *) dynamic->data + tok*dynamic->ne[0] + (c/(n_channels/n_heads))*n_conv;
                for (int64_t lag = 0; lag < n_conv; ++lag) {
                    acc += xc[n_conv - 1 - lag]*d[lag];
                }
            }
            ((float *) dst->data)[tok*n_channels + c] = acc*scale;
        }
    }
}
