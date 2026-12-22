// part of fusion.cu, included there

// Pick the Q8_1 cache buffer a producer can fill for a single-row output that a later quantized mat-vec in this graph reads as src1.
// Uses the same key as the consumer, so the consumer finds a hit and skips its own quantize launch.
static block_q8_1 * ggml_cuda_q8_1_producer_target(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int out_idx) {
    const ggml_tensor * out = cgraph->nodes[out_idx];
    if (out->ne[1] != 1 || out->ne[2] != 1 || out->ne[3] != 1 || !ggml_is_contiguous(out)) {
        return nullptr;
    }
    bool has_consumer = false;
    for (int j = out_idx + 1; j < cgraph->n_nodes && !has_consumer; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        has_consumer = (n->op == GGML_OP_MUL_MAT || n->op == GGML_OP_MUL_MAT_ID) &&
            n->src[1] == out && ggml_is_quantized(n->src[0]->type);
    }
    if (!has_consumer) {
        return nullptr;
    }
    const int64_t ne_padded = GGML_PAD(out->ne[0], MATRIX_ROW_PADDING);
    const size_t  nbytes    = (size_t) (ne_padded / QK8_1) * sizeof(block_q8_1);
    bool hit = false;
    return (block_q8_1 *) ggml_cuda_q8_1_cache_acquire(ctx, out, /*variant =*/ 0, ne_padded,
        out->nb[1] / sizeof(float), out->nb[2] / sizeof(float), out->nb[3] / sizeof(float), nbytes, hit);
}

static bool ggml_cuda_gdn_fuse_enabled() {
    static const bool on = []() {
        const char * env = getenv("GGML_CUDA_GDN_FUSE");
        return env == nullptr || atoi(env) != 0;
    }();
    return on;
}

struct ggml_cuda_ssm_conv_qk_match {
    ggml_tensor * conv     = nullptr;
    ggml_tensor * silu     = nullptr;
    ggml_tensor * q_dst    = nullptr;
    ggml_tensor * k_dst    = nullptr;
    int64_t       n_k_head = 0;
    float         eps      = 0.0f;
    float         scale    = 1.0f;
};

static bool ggml_cuda_match_ssm_conv_silu_qk_norm(
        const ggml_cgraph * cgraph, int i, ggml_cuda_ssm_conv_qk_match & m) {
    if (!ggml_cuda_gdn_fuse_enabled() || i + 7 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_op ops[8] = {
        GGML_OP_SSM_CONV, GGML_OP_UNARY,
        GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE,
        GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE,
    };
    const int out_nodes[3] = { i + 1, i + 4, i + 7 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 8, ops, out_nodes, 3)) {
        return false;
    }

    ggml_tensor * conv    = cgraph->nodes[i + 0];
    ggml_tensor * silu    = cgraph->nodes[i + 1];
    ggml_tensor * q_view  = cgraph->nodes[i + 2];
    ggml_tensor * q_rms   = cgraph->nodes[i + 3];
    ggml_tensor * q_scale = cgraph->nodes[i + 4];
    ggml_tensor * k_view  = cgraph->nodes[i + 5];
    ggml_tensor * k_rms   = cgraph->nodes[i + 6];
    ggml_tensor * k_scale = cgraph->nodes[i + 7];

    if (ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
            silu->src[0] != conv ||
            q_view->view_src != silu || q_rms->src[0] != q_view || q_scale->src[0] != q_rms ||
            k_view->view_src != silu || k_rms->src[0] != k_view || k_scale->src[0] != k_rms) {
        return false;
    }
    if (conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32 ||
            q_scale->type != GGML_TYPE_F32 || k_scale->type != GGML_TYPE_F32 ||
            conv->src[0]->type != GGML_TYPE_F32 || conv->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t nc  = conv->src[1]->ne[0];
    const int64_t nr  = conv->src[0]->ne[1];
    const int64_t n_t = silu->ne[1];
    const int64_t n_s = silu->ne[2];
    if (nc != 4 || n_t > 32 || nr % 128 != 0 || silu->ne[0] != nr) {
        return false;
    }
    if (q_view->ne[0] != 128 || k_view->ne[0] != 128 ||
            q_view->ne[1] != k_view->ne[1] || q_view->ne[1] <= 0 ||
            2 * q_view->ne[1] * 128 > nr ||
            q_view->ne[2] != n_t || q_view->ne[3] != n_s ||
            k_view->ne[2] != n_t || k_view->ne[3] != n_s) {
        return false;
    }
    const int64_t n_kh = q_view->ne[1];
    if (q_view->view_offs != 0 || k_view->view_offs != (size_t) n_kh * 128 * sizeof(float) ||
            q_view->nb[0] != sizeof(float) || q_view->nb[1] != 128 * sizeof(float) ||
            q_view->nb[2] != silu->nb[1] || q_view->nb[3] != silu->nb[2] ||
            k_view->nb[0] != sizeof(float) || k_view->nb[1] != 128 * sizeof(float) ||
            k_view->nb[2] != silu->nb[1] || k_view->nb[3] != silu->nb[2] ||
            !ggml_is_contiguous(q_scale) || !ggml_is_contiguous(k_scale)) {
        return false;
    }
    float q_eps = 0.0f, k_eps = 0.0f;
    memcpy(&q_eps, q_rms->op_params, sizeof(float));
    memcpy(&k_eps, k_rms->op_params, sizeof(float));
    float q_s = 0.0f, q_b = 0.0f, k_s = 0.0f, k_b = 0.0f;
    memcpy(&q_s, (const float *) q_scale->op_params + 0, sizeof(float));
    memcpy(&q_b, (const float *) q_scale->op_params + 1, sizeof(float));
    memcpy(&k_s, (const float *) k_scale->op_params + 0, sizeof(float));
    memcpy(&k_b, (const float *) k_scale->op_params + 1, sizeof(float));
    if (q_eps != k_eps || q_s != k_s || q_b != 0.0f || k_b != 0.0f || q_eps < 0.0f) {
        return false;
    }

    // Ensure no downstream node reads the Q/K region of silu directly.
    const size_t v_min_offs = (size_t) 2 * n_kh * 128 * sizeof(float);
    for (int j = i + 8; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->view_src == silu) {
            if (n->op != GGML_OP_VIEW || n->view_offs < v_min_offs) {
                return false;
            }
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s] == silu) {
                return false;
            }
        }
    }

    m.conv     = conv;
    m.silu     = silu;
    m.q_dst    = q_scale;
    m.k_dst    = k_scale;
    m.n_k_head = n_kh;
    m.eps      = q_eps;
    m.scale    = q_s;
    return true;
}

struct ggml_cuda_gdn_gates_match {
    const ggml_tensor * alpha    = nullptr;
    const ggml_tensor * ssm_dt   = nullptr;
    const ggml_tensor * ssm_a    = nullptr;
    ggml_tensor       * gate_dst = nullptr;
    const ggml_tensor * beta     = nullptr;
    ggml_tensor       * beta_dst = nullptr;
    int                 n_nodes  = 0;
};

static bool ggml_cuda_match_gdn_gates(const ggml_cgraph * cgraph, int i, ggml_cuda_gdn_gates_match & m) {
    if (!ggml_cuda_gdn_fuse_enabled() || i + 2 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * add_n = cgraph->nodes[i + 0];
    const ggml_tensor * sp_n  = cgraph->nodes[i + 1];
    ggml_tensor       * mul_n = cgraph->nodes[i + 2];
    if (add_n->op != GGML_OP_ADD || sp_n->op != GGML_OP_UNARY || mul_n->op != GGML_OP_MUL ||
            ggml_get_unary_op(sp_n) != GGML_UNARY_OP_SOFTPLUS ||
            sp_n->src[0] != add_n || (mul_n->src[0] != sp_n && mul_n->src[1] != sp_n)) {
        return false;
    }
    const ggml_tensor * alpha = nullptr;
    const ggml_tensor * dt    = nullptr;
    if (ggml_are_same_shape(add_n->src[0], add_n) && ggml_is_vector(add_n->src[1])) {
        alpha = add_n->src[0];
        dt    = add_n->src[1];
    } else if (ggml_are_same_shape(add_n->src[1], add_n) && ggml_is_vector(add_n->src[0])) {
        alpha = add_n->src[1];
        dt    = add_n->src[0];
    } else {
        return false;
    }
    const ggml_tensor * ssm_a = (mul_n->src[0] == sp_n) ? mul_n->src[1] : mul_n->src[0];
    if (!ggml_is_vector(ssm_a) || alpha->ne[3] != 1 ||
            dt->ne[0] != alpha->ne[0] || ssm_a->ne[0] != alpha->ne[0] ||
            alpha->type != GGML_TYPE_F32 || dt->type != GGML_TYPE_F32 ||
            ssm_a->type != GGML_TYPE_F32 || mul_n->type != GGML_TYPE_F32 ||
            alpha->nb[0] != sizeof(float) || !ggml_is_contiguous(dt) ||
            !ggml_is_contiguous(ssm_a) || !ggml_is_contiguous(mul_n)) {
        return false;
    }

    // Try 6-node match including trailing RESHAPE(gate) + VIEW(beta) + SIGMOID(beta).
    if (i + 5 < cgraph->n_nodes) {
        const ggml_op ops6[6] = {
            GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
            GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_UNARY,
        };
        const int out6[2] = { i + 3, i + 5 };
        if (ggml_can_fuse_subgraph(cgraph, i, 6, ops6, out6, 2)) {
            const ggml_tensor * reshape_n = cgraph->nodes[i + 3];
            const ggml_tensor * beta_view = cgraph->nodes[i + 4];
            ggml_tensor       * beta_sig  = cgraph->nodes[i + 5];
            if (reshape_n->view_src == mul_n && reshape_n->view_offs == 0 &&
                    ggml_get_unary_op(beta_sig) == GGML_UNARY_OP_SIGMOID &&
                    beta_sig->src[0] == beta_view &&
                    beta_view->type == GGML_TYPE_F32 && beta_sig->type == GGML_TYPE_F32 &&
                    beta_view->ne[0] == 1 && beta_view->ne[1] == alpha->ne[0] &&
                    beta_view->ne[2] == alpha->ne[1] && beta_view->ne[3] == alpha->ne[2] &&
                    beta_view->nb[0] == sizeof(float) && beta_view->nb[1] == sizeof(float) &&
                    ggml_is_contiguous(beta_sig)) {
                m.alpha    = alpha;
                m.ssm_dt   = dt;
                m.ssm_a    = ssm_a;
                m.gate_dst = mul_n;
                m.beta     = beta_view;
                m.beta_dst = beta_sig;
                m.n_nodes  = 6;
                return true;
            }
        }
    }

    const ggml_op ops3[3] = { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL };
    const int out3[1] = { i + 2 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops3, out3, 1)) {
        return false;
    }
    m.alpha    = alpha;
    m.ssm_dt   = dt;
    m.ssm_a    = ssm_a;
    m.gate_dst = mul_n;
    m.beta     = nullptr;
    m.beta_dst = nullptr;
    m.n_nodes  = 3;
    return true;
}

struct ggml_cuda_rms_norm_mul_gate_match {
    const ggml_tensor * rms     = nullptr;
    const ggml_tensor * w       = nullptr;
    const ggml_tensor * gate_in = nullptr;
    ggml_tensor       * dst     = nullptr;
    bool                is_silu = false;
    int                 n_nodes = 0;
};

static bool ggml_cuda_match_rms_norm_mul_gate(const ggml_cgraph * cgraph, int i, ggml_cuda_rms_norm_mul_gate_match & m) {
    if (!ggml_cuda_gdn_fuse_enabled() || i + 3 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * rms  = cgraph->nodes[i + 0];
    const ggml_tensor * mul0 = cgraph->nodes[i + 1];
    if (rms->op != GGML_OP_RMS_NORM || mul0->op != GGML_OP_MUL ||
            (mul0->src[0] != rms && mul0->src[1] != rms)) {
        return false;
    }
    const ggml_tensor * w = (mul0->src[0] == rms) ? mul0->src[1] : mul0->src[0];
    if (rms->src[0]->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 ||
            mul0->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
            !ggml_is_vector(w) || w->ne[0] != rms->ne[0] || !ggml_is_contiguous(w) ||
            rms->src[0]->nb[0] != sizeof(float)) {
        return false;
    }

    for (int has_view = 1; has_view >= 0; --has_view) {
        const int n_nodes = has_view ? 5 : 4;
        if (i + n_nodes > cgraph->n_nodes) {
            continue;
        }
        const ggml_tensor * view_n = has_view ? cgraph->nodes[i + 2] : nullptr;
        if (has_view && view_n->op != GGML_OP_VIEW && view_n->op != GGML_OP_RESHAPE) {
            continue;
        }
        const ggml_tensor * un_n  = cgraph->nodes[i + (has_view ? 3 : 2)];
        ggml_tensor       * mul1  = cgraph->nodes[i + (has_view ? 4 : 3)];
        if (un_n->op != GGML_OP_UNARY || mul1->op != GGML_OP_MUL) {
            continue;
        }
        const ggml_unary_op uop = ggml_get_unary_op(un_n);
        if (uop != GGML_UNARY_OP_SIGMOID && uop != GGML_UNARY_OP_SILU) {
            continue;
        }
        if (has_view && un_n->src[0] != view_n) {
            continue;
        }
        if (!((mul1->src[0] == mul0 && mul1->src[1] == un_n) ||
              (mul1->src[1] == mul0 && mul1->src[0] == un_n))) {
            continue;
        }
        const ggml_tensor * gate_in = un_n->src[0];
        if (gate_in->type != GGML_TYPE_F32 || mul1->type != GGML_TYPE_F32 ||
                gate_in->nb[0] != sizeof(float) ||
                !ggml_are_same_shape(gate_in, rms->src[0]) ||
                !ggml_are_same_shape(mul1, rms->src[0]) ||
                !ggml_is_contiguous(mul1)) {
            continue;
        }
        ggml_op ops[5];
        ops[0] = GGML_OP_RMS_NORM;
        ops[1] = GGML_OP_MUL;
        if (has_view) {
            ops[2] = view_n->op;
            ops[3] = GGML_OP_UNARY;
            ops[4] = GGML_OP_MUL;
        } else {
            ops[2] = GGML_OP_UNARY;
            ops[3] = GGML_OP_MUL;
        }
        const int out_idx = i + n_nodes - 1;
        if (!ggml_can_fuse_subgraph(cgraph, i, n_nodes, ops, &out_idx, 1)) {
            continue;
        }
        m.rms     = rms;
        m.w       = w;
        m.gate_in = gate_in;
        m.dst     = mul1;
        m.is_silu = (uop == GGML_UNARY_OP_SILU);
        m.n_nodes = n_nodes;
        return true;
    }
    return false;
}

struct ggml_cuda_moe_shared_gate_add_match {
    const ggml_tensor * moe_out = nullptr;
    const ggml_tensor * shexp   = nullptr;
    const ggml_tensor * gate_in = nullptr;
    ggml_tensor       * dst     = nullptr;
};

static bool ggml_cuda_match_moe_shared_gate_add(const ggml_cgraph * cgraph, int i, ggml_cuda_moe_shared_gate_add_match & m) {
    if (!ggml_cuda_gdn_fuse_enabled() || i + 2 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_op ops[3] = { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
    const int out_idx = i + 2;
    if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops, &out_idx, 1)) {
        return false;
    }
    const ggml_tensor * sig_n = cgraph->nodes[i + 0];
    const ggml_tensor * mul_n = cgraph->nodes[i + 1];
    ggml_tensor       * add_n = cgraph->nodes[i + 2];
    if (ggml_get_unary_op(sig_n) != GGML_UNARY_OP_SIGMOID) {
        return false;
    }
    if ((mul_n->src[0] != sig_n && mul_n->src[1] != sig_n) ||
            (add_n->src[0] != mul_n && add_n->src[1] != mul_n)) {
        return false;
    }
    const ggml_tensor * gate_in = sig_n->src[0];
    const ggml_tensor * shexp   = (mul_n->src[0] == sig_n) ? mul_n->src[1] : mul_n->src[0];
    const ggml_tensor * moe_out = (add_n->src[0] == mul_n) ? add_n->src[1] : add_n->src[0];
    if (gate_in->type != GGML_TYPE_F32 || shexp->type != GGML_TYPE_F32 ||
            moe_out->type != GGML_TYPE_F32 || add_n->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(gate_in) || !ggml_is_contiguous(shexp) ||
            !ggml_is_contiguous(moe_out) || !ggml_is_contiguous(add_n) ||
            !ggml_are_same_shape(shexp, add_n) || !ggml_are_same_shape(moe_out, add_n) ||
            gate_in->ne[0] != 1 || gate_in->ne[1] != add_n->ne[1] ||
            gate_in->ne[2] != add_n->ne[2] || gate_in->ne[3] != add_n->ne[3]) {
        return false;
    }
    m.moe_out = moe_out;
    m.shexp   = shexp;
    m.gate_in = gate_in;
    m.dst     = add_n;
    return true;
}

// ADD -> RMS_NORM -> MUL, the ADD stays a graph output. Does not depend on the batch size.
static bool ggml_cuda_match_add_rms_norm_mul(const ggml_cgraph * cgraph, const int i) {
    return i >= 0 && i + 2 < cgraph->n_nodes && cgraph->nodes[i]->op == GGML_OP_ADD &&
        ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL }, { i, i + 2 }) &&
        ggml_cuda_add_rms_norm_mul_supported(cgraph->nodes[i], cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
}

// The fused kernel runs one block per row, so the output may be in place of an input but must not be shifted against it.
static bool ggml_cuda_add_rms_norm_mul_ranges_ok(const ggml_tensor * add, const ggml_tensor * rms_norm, const ggml_tensor * mul) {
    for (int s = 0; s < 2; ++s) {
        if (add->src[s]->data != mul->data && ggml_cuda_tensors_overlap(add->src[s], mul)) {
            return false;
        }
    }
    const ggml_tensor * w = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    return !ggml_cuda_tensors_overlap(add, mul) && !ggml_cuda_tensors_overlap(w, mul);
}
