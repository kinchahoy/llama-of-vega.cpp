// part of ggml.c, included there

// ggml_dsv4_hc_mix

struct ggml_tensor * ggml_dsv4_hc_mix(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * w_norm,
        struct ggml_tensor  * w_down,
        struct ggml_tensor  * w_inject,
        struct ggml_tensor  * w_up,
        float                 eps) {
    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(w_norm->type == GGML_TYPE_F32);
    GGML_ASSERT(w_inject == NULL || w_inject->type == GGML_TYPE_F32);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];
    const int64_t n_lo     = w_down->ne[1] - (w_inject ? 0 : hc);

    GGML_ASSERT(hc > 0 && n_lo > 0);
    GGML_ASSERT(x->ne[3] == 1);
    GGML_ASSERT(ggml_nelements(w_norm) == hc*n_embd);
    GGML_ASSERT(w_down->ne[0] == hc*n_embd);
    GGML_ASSERT(w_inject == NULL || (w_inject->ne[0] == hc*n_embd && w_inject->ne[1] == hc));
    GGML_ASSERT(w_up->ne[0] == n_lo && w_up->ne[1] == hc*n_embd);

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (n_embd + hc)*n_tokens);

    ggml_set_op_params_f32(result, 0, eps);

    result->op     = GGML_OP_DSV4_HC_MIX;
    result->src[0] = x;
    result->src[1] = w_norm;
    result->src[2] = w_down;
    result->src[3] = w_inject;
    result->src[4] = w_up;

    return result;
}
