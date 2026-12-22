// part of ggml.c, included there

// ggml_clip_rows

struct ggml_tensor * ggml_clip_rows(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * scale,
        float                 threshold) {
    GGML_ASSERT(a->type == GGML_TYPE_F32);
    GGML_ASSERT(scale == NULL || (scale->type == GGML_TYPE_F32 && scale->ne[0] == a->ne[0] && scale->ne[1] == a->ne[1]));

    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    ggml_set_op_params_f32(result, 0, threshold);

    result->op     = GGML_OP_CLIP_ROWS;
    result->src[0] = a;
    result->src[1] = scale;

    return result;
}

// ggml_res_mix

struct ggml_tensor * ggml_res_mix(
        struct ggml_context * ctx,
        struct ggml_tensor  * query,
        struct ggml_tensor ** states,
        int                   n_states) {
    GGML_ASSERT(n_states >= 1 && n_states + 1 <= GGML_MAX_SRC);
    GGML_ASSERT(query->type == GGML_TYPE_F32 && query->ne[0] == states[0]->ne[0]);

    struct ggml_tensor * result = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, query->ne[0], query->ne[1], states[0]->ne[1]);

    result->op     = GGML_OP_RES_MIX;
    result->src[0] = query;
    for (int i = 0; i < n_states; ++i) {
        GGML_ASSERT(states[i]->type == GGML_TYPE_F32 && ggml_are_same_shape(states[i], states[0]));
        result->src[i + 1] = states[i];
    }

    return result;
}

// ggml_loop_gate

struct ggml_tensor * ggml_loop_gate(
        struct ggml_context * ctx,
        struct ggml_tensor  * cur,
        struct ggml_tensor  * message,
        struct ggml_tensor  * gain,
        struct ggml_tensor  * forget) {
    GGML_ASSERT(cur->type == GGML_TYPE_F32 && message->type == GGML_TYPE_F32 && gain->type == GGML_TYPE_F32 && forget->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_are_same_shape(cur, message) && ggml_are_same_shape(cur, gain) && ggml_are_same_shape(cur, forget));

    struct ggml_tensor * result = ggml_dup_tensor(ctx, cur);

    result->op     = GGML_OP_LOOP_GATE;
    result->src[0] = cur;
    result->src[1] = message;
    result->src[2] = gain;
    result->src[3] = forget;

    return result;
}

// ggml_rms_norm_cat

struct ggml_tensor * ggml_rms_norm_cat(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        float                 eps) {
    GGML_ASSERT(a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && ggml_are_same_shape(a, b));
    GGML_ASSERT(a->ne[2] == 1 && a->ne[3] == 1);

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2*a->ne[0], a->ne[1]);

    result->op     = GGML_OP_RMS_NORM_CAT;
    result->src[0] = a;
    result->src[1] = b;
    ggml_set_op_params(result, &eps, sizeof(eps));

    return result;
}

// ggml_sconv_res

struct ggml_tensor * ggml_sconv_res(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * weight,
        struct ggml_tensor  * cur,
        struct ggml_tensor  * dynamic,
        float                 scale) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && weight->type == GGML_TYPE_F32 && cur->type == GGML_TYPE_F32);
    GGML_ASSERT(cur->ne[0] == x->ne[1] && cur->ne[0] == weight->ne[1] && x->ne[0] >= weight->ne[0]);
    GGML_ASSERT(cur->ne[1] == (x->ne[0] - weight->ne[0] + 1)*x->ne[2]);
    GGML_ASSERT(!dynamic || (dynamic->type == GGML_TYPE_F32 && dynamic->ne[1] == cur->ne[1] && dynamic->ne[0] % weight->ne[0] == 0 && cur->ne[0] % (dynamic->ne[0]/weight->ne[0]) == 0));

    struct ggml_tensor * result = ggml_dup_tensor(ctx, cur);

    result->op     = GGML_OP_SCONV_RES;
    result->src[0] = x;
    result->src[1] = weight;
    result->src[2] = cur;
    result->src[3] = dynamic;
    ggml_set_op_params(result, &scale, sizeof(scale));

    return result;
}
