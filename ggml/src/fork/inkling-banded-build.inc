// part of ggml.c, included there

struct ggml_tensor * ggml_flash_attn_ext_banded(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * mask,
        struct ggml_tensor  * rel_logits,
        float                 scale,
        int64_t               rel_extent) {
    GGML_ASSERT(ggml_can_mul_mat(k, q));
    GGML_ASSERT(q->type == GGML_TYPE_F32);
    GGML_ASSERT(q->ne[3] == k->ne[3]);
    GGML_ASSERT(q->ne[3] == v->ne[3]);
    GGML_ASSERT(q->ne[2] % k->ne[2] == 0);
    GGML_ASSERT(q->ne[2] % v->ne[2] == 0);

    GGML_ASSERT(rel_logits != NULL);
    GGML_ASSERT(rel_logits->type == GGML_TYPE_F32 ||
                rel_logits->type == GGML_TYPE_F16 ||
                rel_logits->type == GGML_TYPE_BF16);
    GGML_ASSERT(rel_extent > 0);
    GGML_ASSERT(rel_logits->ne[0] == rel_extent);
    GGML_ASSERT(rel_logits->ne[1] == q->ne[2]);
    GGML_ASSERT(rel_logits->ne[2] == q->ne[1]);
    GGML_ASSERT(rel_logits->ne[3] == 1 || rel_logits->ne[3] == q->ne[3]);

    if (mask) {
        GGML_ASSERT(mask->type == GGML_TYPE_F16);
        GGML_ASSERT(ggml_is_contiguous(mask));
        GGML_ASSERT(q->ne[2] % mask->ne[2] == 0);
        GGML_ASSERT(q->ne[3] % mask->ne[3] == 0);
    }

    int64_t ne[4] = { v->ne[0], q->ne[2], q->ne[1], q->ne[3] };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    float params[] = { scale, 0.0f, 0.0f };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_FLASH_ATTN_EXT_BANDED;
    result->src[0] = q;
    result->src[1] = k;
    result->src[2] = v;
    result->src[3] = mask;
    result->src[6] = rel_logits;

    return result;
}
