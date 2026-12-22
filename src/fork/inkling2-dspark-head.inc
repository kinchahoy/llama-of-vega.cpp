// part of dspark.cpp, included there

void llama_model_dflash::load_tensors_inkling2_head() {
    LLAMA_LOAD_LOCALS;
    const int64_t rank = hparams.dspark_context_rank;
    if (n_vocab != hparams.n_vocab_unpadded || n_vocab > hparams.n_vocab_padded) {
        throw std::runtime_error("Inkling2 DSpark tokenizer does not match the unpadded vocabulary");
    }
    output_norm         = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,       "weight"), {n_embd}, 0);
    dspark_mask_embd    = create_tensor(tn(LLM_TENSOR_DSPARK_MASK_EMBD,  "weight"), {n_embd}, 0);
    dspark_fuse         = create_tensor(tn(LLM_TENSOR_DSPARK_FUSE,       "weight"), {(int64_t) target_layer_ids.size(), n_layer + 1}, 0);
    dspark_norm         = create_tensor(tn(LLM_TENSOR_DSPARK_NORM,       "weight"), {n_embd}, 0);
    dspark_markov_w1    = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W1,  "weight"), {rank, hparams.n_vocab_padded}, 0);
    dspark_joint_proj   = create_tensor(tn(LLM_TENSOR_DSPARK_JOINT_PROJ, "weight"), {2*n_embd + 2*rank, 3*rank}, 0);
    dspark_joint_proj_b = create_tensor(tn(LLM_TENSOR_DSPARK_JOINT_PROJ, "bias"),   {3*rank}, 0);
    dspark_hidden_out   = create_tensor(tn(LLM_TENSOR_DSPARK_HIDDEN_OUT, "weight"), {rank, n_embd}, 0);
    dspark_hidden_out_b = create_tensor(tn(LLM_TENSOR_DSPARK_HIDDEN_OUT, "bias"),   {n_embd}, 0);
    for (int il = 0; il < n_layer; ++il) {
        auto & layer = layers[il];
        layer.dflare_norm     = create_tensor(tn(LLM_TENSOR_DFLARE_NORM,     "weight", il), {n_embd}, 0);
        layer.attn_k_ctx      = create_tensor(tn(LLM_TENSOR_ATTN_K_CTX,      "weight", il), {n_embd, n_embd_k_gqa}, 0);
        layer.attn_v_ctx      = create_tensor(tn(LLM_TENSOR_ATTN_V_CTX,      "weight", il), {n_embd, n_embd_v_gqa}, 0);
        layer.attn_k_ctx_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_CTX_NORM, "weight", il), {n_embd_head_k}, 0);
    }
}

ggml_tensor * llama_model_dflash::graph_base::mix_target_features(ggml_tensor * features, int row, ggml_tensor * norm) {
    const int64_t count = model.target_layer_ids.size();
    auto * weights = ggml_soft_max(ctx0, ggml_view_1d(ctx0, model.dspark_fuse, count, row*model.dspark_fuse->nb[1]));
    auto * x = ggml_reshape_3d(ctx0, features, n_embd, count, n_tokens);
    x = ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 0, 2, 3));
    x = ggml_sum_rows(ctx0, ggml_mul(ctx0, x, weights));
    return build_norm(ggml_reshape_2d(ctx0, x, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, -1);
}

ggml_tensor * llama_model_dflash::graph_base::build_inkling2_embd(ggml_tensor * inp_tokens) {
    const auto & target = *llama_get_model(cparams.ctx_other);
    if ((target.arch != LLM_ARCH_INKLING2 && target.arch != LLM_ARCH_INKLING2_LOOP) ||
            target.hparams.n_embd != hparams.n_embd || !target.tok_norm || !target.output ||
            target.output->ne[1] != hparams.n_vocab_padded) {
        throw std::runtime_error("Inkling2 DSpark requires a matching Inkling2 target");
    }
    const int64_t n_seq = ubatch.n_seqs_unq;
    const int64_t rows = n_tokens/n_seq;
    auto * anchor = ggml_cont_1d(ctx0, ggml_view_2d(ctx0, inp_tokens, 1, n_seq, rows*inp_tokens->nb[0], 0), n_seq);
    auto * inpL = ggml_get_rows(ctx0, target.tok_embd, anchor);
    inpL = ggml_mul(ctx0, ggml_rms_norm(ctx0, inpL, target.hparams.f_norm_rms_eps), target.tok_norm);
    inpL = ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_seq);
    if (rows > 1) {
        auto * masks = ggml_repeat_4d(ctx0, model.dspark_mask_embd, n_embd, rows - 1, n_seq, 1);
        inpL = ggml_concat(ctx0, inpL, masks, 1);
    }
    inpL = ggml_reshape_2d(ctx0, inpL, n_embd, n_tokens);
    inp_attn_iswa->self_attn_mask_swa.block_uniform = true;
    return inpL;
}

static ggml_tensor * dspark_recurrent_step(ggml_context * ctx, const llama_model & model,
        ggml_tensor * & state, ggml_tensor * prev_embd, ggml_tensor * features) {
    auto * joint = ggml_concat(ctx, ggml_concat(ctx, state, prev_embd, 0), features, 0);
    joint = ggml_add(ctx, ggml_mul_mat(ctx, model.dspark_joint_proj, joint), model.dspark_joint_proj_b);
    const int64_t rank = state->ne[0];
    const auto chunk = [&](int k) {
        return ggml_cont(ctx, ggml_view_2d(ctx, joint, rank, joint->ne[1], joint->nb[1], k*rank*joint->nb[0]));
    };
    auto * gate = ggml_sigmoid(ctx, chunk(0));
    auto * cand = ggml_tanh(ctx, chunk(1));
    state = ggml_add(ctx, cand, ggml_mul(ctx, gate, ggml_sub(ctx, state, cand)));
    return ggml_tanh(ctx, chunk(2));
}

static ggml_tensor * inkling2_head_step(llm_graph_context & g, const llama_model & model, ggml_tensor * & state,
        ggml_tensor * prev, ggml_tensor * features, ggml_tensor * hidden) {
    auto * prev_embd = ggml_get_rows(g.ctx0, model.dspark_markov_w1, prev);
    ggml_set_name(prev_embd, "dspark_prev_embd");
    auto * latent = dspark_recurrent_step(g.ctx0, model, state, prev_embd, features);
    auto * correction = ggml_add(g.ctx0, g.build_lora_mm(model.dspark_hidden_out, latent), model.dspark_hidden_out_b);
    auto * output = llama_model_dflash::get_lm_head(g, model);
    auto * logits = g.build_lora_mm(output, ggml_add(g.ctx0, hidden, correction));
    ggml_prec_set_acc(logits, GGML_PREC_F32);
    logits = ggml_cont(g.ctx0, ggml_view_2d(g.ctx0, logits, model.hparams.n_vocab_unpadded, hidden->ne[1], logits->nb[1], 0));
    const float cap = model.hparams.f_final_logit_softcapping;
    return ggml_scale(g.ctx0, ggml_tanh(g.ctx0, ggml_scale(g.ctx0, logits, 1.0f/cap)), cap);
}

llama_model_dflash::graph_inkling2_head::graph_inkling2_head(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t rank = hparams.dspark_context_rank;
    const int64_t width = 3*n_embd;
    auto inp = std::make_unique<llm_graph_input_embd_h>(n_embd, width);
    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);
    inp->h = build_inp_embd_state(inp.get(), width);
    auto * state = ggml_view_2d(ctx0, inp->h, rank, n_tokens, inp->h->nb[1], 0);
    auto * features = ggml_view_2d(ctx0, inp->h, 2*n_embd, n_tokens, inp->h->nb[1], n_embd*sizeof(float));
    auto * hidden = ggml_view_2d(ctx0, features, n_embd, n_tokens, features->nb[1], 0);
    res->t_logits = inkling2_head_step(*this, model, state, inp->tokens, features, hidden);
    res->t_h_nextn = ggml_pad(ctx0, state, n_embd - rank, 0, 0, 0);
    ggml_build_forward_expand(gf, res->t_h_nextn);
    res->add_input(std::move(inp));
}
