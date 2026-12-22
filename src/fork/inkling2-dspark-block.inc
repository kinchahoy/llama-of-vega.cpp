// part of dspark.cpp, included there

static ggml_tensor * inkling2_argmax(ggml_context * ctx, ggml_tensor * logits) {
    // The host sampler takes the lowest ID on ties. Backend argmax tie rules differ.
    const int64_t n = logits->ne[0];
    auto * peak = ggml_get_rows(ctx, ggml_reshape_2d(ctx, logits, 1, n), ggml_argmax(ctx, logits));
    auto * below = ggml_step(ctx, ggml_sub(ctx, ggml_repeat(ctx, peak, logits), logits));
    auto * rank = ggml_scale_bias(ctx, ggml_arange(ctx, 0, n, 1), -1, n);
    return ggml_argmax(ctx, ggml_sub(ctx, rank, ggml_scale(ctx, below, n)));
}

// Integer prefix sums stay exact regardless of the backend scan order.
static ggml_tensor * inkling2_draw(ggml_context * ctx, ggml_tensor * logits, ggml_tensor * temperature,
        ggml_tensor * ticket, ggml_tensor * & q) {
    const int64_t n = logits->ne[0];
    constexpr float tickets = 16777216.0f;
    GGML_ASSERT(n > 1 && n <= (1 << 23));

    // A nonfinite logit invalidates the row. Zero logits give a uniform proposal.
    auto * finite = ggml_step(ctx, ggml_scale_bias(ctx, ggml_abs(ctx, logits), -1.0f, FLT_MAX));
    auto * valid = ggml_step(ctx, ggml_scale_bias(ctx, ggml_sum(ctx, finite), 1.0f, 0.5f - n));
    auto * rows = ggml_concat(ctx, ggml_fill(ctx, logits, 0), logits, 1);
    auto * safe = ggml_get_rows(ctx, rows, ggml_cast(ctx, valid, GGML_TYPE_I32));
    auto * peak = ggml_get_rows(ctx, ggml_reshape_2d(ctx, safe, 1, n), ggml_argmax(ctx, safe));
    auto * probs = ggml_soft_max(ctx, ggml_div(ctx, ggml_sub(ctx, safe, peak), temperature));

    int radix = 1;
    while (radix < 256 && 2LL*radix*n <= (1 << 24)) {
        radix *= 2;
    }
    auto * weights = ggml_scale(ctx, probs, tickets/2);
    auto * hi = ggml_floor(ctx, weights);
    auto * fraction = ggml_scale(ctx, ggml_sub(ctx, weights, hi), radix);
    auto * mid = ggml_floor(ctx, fraction);
    auto * lo = ggml_round(ctx, ggml_scale(ctx, ggml_sub(ctx, fraction, mid), radix));
    auto * fine = ggml_add(ctx, ggml_cumsum(ctx, mid), ggml_scale(ctx, ggml_cumsum(ctx, lo), 1.0f/radix));
    auto * prefix = ggml_add(ctx, ggml_cumsum(ctx, hi), ggml_scale(ctx, fine, 1.0f/radix));
    auto * total = ggml_view_1d(ctx, prefix, 1, (n - 1)*prefix->nb[0]);
    auto * inner = ggml_div(ctx, ggml_view_1d(ctx, prefix, n - 1, 0), total);
    inner = ggml_clamp(ctx, ggml_round(ctx, ggml_scale(ctx, inner, tickets)), 0, tickets);

    auto * upper = ggml_concat(ctx, inner, ggml_fill(ctx, ticket, tickets), 0);
    auto * lower = ggml_concat(ctx, ggml_fill(ctx, ticket, 0), inner, 0);
    q = ggml_scale(ctx, ggml_sub(ctx, upper, lower), 1.0f/tickets);
    auto * above = ggml_step(ctx, ggml_sub(ctx, inner, ticket));
    return ggml_cast(ctx, ggml_scale_bias(ctx, ggml_sum(ctx, above), -1, n - 1), GGML_TYPE_I32);
}

struct inkling2_block_input : llm_graph_input_i {
    ggml_tensor * context;
    ggml_tensor * draws = nullptr;

    void set_input(const llama_ubatch * ubatch) override {
        ggml_backend_tensor_set(context, ubatch->embd_state, 0, ggml_nbytes(context));
        if (draws) {
            ggml_backend_tensor_set(draws, ubatch->embd_state + context->ne[0], 0, ggml_nbytes(draws));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        return params.ubatch.embd_state && (params.ubatch.embd_state[context->ne[0]] > 0) == (draws != nullptr);
    }
};

void llama_model_dflash::graph_dspark::build_inkling2_block(ggml_tensor * tokens, ggml_tensor * hidden) {
    GGML_ASSERT(ubatch.n_seqs_unq == 1 && n_tokens == hparams.dflash_block_size && n_outputs < n_tokens);
    auto inp = std::make_unique<inkling2_block_input>();
    inp->context = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_embd);
    ggml_set_input(inp->context);
    if (ubatch.embd_state[n_embd] > 0) {
        inp->draws = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_outputs + 1);
        ggml_set_input(inp->draws);
    }
    ggml_backend_t backend = nullptr;
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        auto * candidate = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_get_device(candidate) == model.dev_output()) {
            backend = candidate;
            break;
        }
    }
    auto * prev = ggml_view_1d(ctx0, tokens, 1, 0);
    auto * state = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, hparams.dspark_context_rank), 0);
    for (int i = 0; i < n_outputs; ++i) {
        auto * row = ggml_view_1d(ctx0, hidden, n_embd, (i + 1)*hidden->nb[1]);
        auto * features = ggml_concat(ctx0, row, inp->context, 0);
        auto * logits = inkling2_head_step(*this, model, state, prev, features, row);
        ggml_build_forward_expand(gf, logits);
        const int first = ggml_graph_n_nodes(gf);
        if (inp->draws) {
            auto * temp = ggml_view_1d(ctx0, inp->draws, 1, 0);
            auto * ticket = ggml_view_1d(ctx0, inp->draws, 1, (i + 1)*sizeof(float));
            ggml_tensor * q;
            prev = inkling2_draw(ctx0, logits, temp, ticket, q);
            cb(q, "dspark_q", i);
            res->t_sampled_probs.push_back(q);
            res->t_sampling_all.push_back(q);
            ggml_build_forward_expand(gf, q);
        } else {
            prev = inkling2_argmax(ctx0, logits);
        }
        cb(prev, "dspark_token", i);
        res->t_sampled.push_back(prev);
        res->t_sampling_all.push_back(prev);
        ggml_build_forward_expand(gf, prev);
        for (int j = first; backend && j < ggml_graph_n_nodes(gf); ++j) {
            auto * node = ggml_graph_node(gf, j);
            if (!node->view_src && ggml_backend_supports_op(backend, node)) {
                ggml_backend_sched_set_tensor_backend(sched, node, backend);
            }
        }
    }
    res->add_input(std::move(inp));
}
