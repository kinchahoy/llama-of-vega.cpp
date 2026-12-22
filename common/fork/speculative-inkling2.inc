// part of speculative.cpp, included there

struct common_speculative_impl_inkling2_dspark final : public common_speculative_impl_draft_dflash {
    std::vector<common_params_sampling> sampler_cfg;
    std::vector<std::mt19937> rng;
    std::vector<int64_t> seeds;

    common_speculative_impl_inkling2_dspark(const common_params_speculative & config, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(config, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK), rng(n_seq), seeds(n_seq, -1) {
        const auto * model = llama_get_model(params.ctx_dft);
        char buf[32];
        if (llama_model_meta_val_str(model, "dflash.sample_from_anchor", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "false") != 0 || causal_attn || n_embd_tgt != n_embd_dec ||
                target_layer_ids[target_layer_ids_n - 1] != llama_model_n_layer(llama_get_model(params.ctx_tgt))) {
            throw std::runtime_error("invalid Inkling2 DSpark target or attention configuration");
        }
        if (params.p_min > 0) {
            throw std::runtime_error("Inkling2 DSpark has no confidence head: please set --spec-draft-p-min 0");
        }
        if (llama_n_ubatch(params.ctx_dft) < (uint32_t) block_size || llama_n_batch(params.ctx_dft) < (uint32_t) block_size) {
            throw std::runtime_error("Inkling2 DSpark requires a draft batch and ubatch of at least one block");
        }
        init_context_features();
        init({ block_size - 1, false, true, false });
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
        if ((size_t) seq_id < seeds.size()) {
            seeds[seq_id] = -1;
        }
        if ((size_t) seq_id < sampler_cfg.size()) {
            sampler_cfg[seq_id].temp = NAN;
        }
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        if (!ensure_replayed(dparams)) {
            return;
        }
        auto * ctx = params.ctx_dft;
        const size_t width = n_embd_dec;
        struct block_data {
            llama_seq_id seq_id;
            int32_t count;
            std::vector<float> hidden;
            std::vector<float> input; // state, hidden row, committed context
        };
        std::vector<block_data> blocks;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting || dp.pos0 < 1) {
                continue;
            }
            if ((uint64_t) dp.pos0 + block_size > llama_n_ctx_seq(ctx)) {
                continue;
            }
            const size_t slot = (size_t) seq_id*context_rows + (dp.pos0 - 1) % context_rows;
            if (context_pos[slot] != dp.pos0 - 1) {
                continue;
            }
            const int32_t count = dp.n_max >= 0 ? std::min(params.n_max, dp.n_max) : params.n_max;
            if (count < params.n_min || count == 0) {
                continue;
            }
            const bool sample = params.probabilistic && dp.result_q && dp.temp > 0;
            const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
            const bool backend = params.backend_sampling && n_vocab > 1 && n_vocab <= (1 << 23) && (size_t) count < 2*width;
            std::mt19937 next_rng;
            std::vector<float> input;
            if (backend) {
                input.resize(3*width);
                std::copy_n(context_embd.data() + slot*width, width, input.data());
                if (sample) {
                    if (seeds[seq_id] != dp.seed) {
                        rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
                        seeds[seq_id] = dp.seed;
                    }
                    next_rng = rng[seq_id];
                    input[width] = std::max(dp.temp, std::numeric_limits<float>::min());
                    for (int i = 0; i < count; ++i) {
                        input[width + 1 + i] = float(next_rng() >> 8);
                    }
                }
            }
            batch.clear();
            for (int i = 0; i < block_size; ++i) {
                int row = batch.add(i == 0 ? dp.id_last : mask_token_id, dp.pos0 + i, seq_id, backend && i > 0 && i <= count);
                if (backend) {
                    batch.set_embd_state(row, { input.data(), 1, input.size() });
                }
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                LOG_WRN("%s: draft block decode failed for sequence %d\n", __func__, seq_id);
                continue;
            }
            if (backend) {
                bool valid = true;
                for (int i = 1; valid && i <= count; ++i) {
                    const auto id = llama_get_sampled_token_ith(ctx, i);
                    valid = id >= 0 && id < n_vocab;
                    dp.result->push_back(id);
                    if (sample && valid) {
                        const float * probs = llama_get_sampled_probs_ith(ctx, i);
                        if (!probs) {
                            valid = false;
                            break;
                        }
                        auto & row = dp.result_q->emplace_back(n_vocab);
                        double sum = 0;
                        for (int j = 0; j < n_vocab; ++j) {
                            row[j] = { j, 0.0f, probs[j] };
                            valid &= probs[j] >= 0;
                            sum += probs[j];
                        }
                        valid &= sum == 1 && probs[id] > 0;
                    }
                }
                if (!valid) {
                    LOG_WRN("%s: invalid Inkling2 proposal block for sequence %d\n", __func__, seq_id);
                    dp.result->clear();
                    if (dp.result_q) {
                        dp.result_q->clear();
                    }
                } else if (sample) {
                    rng[seq_id] = next_rng;
                }
                continue;
            }
            const float * rows = llama_get_embeddings_nextn(ctx);
            blocks.push_back({ seq_id, count, {}, {} });
            auto & block = blocks.back();
            block.hidden.assign(rows + width, rows + (count + 1)*width);
            block.input.resize(3*width);
            std::copy_n(context_embd.data() + slot*width, width, block.input.data() + 2*width);
            spec_retune(smpls, sampler_cfg, llama_get_model(ctx), seq_id, sample ? dp.temp : 0.0f, dp.seed, 0);
        }

        for (int step = 0; step < params.n_max; ++step) {
            batch.clear();
            std::vector<block_data *> active;
            for (auto & block : blocks) {
                if (step >= block.count) {
                    continue;
                }
                auto & dp = dparams[block.seq_id];
                const llama_token prev = step ? dp.result->back() : dp.id_last;
                const int row = batch.add(prev, dp.pos0 + block_size, block.seq_id, true);
                std::copy_n(block.hidden.data() + step*width, width, block.input.data() + width);
                batch.set_embd_state(row, { block.input.data(), 1, block.input.size() });
                active.push_back(&block);
            }
            if (active.empty()) {
                break;
            }
            const int32_t capacity = std::min(llama_n_batch(ctx), llama_n_ubatch(ctx));
            for (int32_t off = 0; off < batch.size(); off += capacity) {
                const int32_t count = std::min(capacity, batch.size() - off);
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get_sub_batch(off, count)) != 0) {
                    LOG_WRN("%s: draft head encode failed\n", __func__);
                    for (int32_t i = 0; i < count; ++i) {
                        active[off + i]->count = step;
                    }
                    continue;
                }
                const float * states = llama_get_embeddings_nextn(ctx);
                for (int32_t i = 0; i < count; ++i) {
                    auto & block = *active[off + i];
                    auto & dp = dparams[block.seq_id];
                    auto * sampler = smpls[block.seq_id].get();
                    const llama_token id = common_sampler_sample(sampler, ctx, i, true);
                    dp.result->push_back(id);
                    if (params.probabilistic && dp.result_q && dp.temp > 0) {
                        const auto * q = common_sampler_get_candidates(sampler, false);
                        dp.result_q->emplace_back(q->data, q->data + q->size);
                    }
                    common_sampler_accept(sampler, id, true);
                    std::copy_n(states + i*width, width, block.input.data());
                }
            }
        }
        for (const auto & block : blocks) {
            auto & dp = dparams[block.seq_id];
            if ((int) dp.result->size() < params.n_min) {
                dp.result->clear();
                if (dp.result_q) {
                    dp.result_q->clear();
                }
            }
        }
    }
};
