// part of llama-context.cpp, included there

void llama_sched_reserve(llama_context * ctx) {
    ctx->sched_reserve();
}

float * llama_set_embeddings_layer_inp_accum(llama_context * ctx, int32_t n_tokens_cap) {
    return ctx->set_embeddings_layer_inp_accum(n_tokens_cap);
}

const float * llama_get_embeddings_layer_inp_accum_seq(
        llama_context * ctx, uint32_t lid, llama_seq_id seq_id) {
    return ctx->get_embeddings_layer_inp_accum_seq(lid, seq_id);
}

uint64_t llama_layer_inp_accum_span_epoch(
        llama_context * ctx, llama_seq_id seq_id, llama_pos p0, int32_t n_tokens) {
    return ctx->layer_inp_accum_span_epoch(seq_id, p0, n_tokens);
}

bool llama_layer_inp_accum_wait_epoch(llama_context * ctx, uint64_t epoch) {
    return ctx->layer_inp_accum_wait_epoch(epoch);
}

bool llama_layer_inp_accum_ready_epoch(llama_context * ctx, uint64_t epoch) {
    return ctx->layer_inp_accum_ready_epoch(epoch);
}

void llama_set_mtp_prefill_kv_only(llama_context * ctx, bool value) {
    ctx->set_mtp_prefill_kv_only(value);
}

float * llama_set_embeddings_pre_norm_accum(llama_context * ctx, int32_t n_tokens_cap) {
    return ctx->set_embeddings_pre_norm_accum(n_tokens_cap);
}

float * llama_get_embeddings_pre_norm_accum(llama_context * ctx) {
    return ctx->get_embeddings_pre_norm_accum();
}
