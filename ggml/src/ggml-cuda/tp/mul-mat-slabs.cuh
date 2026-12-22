// part of mm.cu, included there

static bool ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// Number of token slabs for an AllReduce input mat-mul in prefill. GGML_CUDA_AR_SLABS=0 or 1 disables the overlap.
static int ggml_cuda_ar_slab_count() {
    static const int n = [] {
        const char * e = getenv("GGML_CUDA_AR_SLABS");
        const int v = e != nullptr ? atoi(e) : 4;
        return std::max(0, std::min(v, ggml_cuda_ar_slab_state::MAX_SLABS));
    }();
    return n;
}

static constexpr int64_t GGML_CUDA_AR_SLAB_MIN_ROWS = 256;

// Meta-backend hook: mark (or with nullptr, unmark) the node whose output the next AllReduce reads.
// Returns false and leaves nothing marked when the node does not qualify for slab overlap.
bool ggml_backend_cuda_ar_slab_mark(ggml_backend_t backend, ggml_tensor * t) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ctx->ar_slab.target = nullptr;
    ctx->ar_slab.done   = false;
    if (t == nullptr || ggml_cuda_ar_slab_count() < 2 || t->op != GGML_OP_MUL_MAT || t->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(t) || t->ne[2] != 1 || t->ne[3] != 1 || t->ne[1] < 2*GGML_CUDA_AR_SLAB_MIN_ROWS ||
            t->src[1]->type != GGML_TYPE_F32 || t->src[1]->ne[2] != 1 || t->src[1]->ne[3] != 1) {
        return false;
    }
    ctx->ar_slab.target = t;
    return true;
}

// Compute dst in token slabs and record ar_slab.ready[k] after slab k.
static void ggml_cuda_mul_mat_ar_slabs(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_cuda_ar_slab_state & st = ctx.ar_slab;
    const int     n_req = ggml_cuda_ar_slab_count();
    const int64_t ne1   = dst->ne[1];
    const int64_t rows  = std::max(GGML_CUDA_AR_SLAB_MIN_ROWS, GGML_PAD((ne1 + n_req - 1) / n_req, 128));
    const int     n     = (int) ((ne1 + rows - 1) / rows);

    st.target = nullptr; // the per-slab calls below must take the normal path
    for (int k = 0; k < n; k++) {
        if (st.ready[k] == nullptr) {
            CUDA_CHECK(cudaEventCreateWithFlags(&st.ready[k], cudaEventDisableTiming));
        }
        const int64_t r0 = k*rows;
        const int64_t nr = std::min(rows, ne1 - r0);

        ggml_tensor src1_k = *src1;
        src1_k.ne[1] = nr;
        src1_k.nb[2] = src1_k.nb[1]*nr;
        src1_k.nb[3] = src1_k.nb[2];
        src1_k.data  = (char *) src1->data + r0*src1->nb[1];

        ggml_tensor dst_k = *dst;
        dst_k.ne[1] = nr;
        dst_k.nb[2] = dst_k.nb[1]*nr;
        dst_k.nb[3] = dst_k.nb[2];
        dst_k.data  = (char *) dst->data + r0*dst->nb[1];
        dst_k.src[1] = &src1_k;

        ggml_cuda_mul_mat(ctx, src0, &src1_k, &dst_k);
        CUDA_CHECK(cudaEventRecord(st.ready[k], ctx.stream()));
    }
    st.target    = dst;
    st.n_slabs   = n;
    st.slab_rows = rows;
    st.done      = true;
}
