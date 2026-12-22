// part of ggml-cuda.cu, included there

// One entry would do. Measured on Qwen3.6-35B-A3B and Qwen3-14B, the hit count is
// identical at a bound of 1, 2, 4, 8, 16 and 32: an activation is consumed by the
// matmuls immediately following it - q/k/v read one attn_norm back to back - so the
// reuse distance is one and further slots never serve a request. Decode throughput is
// flat across those bounds too, checked in both ascending and descending order because
// a single-direction sweep showed an ordering that turned out to be position in the run
// rather than the bound.
//
// So the bound is chosen on memory, the only thing that varies with it. It caps the
// entry COUNT while entry size scales with ubatch: eight entries reach 153 MiB per
// device at -ub 8192 against 9.7 MiB at -ub 512. Two keeps that at about 39 MiB while
// leaving a spare slot for a graph that interleaves two activations.
#define GGML_CUDA_Q8_1_CACHE_MAX_ENTRIES 4

// Hand back the quantized copy of src1 made earlier in this graph evaluation, or
// allocate a fresh buffer and report a miss so the caller quantizes into it. The
// variant separates layouts that are not interchangeable (mmvq row-wise vs each
// mmq ds layout), since only identical layouts may be shared.
//
// Reuse is sound because ggml-alloc keeps a tensor's buffer live until its last
// consumer has run, so while a pending matmul still names src1 nothing else can
// have written over it. Evicted buffers are likewise safe: the kernel consuming
// one is enqueued before the buffer returns to the pool, and the pool hands it
// out again only on the same stream, so any reuse is sequenced after that read.
char * ggml_cuda_q8_1_cache_acquire(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const int variant,
        const int64_t ne_padded, const int64_t s11, const int64_t s12, const int64_t s13,
        const size_t nbytes, bool & hit, bool * pressure) {
    hit = false;
    if (pressure) {
        *pressure = false;
    }

    if (!src1) {
        return nullptr;
    }

    static const bool q8_cache_view = []() {
        const char * env = getenv("GGML_CUDA_Q8_CACHE_VIEW");
        return env == nullptr || atoi(env) != 0;
    }();
    const ggml_tensor * cache_key = src1;
    if (q8_cache_view) {
        // Walk pure metadata views/reshapes so reshaped consumers share the cached quantization.
        while (cache_key->view_src != nullptr &&
                (cache_key->op == GGML_OP_VIEW || cache_key->op == GGML_OP_RESHAPE)) {
            cache_key = cache_key->view_src;
        }
    }

    for (const ggml_backend_cuda_context::q8_1_cache_entry & e : ctx.q8_1_cache) {
        if (e.src1 == cache_key && e.data == src1->data && e.variant == variant &&
            e.ne_padded == ne_padded && e.nbytes == nbytes &&
            e.stride[0] == s11 && e.stride[1] == s12 && e.stride[2] == s13 &&
            e.ne[0] == src1->ne[0] && e.ne[1] == src1->ne[1] &&
            e.ne[2] == src1->ne[2] && e.ne[3] == src1->ne[3]) {
            hit = true;
            ctx.q8_1_cache_hits++;
            return e.buf;
        }
    }

    ctx.q8_1_cache_misses++;

    // Drop the oldest entries first, which are the ones furthest from any node
    // still to be executed and so the least likely to be asked for again.
    while (ctx.q8_1_cache.size() >= GGML_CUDA_Q8_1_CACHE_MAX_ENTRIES) {
        ctx.q8_1_cache.erase(ctx.q8_1_cache.begin());
    }

    ggml_backend_cuda_context::q8_1_cache_entry e;
    e.alloc = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool());
    e.buf   = e.alloc->try_alloc(nbytes);

    // A second cached activation is optional. Under memory pressure, release the
    // least-recent entry and retry instead of turning this optimization into a
    // fail-fast allocation. Reusing the released pool buffer remains ordered on
    // the same stream, as described above.
    while (!e.buf && !ctx.q8_1_cache.empty()) {
        ctx.q8_1_cache.erase(ctx.q8_1_cache.begin());
        if (!ctx.q8_1_cache_pressure_logged) {
            GGML_LOG_WARN(GGML_CUDA_NAME " q8_1 cache[%d]: allocation did not fit; "
                    "evicting a cached activation and retrying\n", ctx.device);
            ctx.q8_1_cache_pressure_logged = true;
        }
        e.buf = e.alloc->try_alloc(nbytes);
    }

    if (!e.buf) {
        if (pressure) {
            *pressure = true;
        }
        return nullptr;
    }
    e.src1      = cache_key;
    e.data      = src1->data;
    e.ne[0]     = src1->ne[0];
    e.ne[1]     = src1->ne[1];
    e.ne[2]     = src1->ne[2];
    e.ne[3]     = src1->ne[3];
    e.stride[0] = s11;
    e.stride[1] = s12;
    e.stride[2] = s13;
    e.ne_padded = ne_padded;
    e.nbytes    = nbytes;
    e.variant   = variant;

    char * buf = e.buf;
    ctx.q8_1_cache.push_back(std::move(e));
    ctx.q8_1_cache_peak = std::max(ctx.q8_1_cache_peak, ctx.q8_1_cache.size());

    return buf;
}
