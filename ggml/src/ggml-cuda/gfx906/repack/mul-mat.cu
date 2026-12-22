// Dense (non-MoE) entry point for repacked Q8_0 weights: quantize src1, then dispatch
// the mat-vec (single token) or tiled GEMM (multi-token) path per 2D slice.
#include "repack.cuh"
#include "repack-common.cuh"
#include "repack-kernels.cuh"
#include "../../quantize.cuh"
#include "../../mmq.cuh"

static void ggml_cuda_mul_mat_repacked_slice(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const uint8_t * w, const block_q8_1 * xq,
        float * dst_d, int64_t ne00, int64_t ne01, int64_t ne11,
        cudaStream_t stream);

template <bool HAS_FUSION>
static void rp_q8_0_mmv_launch(const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        const int64_t ne00, const int64_t ne01, const uint8_t * w_gate, const float * x_bias,
        const float * gate_bias, const ggml_glu_op glu_op, cudaStream_t stream) {
#define RP_Q8_0_MMV(ROWS) \
    mul_mat_vec_q8_0_repacked<ROWS, ROWS, false, 64, HAS_FUSION><<<dim3((ne01 + ROWS - 1) / ROWS, 1, 1), ROWS * 64, 0, stream>>>( \
        w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, \
        nullptr, nullptr, nullptr, 0, 1, 0, 0, 0, \
        w_gate, x_bias, gate_bias, glu_op)
    // 8 rows per workgroup: only one 16-wave group fits a CU, so smaller groups shorten the partly empty last dispatch round.
    RP_Q8_0_MMV(8);
#undef RP_Q8_0_MMV
}
template <ggml_type WT, bool XPLANAR = false>
static void ggml_cuda_mul_mat_repacked_nc_t(
        const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne11,
        const uint32_t xs, const uint32_t ys, cudaStream_t stream);

#define RP_NC_PLANAR_VARIANT 100

void ggml_cuda_mul_mat_repacked(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const ggml_type wtype = ggml_cuda_repack_store_type(src0->type);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(dst->nb[1]  == (size_t) dst->ne[0] * sizeof(float));

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    GGML_ASSERT(ne10 == ne00);

    cudaStream_t stream = ctx.stream();

    // Views are re-packed into a persistent cache buffer (pool allocs are invalid
    // inside CUDA graph capture).
    const uint8_t * w;
    if (src0->view_src != nullptr && ggml_cuda_repack_tensor_supported(src0->view_src)) {
        w = repack_view_get_cached(src0, src0->view_src, stream);
    } else {
        w = (const uint8_t *) src0->data;
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const int64_t x_stride    = ne10_padded / QK8_1;

    // 9..16 tokens (multi-slot verify) run the narrow mat-vec twice instead of a mostly idle 32-wide tile
    static const int64_t nc_max_tokens = []() {
        const char * e = getenv("GGML_CUDA_RP_NC_SPLIT");
        return (int64_t) (!e || atoi(e) != 0 ? 2 * MMQ_RP_Q8_MMV_MAX_TOKENS : MMQ_RP_Q8_MMV_MAX_TOKENS);
    }();
    if (ne11 >= 1 && ne11 <= nc_max_tokens) {
        // One token, or a narrow batch: plain Q8_1 rows, one weight pass. The
        // tiled path below computes a full 32-wide tile whatever the batch is.
        ggml_cuda_pool_alloc<block_q8_1> src1_q8_1_own;
        ggml_cuda_pool_alloc<char> src1_planar_own;
        block_q8_1 * src1_q8_1_d;
        const bool planar = ne11 > 1 && wtype == GGML_TYPE_Q8_0;
        {
            const int64_t s11 = src1->nb[1] / sizeof(float);
            const int64_t s12 = src1->nb[2] / sizeof(float);
            const int64_t s13 = src1->nb[3] / sizeof(float);
            const size_t nblk = (size_t) (ne13 * ne12 * ne11 * x_stride);
            if (planar) {
                bool hit = false;
                char * buf = ggml_cuda_q8_1_cache_acquire(ctx, src1, RP_NC_PLANAR_VARIANT, ne10_padded,
                    s11, s12, s13, nblk * sizeof(block_q8_1), hit);
                if (buf == nullptr) {
                    buf = src1_planar_own.alloc(ctx.pool(), nblk * sizeof(block_q8_1));
                }
                if (!hit) {
                    if (ne12 == 1 && ne13 == 1) {
                        rp_quantize_q8_1_planar<<<dim3((ne10_padded + 255) / 256, ne11, 1), 256, 0, stream>>>(
                            (const float *) src1->data, buf, ne10, s11, x_stride);
                    } else {
                        ggml_cuda_pool_alloc<block_q8_1> tmp(ctx.pool(), nblk);
                        quantize_row_q8_1_cuda((const float *) src1->data, GGML_TYPE_F32, tmp.get(),
                            ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
                        rp_q8_1_to_planar<<<(nblk + 255) / 256, 256, 0, stream>>>(tmp.get(), buf, x_stride, (int64_t) nblk);
                    }
                }
                src1_q8_1_d = (block_q8_1 *) buf;
            } else {
                src1_q8_1_d = repack_quantize_src1_q8_1(ctx, src0, src1, ne10, ne10_padded,
                    s11, s12, s13, ne11, ne12, ne13, nblk, src1_q8_1_own, stream);
            }
        }
        const uint32_t dst_s1 = dst->nb[1] / sizeof(float);
        const int64_t  r2     = ne12 / src0->ne[2];
        const size_t   w_s2   = src0->ne[2] > 1 ? repack_gcn_nbytes(wtype, ne00, ne01) : 0;
        for (int64_t i3 = 0; i3 < ne13; i3++) {
        for (int64_t i2 = 0; i2 < ne12; i2++) {
            const uint8_t * w_i2 = w + (size_t) (i2 / r2) * w_s2;
            const block_q8_1 * xq = src1_q8_1_d
                              + (i3 * ne12 + i2) * ne11 * x_stride;
            float * dst_d = (float *)((char *) dst->data + i3 * dst->nb[3] + i2 * dst->nb[2]);
            if (ne11 == 1) {
                ggml_cuda_mul_mat_repacked_slice(ctx, src0, w_i2, xq, dst_d,
                    ne00, ne01, ne11, stream);
            } else {
                const int64_t n_chunks = (ne11 + MMQ_RP_Q8_MMV_MAX_TOKENS - 1) / MMQ_RP_Q8_MMV_MAX_TOKENS;
                for (int64_t c = 0; c < n_chunks; c++) {
                const int64_t c0 = ne11 * c / n_chunks;
                const int64_t nc = ne11 * (c + 1) / n_chunks - c0;
                const block_q8_1 * xq_c  = xq + c0 * x_stride;
                float *            dst_c = dst_d + c0 * dst_s1;
                switch (wtype) {
                    case GGML_TYPE_Q8_0:
                        if (planar) {
                            ggml_cuda_mul_mat_repacked_nc_t<GGML_TYPE_Q8_0, true>(w_i2, xq_c, dst_c,
                                ne00, ne01, nc, (uint32_t) x_stride, dst_s1, stream);
                        } else {
                            ggml_cuda_mul_mat_repacked_nc_t<GGML_TYPE_Q8_0>(w_i2, xq_c, dst_c,
                                ne00, ne01, nc, (uint32_t) x_stride, dst_s1, stream);
                        }
                        break;
                    case GGML_TYPE_MXFP4:
                        ggml_cuda_mul_mat_repacked_nc_t<GGML_TYPE_MXFP4>(w_i2, xq_c, dst_c,
                            ne00, ne01, nc, (uint32_t) x_stride, dst_s1, stream);
                        break;
                    case GGML_TYPE_IQ4_NL:
                        ggml_cuda_mul_mat_repacked_nc_t<GGML_TYPE_IQ4_NL>(w_i2, xq_c, dst_c,
                            ne00, ne01, nc, (uint32_t) x_stride, dst_s1, stream);
                        break;
                    case GGML_TYPE_Q5_1:
                        ggml_cuda_mul_mat_repacked_nc_t<GGML_TYPE_Q5_1>(w_i2, xq_c, dst_c,
                            ne00, ne01, nc, (uint32_t) x_stride, dst_s1, stream);
                        break;
                    case GGML_TYPE_Q5_0:
                        ggml_cuda_mul_mat_repacked_nc_t<GGML_TYPE_Q5_0>(w_i2, xq_c, dst_c,
                            ne00, ne01, nc, (uint32_t) x_stride, dst_s1, stream);
                        break;
                    case GGML_TYPE_Q5_K:
                        ggml_cuda_mul_mat_repacked_nc_t<GGML_TYPE_Q5_K>(w_i2, xq_c, dst_c,
                            ne00, ne01, nc, (uint32_t) x_stride, dst_s1, stream);
                        break;
                    case GGML_TYPE_Q4_K:
                        ggml_cuda_mul_mat_repacked_nc_t<GGML_TYPE_Q4_K>(w_i2, xq_c, dst_c,
                            ne00, ne01, nc, (uint32_t) x_stride, dst_s1, stream);
                        break;
                    case GGML_TYPE_Q6_K:
                        ggml_cuda_mul_mat_repacked_nc_t<GGML_TYPE_Q6_K>(w_i2, xq_c, dst_c,
                            ne00, ne01, nc, (uint32_t) x_stride, dst_s1, stream);
                        break;
                    default: GGML_ABORT("unsupported repack type");
                }
                }
            }
        }
        }
        return;
    }

    // Multi-token: grouped MMQ Q8_1 layout for the tiled GEMM.
    const uint64_t n_groups   = (uint64_t) ne10_padded / (4 * QK8_1);

    int64_t chunk_ne11 = ctx.repack_workspace_cols_cap > 0 ?
        std::min(ne11, ctx.repack_workspace_cols_cap) : ne11;
    ggml_cuda_pool_alloc<block_q8_1_mmq_h> src1_q8_1(ctx.pool());
    auto try_workspace = [&]() {
        return src1_q8_1.try_alloc(ne13 * ne12 * chunk_ne11 * n_groups) != nullptr;
    };

    if (!try_workspace()) {
        // Cached activation conversions are optional. Their consumers precede
        // this operation on the same stream, so they can be released before a
        // required repack conversion is split.
        if (!ctx.q8_1_cache.empty()) {
            ctx.q8_1_cache.clear();
            if (!ctx.q8_1_cache_pressure_logged) {
                GGML_LOG_WARN("CUDA q8_1 cache[%d]: repack workspace did not fit; releasing cached activations\n",
                              ctx.device);
                ctx.q8_1_cache_pressure_logged = true;
            }
        }

        while (!try_workspace()) {
            if (chunk_ne11 == 1) {
                GGML_ABORT("CUDA repack: failed to allocate the minimum quantization workspace");
            }
            chunk_ne11 = (chunk_ne11 + 1) / 2;
        }
    }

    if (chunk_ne11 != ne11) {
        if (ctx.repack_workspace_cols_cap == 0 || chunk_ne11 < ctx.repack_workspace_cols_cap) {
            ctx.repack_workspace_cols_cap = chunk_ne11;
        }
        if (!ctx.repack_workspace_cols_cap_logged) {
            GGML_LOG_WARN("CUDA repack: device %d workspace pressure, splitting %lld columns into chunks of %lld\n",
                          ctx.device, (long long) ne11, (long long) chunk_ne11);
            ctx.repack_workspace_cols_cap_logged = true;
        }
    }

    const int64_t s11 = src1->nb[1] / sizeof(float);
    const int64_t s12 = src1->nb[2] / sizeof(float);
    const int64_t s13 = src1->nb[3] / sizeof(float);
    const uint32_t dst_s1 = dst->nb[1] / sizeof(float);
    const int64_t  r2     = ne12 / src0->ne[2];
    const size_t   w_s2   = src0->ne[2] > 1 ? repack_gcn_nbytes(wtype, ne00, ne01) : 0;
    for (int64_t col = 0; col < ne11; col += chunk_ne11) {
        const int64_t iter_ne11 = std::min(chunk_ne11, ne11 - col);
        quantize_mmq_q8_1_cuda((const float *) src1->data + col*s11, GGML_TYPE_F32, nullptr, src1_q8_1.get(),
            wtype, ne10, s11, s12, s13, ne10_padded, iter_ne11, ne12, ne13, stream);

        for (int64_t i3 = 0; i3 < ne13; i3++) {
        for (int64_t i2 = 0; i2 < ne12; i2++) {
            const uint8_t * w_i2 = w + (size_t) (i2 / r2) * w_s2;
            const block_q8_1_mmq_h * slice_base = src1_q8_1.get()
                                  + (i3 * ne12 + i2) * iter_ne11 * n_groups;
            const block_q8_1 * xq = reinterpret_cast<const block_q8_1 *>(slice_base);
            float * dst_d = (float *)((char *) dst->data + i3 * dst->nb[3] + i2 * dst->nb[2])
                           + col*dst_s1;
            ggml_cuda_mul_mat_repacked_slice(ctx, src0, w_i2, xq, dst_d,
                ne00, ne01, iter_ne11, stream);
        }
        }
    }
}

// Narrow batch (2..8 tokens): one multi-column mat-vec pass per slice (the caller splits 9..16).
template <ggml_type WT, bool XPLANAR>
static void ggml_cuda_mul_mat_repacked_nc_t(
        const uint8_t * w, const block_q8_1 * xq, float * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne11,
        const uint32_t xs, const uint32_t ys, cudaStream_t stream) {
    // Geometry per width, measured on Qwen3.8-27B (pp512 at that ubatch, 4x
    // MI50 -sm tensor). The row count per lane is small once the tensor is
    // split, so scheduling granularity beats per-group reuse and 64-thread
    // workgroups spread over the CUs win. Two rows per lane reuse the
    // activation block across rows and pay from 3 tokens up; at 2 there is
    // too little to amortize, and 4 rows spills.
    // Lane width per row, chosen from the ROW LENGTH and the batch width.
    //
    // LANES is the number of lanes cooperating on one row. The strided loop
    // runs ne0/32/LANES iterations and is followed by a log2(LANES)-step DPP
    // reduction, so the useful knob is how much work a lane gets before it has
    // to reduce. Narrowing the lane group raises that, and raises occupancy,
    // but it also cuts the block count that hides memory latency.
    //
    // Which effect wins is decided by the row length, and two models disagree
    // about the batch width alone, so that is the wrong axis. Measured pp512
    // at the ubatch, 2x MI50 -sm layer, narrow-lane against the 64-lane shape:
    //
    //                       ne0    K-blocks   width 2   width 3
    //   Qwen3.6-27B        5120       160      +13.8%    +2.1%
    //   Qwen3.6-35B-A3B    2048        64       -9.5%    -0.7%
    //
    // A 2048-wide row is 64 K-blocks, so splitting it over 16 lanes leaves 4
    // iterations against a 4-step reduction while cutting the grid by 16x -
    // the row is simply too short to pay for the lost parallelism. Gate on the
    // block count so the choice follows the shape and not the model.
    // Narrowing the lane group raises the work a lane does before it reduces,
    // and multiplies the rows a block covers, which shrinks the grid. Both
    // have a floor and BOTH must hold.
    //
    // A lane accumulates n_blocks/LANES times, then pays a log2(LANES)-step
    // reduction, so require at least four accumulations at the widest group we
    // would narrow to. Measured on two models: 160 and 128 blocks win, 64
    // loses at every lane width, so the break is between them.
    //
    // The grid condition is what the row length alone cannot see - a 48-row
    // tensor is a 2-block grid however long its rows are.
    constexpr int RP_NC_MIN_ACCUM   = 4;
    constexpr int RP_NC_LANES_WIDE  = 32;   // widest group we ever narrow to
    const int     nsm       = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int64_t n_blocks  = ne00 / 32;
    const int64_t min_grid  = 2LL * nsm;
    const bool    work_ok   = n_blocks >= RP_NC_MIN_ACCUM * RP_NC_LANES_WIDE;
    const bool    lanes16_ok = work_ok && (ne01 + 31) / 32 >= min_grid;
    const bool    lanes32_ok = work_ok && (ne01 +  7) /  8 >= min_grid;
    switch (ne11) {
        case 2: {
            if (lanes16_ok) {
                // 16 lanes to a row, 32 rows per block, one row per lane.
                const dim3 grid((ne01 + 31) / 32, 1, 1);
                if (XPLANAR) {
                    mul_mat_vec_repacked_nc<32, 8, 2, 1, 16, WT, XPLANAR, XPLANAR><<<grid, 512, 0, stream>>>(
                        w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xs, ys);
                    break;
                }
                mul_mat_vec_repacked_nc<32, 8, 2, 1, 16, WT, XPLANAR><<<grid, 512, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xs, ys);
            } else {
                const dim3 grid((ne01 + 1) / 2, 1, 1);
                mul_mat_vec_repacked_nc<2, 2, 2, 1, 64, WT, XPLANAR><<<grid, 128, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xs, ys);
            }
        } break;
        case 3: {
            if (lanes32_ok) {
                // 32 lanes to a row, 8 rows per block, one row per lane.
                const dim3 grid((ne01 + 7) / 8, 1, 1);
                if (XPLANAR) {
                    mul_mat_vec_repacked_nc<8, 4, 3, 1, 32, WT, XPLANAR, XPLANAR><<<grid, 256, 0, stream>>>(
                        w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xs, ys);
                    break;
                }
                mul_mat_vec_repacked_nc<8, 4, 3, 1, 32, WT, XPLANAR><<<grid, 256, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xs, ys);
            } else {
                const dim3 grid((ne01 + 1) / 2, 1, 1);
                mul_mat_vec_repacked_nc<2, 1, 3, 2, 64, WT, XPLANAR><<<grid, 64, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xs, ys);
            }
        } break;
        // 4-8 columns are bound by the per-column activation reads, not the weights.
#define RP_NC_CASE_L(L, NC) \
        case L: { \
            if (lanes16_ok && XPLANAR) { \
                mul_mat_vec_repacked_nc<32, 4, NC, 2, 16, WT, XPLANAR, XPLANAR><<<dim3((ne01 + 31) / 32, 1, 1), 256, 0, stream>>>( \
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xs, ys); \
            } else if (lanes16_ok) { \
                mul_mat_vec_repacked_nc<32, 4, NC, 2, 16, WT, XPLANAR><<<dim3((ne01 + 31) / 32, 1, 1), 256, 0, stream>>>( \
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xs, ys); \
            } else if (lanes32_ok) { \
                mul_mat_vec_repacked_nc<8, 2, NC, 2, 32, WT, XPLANAR><<<dim3((ne01 + 7) / 8, 1, 1), 128, 0, stream>>>( \
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xs, ys); \
            } else { \
                mul_mat_vec_repacked_nc<2, 1, NC, 2, 64, WT, XPLANAR><<<dim3((ne01 + 1) / 2, 1, 1), 64, 0, stream>>>( \
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, xs, ys); \
            } \
        } break;
#define RP_NC_CASE(NC) RP_NC_CASE_L(NC, NC)
        RP_NC_CASE(4)
        RP_NC_CASE(5)
        RP_NC_CASE(6)
        RP_NC_CASE(7)
        RP_NC_CASE(8)
#undef RP_NC_CASE
#undef RP_NC_CASE_L
        default: GGML_ABORT("nc mat-vec: unsupported batch width");
    }
}

// Dispatch one 2D slice: mat-vec vs tiled GEMM.
static void ggml_cuda_mul_mat_repacked_slice(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const uint8_t * w, const block_q8_1 * xq,
        float * dst_d, const int64_t ne00, const int64_t ne01, const int64_t ne11,
        cudaStream_t stream) {
    const ggml_type wtype = ggml_cuda_repack_store_type(src0->type);
    if (ne11 == 1) {
        switch (wtype) {
            case GGML_TYPE_Q8_0: {
                rp_q8_0_mmv_launch<false>(w, xq, dst_d, ne00, ne01, nullptr, nullptr, nullptr, GGML_GLU_OP_REGLU, stream);
            } break;
            case GGML_TYPE_MXFP4: {
                const dim3 grid((ne01 + 7) / 8, 1, 1);
                mul_mat_vec_rp<GGML_TYPE_MXFP4, 8, 8, false><<<grid, 512, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    nullptr, 1, 0, 0, 0);
            } break;
            case GGML_TYPE_IQ4_NL: {
                const dim3 grid((ne01 + 7) / 8, 1, 1);
                mul_mat_vec_rp<GGML_TYPE_IQ4_NL, 8, 8, false><<<grid, 512, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    nullptr, 1, 0, 0, 0);
            } break;
            case GGML_TYPE_Q5_1: {
                const dim3 grid((ne01 + 7) / 8, 1, 1);
                mul_mat_vec_rp<GGML_TYPE_Q5_1, 8, 8, false><<<grid, 512, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    nullptr, 1, 0, 0, 0);
            } break;
            case GGML_TYPE_Q5_0: {
                const dim3 grid((ne01 + 7) / 8, 1, 1);
                mul_mat_vec_rp<GGML_TYPE_Q5_0, 8, 8, false><<<grid, 512, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    nullptr, 1, 0, 0, 0);
            } break;
            case GGML_TYPE_Q5_K: {
                const dim3 grid((ne01 + 7) / 8, 1, 1);
                mul_mat_vec_rp<GGML_TYPE_Q5_K, 8, 8, false><<<grid, 512, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    nullptr, 1, 0, 0, 0);
            } break;
            case GGML_TYPE_Q4_K: {
                const dim3 grid((ne01 + 7) / 8, 1, 1);
                mul_mat_vec_rp<GGML_TYPE_Q4_K, 8, 8, false><<<grid, 512, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    nullptr, 1, 0, 0, 0);
            } break;
            case GGML_TYPE_Q6_K: {
                const dim3 grid((ne01 + 7) / 8, 1, 1);
                mul_mat_vec_rp<GGML_TYPE_Q6_K, 8, 8, false><<<grid, 512, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    nullptr, 1, 0, 0, 0);
            } break;
            default: GGML_ABORT("unsupported repack type");
        }
        return;
    }

    // Multi-token: 64-wide GEMM only when the grid saturates CUs; skinny shapes use 32-wide for 4x blocks & 3 b/CU.
    const int nrl    = MMQ_RP_Q8_NROW_LANES;
    const int mmq_bm = MMQ_RP_Q8_BM;
    const int bn64   = 64 * MMQ_RP_Q8_TN;
    const int64_t g64 = ((ne01 + mmq_bm - 1) / mmq_bm) * ((ne11 + bn64 - 1) / bn64);
    const int nsm    = ggml_cuda_info().devices[ctx.device].nsm;
    if (ne11 >= 128 && g64 >= 2 * nsm) {
        const int bn = bn64;
        const dim3 grid((ne01 + mmq_bm - 1) / mmq_bm,
                        (ne11 + bn - 1) / bn, 1);
        switch (wtype) {
            case GGML_TYPE_Q8_0:
                mmq_gemm_repacked<false, MMQ_RP_Q8_TN, nrl, GGML_TYPE_Q8_0><<<grid, dim3(64, nrl), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_MXFP4:
                mmq_gemm_repacked<false, MMQ_RP_Q8_TN, nrl, GGML_TYPE_MXFP4><<<grid, dim3(64, nrl), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_IQ4_NL:
                mmq_gemm_repacked<false, MMQ_RP_Q8_TN, nrl, GGML_TYPE_IQ4_NL><<<grid, dim3(64, nrl), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q5_1:
                mmq_gemm_repacked<false, MMQ_RP_Q8_TN, nrl, GGML_TYPE_Q5_1><<<grid, dim3(64, nrl), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q5_0:
                mmq_gemm_repacked<false, MMQ_RP_Q8_TN, nrl, GGML_TYPE_Q5_0><<<grid, dim3(64, nrl), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q5_K:
                mmq_gemm_repacked<false, MMQ_RP_Q8_TN, nrl, GGML_TYPE_Q5_K><<<grid, dim3(64, nrl), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q4_K:
                mmq_gemm_repacked<false, MMQ_RP_Q8_TN, nrl, GGML_TYPE_Q4_K><<<grid, dim3(64, nrl), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q6_K:
                mmq_gemm_repacked<false, MMQ_RP_Q8_TN, nrl, GGML_TYPE_Q6_K><<<grid, dim3(64, nrl), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            default: GGML_ABORT("unsupported repack type");
        }
    } else {
        const int bn = 32;
        const dim3 grid((ne01 + mmq_bm - 1) / mmq_bm,
                        (ne11 + bn - 1) / bn, 1);
        switch (wtype) {
            case GGML_TYPE_Q8_0:
                mmq_gemm_repacked_w32<false, 1, nrl*2, GGML_TYPE_Q8_0><<<grid, dim3(32, nrl*2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_MXFP4:
                mmq_gemm_repacked_w32<false, 1, nrl*2, GGML_TYPE_MXFP4><<<grid, dim3(32, nrl*2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_IQ4_NL:
                mmq_gemm_repacked_w32<false, 1, nrl*2, GGML_TYPE_IQ4_NL><<<grid, dim3(32, nrl*2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q5_1:
                mmq_gemm_repacked_w32<false, 1, nrl*2, GGML_TYPE_Q5_1><<<grid, dim3(32, nrl*2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q5_0:
                mmq_gemm_repacked_w32<false, 1, nrl*2, GGML_TYPE_Q5_0><<<grid, dim3(32, nrl*2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q5_K:
                mmq_gemm_repacked_w32<false, 1, nrl*2, GGML_TYPE_Q5_K><<<grid, dim3(32, nrl*2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q4_K:
                mmq_gemm_repacked_w32<false, 1, nrl*2, GGML_TYPE_Q4_K><<<grid, dim3(32, nrl*2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            case GGML_TYPE_Q6_K:
                mmq_gemm_repacked_w32<false, 1, nrl*2, GGML_TYPE_Q6_K><<<grid, dim3(32, nrl*2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, (uint32_t) ne01);
                break;
            default: GGML_ABORT("unsupported repack type");
        }
    }
    GGML_UNUSED(ctx);
}

// Fused MMV entry for repacked weights (dense): single-token only, fuses the up and
// gate dot products (shared quantized input) plus optional biases and the GLU op.
// Dispatch: ggml_cuda_try_fuse `{op,op,GLU}` and `{op,ADD}` repack branches.
void ggml_cuda_mul_mat_vec_repacked_fused(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    const ggml_type wtype = ggml_cuda_repack_store_type(src0->type);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(dst->nb[1]  == (size_t) dst->ne[0] * sizeof(float));
    GGML_ASSERT(fusion != nullptr);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    GGML_ASSERT(ne10 == ne00);

    cudaStream_t stream = ctx.stream();

    const uint8_t * w;
    if (src0->view_src != nullptr && ggml_cuda_repack_tensor_supported(src0->view_src)) {
        w = repack_view_get_cached(src0, src0->view_src, stream);
    } else {
        w = (const uint8_t *) src0->data;
    }

    const uint8_t * w_gate = nullptr;
    if (fusion->gate != nullptr) {
        const ggml_tensor * gate = fusion->gate;
        if (gate->view_src != nullptr && ggml_cuda_repack_tensor_supported(gate->view_src)) {
            w_gate = repack_view_get_cached(gate, gate->view_src, stream);
        } else {
            w_gate = (const uint8_t *) gate->data;
        }
    }

    const float * x_bias     = fusion->x_bias     ? (const float *) fusion->x_bias->data     : nullptr;
    const float * gate_bias  = fusion->gate_bias  ? (const float *) fusion->gate_bias->data  : nullptr;
    const ggml_glu_op glu_op = fusion->glu_op;

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const int64_t x_stride    = ne10_padded / QK8_1;

    ggml_cuda_pool_alloc<block_q8_1> src1_q8_1_own;
    block_q8_1 * src1_q8_1_d;
    {
        const int64_t s11 = src1->nb[1] / sizeof(float);
        const int64_t s12 = src1->nb[2] / sizeof(float);
        const int64_t s13 = src1->nb[3] / sizeof(float);
        src1_q8_1_d = repack_quantize_src1_q8_1(ctx, src0, src1, ne10, ne10_padded,
            s11, s12, s13, 1, ne12, ne13,
            (size_t) (ne13 * ne12 * x_stride), src1_q8_1_own, stream);
    }
    const int64_t r2   = ne12 / src0->ne[2];
    const size_t  w_s2 = src0->ne[2] > 1 ? repack_gcn_nbytes(wtype, ne00, ne01) : 0;
    for (int64_t i3 = 0; i3 < ne13; i3++) {
    for (int64_t i2 = 0; i2 < ne12; i2++) {
        const uint8_t * w_i2      = w      + (size_t) (i2 / r2) * w_s2;
        const uint8_t * w_gate_i2 = w_gate ? w_gate + (size_t) (i2 / r2) * w_s2 : nullptr;
        const block_q8_1 * xq = src1_q8_1_d
                          + (i3 * ne12 + i2) * x_stride;
        float * dst_d = (float *)((char *) dst->data + i3 * dst->nb[3] + i2 * dst->nb[2]);
        // Bias is shaped like the single-token dst ([ne0, 1, ne2]): per-channel stride ne01.
        const float * x_bias_s    = x_bias    ? x_bias    + (i3 * ne12 + i2) * ne01 : nullptr;
        const float * gate_bias_s = gate_bias ? gate_bias + (i3 * ne12 + i2) * ne01 : nullptr;

        if (wtype == GGML_TYPE_MXFP4) {
            const dim3 grid((ne01 + 7) / 8, 1, 1);
            mul_mat_vec_rp<GGML_TYPE_MXFP4, 8, 8, false, 64, true><<<grid, 512, 0, stream>>>(
                w_i2, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                nullptr, 1, 0, 0, 0,
                w_gate_i2, x_bias_s, gate_bias_s, glu_op);
        } else {
            rp_q8_0_mmv_launch<true>(w_i2, xq, dst_d, ne00, ne01, w_gate_i2, x_bias_s, gate_bias_s, glu_op, stream);
        }
    }
    }
}
