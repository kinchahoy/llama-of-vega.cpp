// part of top-k-mask.cu, included there

// Compact live cell indices directly into I32 [n_sel + 1] per row:
// dst_row[0..count-1] = live cells, dst_row[count..n_sel-1] = -1, dst_row[n_sel] = count.
static __global__ void top_k_indices_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, int32_t * dst,
        const int64_t n_kv, const int64_t n_sel, const int64_t ne1, const int64_t ne2,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    constexpr int BLOCK = 256;
    constexpr int WS    = ggml_cuda_get_physical_warp_size();
    constexpr int NW    = BLOCK / WS;

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1 * ne2);

    int32_t       * dst_row   = dst   + i1 * sd1 + i2 * sd2 + i3 * sd3;
    const int32_t * top_k_row = top_k + i1 * sk1 + i2 * sk2 + i3 * sk3;

    const int tid  = threadIdx.x;
    const int warp = tid / WS;
    const int lane = tid % WS;
    const ggml_cuda_thread_mask_t lane_mask = lane == 0 ? 0 : (((ggml_cuda_thread_mask_t) 1 << lane) - 1);

    __shared__ int warp_offsets[NW];
    __shared__ int row_count;
    __shared__ int chunk_count;
    __shared__ int32_t s_pools[512];

    const bool sort_pools = n_top <= 512;
    if (sort_pools) {
        // sort live pool ids ascending so flash_attn_tile gathers KV rows in HBM page order
        for (int i = tid; i < 512; i += BLOCK) {
            int32_t v = INT32_MAX;
            if (i < n_top) {
                const int32_t p = top_k_row[i * sk0];
                if (p >= 0 && p < n_pick &&
                        (!score || score[p * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3] > -INFINITY)) {
                    v = p;
                }
            }
            s_pools[i] = v;
        }
        __syncthreads();

        for (int k = 2; k <= 512; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                // map 256 threads to the 256 disjoint compare-exchange pairs
                const int lo = (tid & ~(j - 1)) * 2 + (tid & (j - 1));
                const int hi = lo + j;
                const int32_t a = s_pools[lo];
                const int32_t b = s_pools[hi];
                const bool asc = (lo & k) == 0;
                if ((asc && a > b) || (!asc && a < b)) {
                    s_pools[lo] = b;
                    s_pools[hi] = a;
                }
                __syncthreads();
            }
        }
    }

    if (tid == 0) {
        row_count = 0;
    }
    __syncthreads();

    const int64_t n_pool_cells = n_top * n_blk;
    const int64_t n_cand       = n_pool_cells + n_extra;

    for (int64_t base = 0; base < n_cand; base += BLOCK) {
        const int64_t idx = base + tid;
        int32_t cell = -1;
        bool live = false;

        if (idx < n_pool_cells) {
            const int64_t j = idx / n_blk;
            const int64_t k = idx % n_blk;
            if (sort_pools) {
                const int32_t p = s_pools[j];
                if (p != INT32_MAX) {
                    cell = blocks ? blocks[k * sb0 + p * sb1] : p;
                    live = (cell >= 0 && cell < n_kv);
                }
            } else {
                const int32_t p = top_k_row[j * sk0];
                if (p >= 0 && p < n_pick &&
                        (!score || score[p * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3] > -INFINITY)) {
                    cell = blocks ? blocks[k * sb0 + p * sb1] : p;
                    live = (cell >= 0 && cell < n_kv);
                }
            }
        } else if (idx < n_cand) {
            cell = extra[(idx - n_pool_cells) * se0 + i1 * se1 + i2 * se2 + i3 * se3];
            live = (cell >= 0 && cell < n_kv);
        }

        const ggml_cuda_thread_mask_t mask = ggml_cuda_ballot((int) live);
        if (lane == 0) {
            warp_offsets[warp] = ggml_cuda_popc(mask);
        }
        __syncthreads();

        if (tid == 0) {
            int offset = 0;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                const int c = warp_offsets[w];
                warp_offsets[w] = offset;
                offset += c;
            }
            chunk_count = offset;
        }
        __syncthreads();

        if (live) {
            const int pos = row_count + warp_offsets[warp] + ggml_cuda_popc(mask & lane_mask);
            if (pos < n_sel) {
                dst_row[pos] = cell;
            }
        }
        __syncthreads();

        if (tid == 0) {
            row_count += chunk_count;
        }
        __syncthreads();
    }

    const int count = row_count < (int) n_sel ? row_count : (int) n_sel;
    for (int64_t i = count + tid; i < n_sel; i += BLOCK) {
        dst_row[i] = -1;
    }
    if (tid == 0) {
        dst_row[n_sel] = count;
    }
}

static void top_k_indices_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    const int64_t n_rows = ggml_nrows(dst);
    if (n_rows == 0) {
        return;
    }

    const int64_t n_kv   = ggml_get_op_params_i32(dst, 0);
    const int64_t n_sel  = dst->ne[0] - 1;
    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    top_k_indices_kernel<<<(unsigned) n_rows, 256, 0, ctx.stream()>>>(
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (int32_t *) dst->data,
            n_kv, n_sel, dst->ne[1], dst->ne[2],
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            dst->nb[1]/si, dst->nb[2]/si, dst->nb[3]/si,
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
    CUDA_CHECK(cudaGetLastError());
}
