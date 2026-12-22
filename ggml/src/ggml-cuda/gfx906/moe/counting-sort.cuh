// part of mmid.cu, included there

// Stable counting sort: the same mapping as mm_ids_helper, with work proportional to the number of assignments instead of n_experts*n_tokens.

#define MM_IDS_SCAN_BLOCK 256

// bucket of an expert id, -1 if the id is not counted. With bias the ids -1 take bucket 0 in front of the experts.
static __device__ __forceinline__ int mm_ids_bucket(const int e, const int n_buckets, const int bias) {
    if (e < 0) {
        return bias - 1;
    }
    return e + bias < n_buckets ? e + bias : -1;
}

// per-block histogram over experts, block w owns tokens [w*tpb, min((w+1)*tpb, n_tokens))
template <int n_expert_used_template>
static __global__ void mm_ids_hist(
        const int32_t * __restrict__ ids, int32_t * __restrict__ hist,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int si1,
        const int tpb, const int W, const int bias) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int n_expert_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;

    const int w   = blockIdx.x;
    const int it0 = w*tpb;
    const int it1 = min(it0 + tpb, n_tokens);

    extern __shared__ char data_mm_ids_helper[];
    int32_t * counts = (int32_t *) data_mm_ids_helper;

    for (int e = threadIdx.x; e < n_experts; e += warp_size) {
        counts[e] = 0;
    }
    mm_ids_warp_sync();

    const int npairs = (it1 - it0)*n_expert_used;
    for (int p = threadIdx.x; p < npairs; p += warp_size) {
        const int itl = p / n_expert_used;
        const int iex = p - itl*n_expert_used;
        const int bucket = mm_ids_bucket(ids[(size_t)(it0 + itl)*si1 + iex], n_experts, bias);
        // skip out of range ids: expert_bounds[n_experts] then comes out short, which mm_ids_expert_prefix checks
        if (bucket >= 0) {
            atomicAdd(&counts[bucket], 1);
        }
    }
    mm_ids_warp_sync();

    for (int e = threadIdx.x; e < n_experts; e += warp_size) {
        hist[(size_t) e*W + w] = counts[e];
    }
}

// Exclusive scan of each histogram row in place, plus the row total. One block per expert.
static __global__ void mm_ids_scan_rows(
        int32_t * __restrict__ hist, int32_t * __restrict__ row_total, const int W) {
    int32_t * row = hist + (size_t) blockIdx.x*W;

    __shared__ int32_t sdata[MM_IDS_SCAN_BLOCK];
    __shared__ int32_t carry;

    if (threadIdx.x == 0) {
        carry = 0;
    }
    __syncthreads();

    for (int base = 0; base < W; base += MM_IDS_SCAN_BLOCK) {
        const int     i = base + threadIdx.x;
        const int32_t v = i < W ? row[i] : 0;

        sdata[threadIdx.x] = v;
        __syncthreads();

        for (int offset = 1; offset < MM_IDS_SCAN_BLOCK; offset <<= 1) {
            const int32_t add = (int) threadIdx.x >= offset ? sdata[threadIdx.x - offset] : 0;
            __syncthreads();
            sdata[threadIdx.x] += add;
            __syncthreads();
        }

        const int32_t inclusive  = sdata[threadIdx.x];
        const int32_t base_carry = carry;
        __syncthreads();

        if (i < W) {
            row[i] = base_carry + inclusive - v;
        }
        if (threadIdx.x == MM_IDS_SCAN_BLOCK - 1) {
            carry = base_carry + inclusive;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        row_total[blockIdx.x] = carry;
    }
}

// Exclusive scan of the per-expert totals into expert_bounds. Single block.
static __global__ void mm_ids_expert_prefix(
        const int32_t * __restrict__ row_total, int32_t * __restrict__ expert_bounds, const int n_experts,
        const int64_t n_assignments) {
    GGML_UNUSED(n_assignments);
    __shared__ int32_t sdata[MM_IDS_SCAN_BLOCK];
    __shared__ int32_t carry;

    if (threadIdx.x == 0) {
        carry = 0;
    }
    __syncthreads();

    for (int base = 0; base < n_experts; base += MM_IDS_SCAN_BLOCK) {
        const int     i = base + threadIdx.x;
        const int32_t v = i < n_experts ? row_total[i] : 0;

        sdata[threadIdx.x] = v;
        __syncthreads();

        for (int offset = 1; offset < MM_IDS_SCAN_BLOCK; offset <<= 1) {
            const int32_t add = (int) threadIdx.x >= offset ? sdata[threadIdx.x - offset] : 0;
            __syncthreads();
            sdata[threadIdx.x] += add;
            __syncthreads();
        }

        const int32_t inclusive  = sdata[threadIdx.x];
        const int32_t base_carry = carry;
        __syncthreads();

        if (i < n_experts) {
            expert_bounds[i] = base_carry + inclusive - v;
        }
        if (threadIdx.x == MM_IDS_SCAN_BLOCK - 1) {
            carry = base_carry + inclusive;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        // out of range ids are skipped, as in mm_ids_helper: a meta backend device holds only a slice of the experts
        expert_bounds[n_experts] = carry;
    }
}

// Stable scatter: block w writes its first assignment to expert e at expert_bounds[e] + hist[e][w].
// With dst != nullptr the dst rows of the skipped slots (id -1) are zeroed here.
template <int n_expert_used_template, ggml_type type_dst>
static __global__ void mm_ids_scatter(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, const int32_t * __restrict__ hist,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int nchannels_y,
        const int si1, const int sis1, const bool write_inverse, const int tpb, const int W, const int bias,
        ggml_cuda_float_type_t<type_dst> * __restrict__ dst, const int nrows,
        const int64_t stride_channel_dst, const int64_t stride_col_dst) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int n_expert_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;

    const int lane = threadIdx.x;
    const int w    = blockIdx.x;
    const int it0  = w*tpb;
    const int it1  = min(it0 + tpb, n_tokens);

    extern __shared__ char data_mm_ids_helper[];
    int32_t * cursor = (int32_t *) data_mm_ids_helper;

    for (int e = lane; e < n_experts; e += warp_size) {
        cursor[e] = expert_bounds[e] + hist[(size_t) e*W + w];
    }
    mm_ids_warp_sync();

    const int npairs = (it1 - it0)*n_expert_used;
    for (int p0 = 0; p0 < npairs; p0 += warp_size) {
        const int p = p0 + lane;

        int expert_used = -1;
        bool skipped = false;
        int it  = 0;
        int iex = 0;
        if (p < npairs) {
            const int itl = p / n_expert_used;
            iex = p - itl*n_expert_used;
            it  = it0 + itl;
            const int e = ids[(size_t) it*si1 + iex];
            expert_used = mm_ids_bucket(e, n_experts, bias);
            skipped = e < 0;
        }

        if (dst) {
            const ggml_cuda_thread_mask_t skip_mask = ggml_cuda_ballot(skipped);
            if (skip_mask) {
                for (int j = 0; j < warp_size; ++j) {
                    const int it_j  = ggml_cuda_shfl(it,  j, warp_size);
                    const int iex_j = ggml_cuda_shfl(iex, j, warp_size);
                    if ((skip_mask >> j) & 1) {
                        dst_t * dst_row = dst + it_j*stride_col_dst + iex_j*stride_channel_dst;
                        for (int i = lane; i < nrows; i += warp_size) {
                            dst_row[i] = ggml_cuda_cast<dst_t>(0.0f);
                        }
                    }
                }
            }
        }

        // rank by lane among lanes with the same expert: keeps the token-major, slot-minor order of mm_ids_helper
        int rank = 0;
        int cnt  = 0;
#pragma unroll
        for (int j = 0; j < warp_size; ++j) {
            const int ej = ggml_cuda_shfl(expert_used, j, warp_size);
            if (ej == expert_used) {
                cnt++;
                rank += j < lane;
            }
        }

        int pos = 0;
        if (expert_used >= 0) {
            pos = cursor[expert_used] + rank;
        }
        mm_ids_warp_sync(); // every lane has read its cursor before the leader advances it
        if (expert_used >= 0 && rank == 0) {
            cursor[expert_used] += cnt;
        }
        mm_ids_warp_sync();

        if (expert_used >= 0) {
            ids_dst[pos] = it*n_expert_used + iex;
            // ids_src1 holds the forward map, or the inverse map (token slot -> compact row) for quant dedup
            if (write_inverse) {
                ids_src1[it*n_expert_used + iex] = pos;
            } else {
                ids_src1[pos] = it*sis1 + iex % nchannels_y;
            }
        }
    }
}

template <int n_expert_used_template, ggml_type type_dst>
static void launch_mm_ids_counting_sort(
        ggml_cuda_pool & pool,
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts_real, const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1, const bool write_inverse, const int bias,
        ggml_cuda_float_type_t<type_dst> * dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst, cudaStream_t stream) {
    const int n_experts = n_experts_real + bias;
    const int id        = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    const int nsm       = ggml_cuda_info().devices[id].nsm;

    // one warp per block over a contiguous token range; cap the block count to keep the histogram small
    int tpb = 16;
    int W   = (n_tokens + tpb - 1) / tpb;
    const int max_W = 8*nsm;
    while (W > max_W) {
        tpb *= 2;
        W    = (n_tokens + tpb - 1) / tpb;
    }

    ggml_cuda_pool_alloc<int32_t> hist(pool, (size_t) n_experts*W);
    ggml_cuda_pool_alloc<int32_t> row_total(pool, n_experts);

    const size_t nbytes_shared = (size_t) n_experts*sizeof(int32_t);

    mm_ids_hist<n_expert_used_template><<<W, warp_size, nbytes_shared, stream>>>
        (ids, hist.ptr, n_experts, n_tokens, n_expert_used_var, si1, tpb, W, bias);
    CUDA_CHECK(cudaGetLastError());

    mm_ids_scan_rows<<<n_experts, MM_IDS_SCAN_BLOCK, 0, stream>>>(hist.ptr, row_total.ptr, W);
    CUDA_CHECK(cudaGetLastError());

    mm_ids_expert_prefix<<<1, MM_IDS_SCAN_BLOCK, 0, stream>>>(row_total.ptr, expert_bounds, n_experts, int64_t(n_tokens)*n_expert_used_var);
    CUDA_CHECK(cudaGetLastError());

    mm_ids_scatter<n_expert_used_template, type_dst><<<W, warp_size, nbytes_shared, stream>>>
        (ids, ids_src1, ids_dst, expert_bounds, hist.ptr, n_experts, n_tokens, n_expert_used_var,
         nchannels_y, si1, sis1, write_inverse, tpb, W, bias, dst, nrows, stride_channel_dst, stride_col_dst);
    CUDA_CHECK(cudaGetLastError());
}

static bool mm_ids_counting_sort_possible(const int n_experts) {
    const int id = ggml_cuda_get_device();
    return (size_t) (n_experts + 1)*sizeof(int32_t) <= ggml_cuda_info().devices[id].smpb;
}

static bool mm_ids_legacy_possible(const int n_tokens, const int n_expert_used) {
    const int id = ggml_cuda_get_device();
    return (size_t) n_tokens*sizeof(mm_ids_helper_store) <= ggml_cuda_info().devices[id].smpbo &&
        n_tokens < (1 << 22) && n_expert_used < (1 << 10);
}

// GGML_CUDA_MOE_COUNTING_SORT=0 restores the single-warp kernel and the host sort of the cuBLAS fallback
static bool mm_ids_counting_sort_enabled() {
    static const bool value = []() {
        const char * env = getenv("GGML_CUDA_MOE_COUNTING_SORT");
        return !env || atoi(env) != 0;
    }();
    return value;
}

// MMQ/MMF: one warp per expert scans all ids in the single-warp kernel, the counting sort costs 4 launches instead of 1.
// Both scale with n_expert_used the same way and the experts run in parallel, so the crossover is in n_tokens:
// measured at 256-512 tokens for 64-512 experts and 2-8 used on T4, L4 and RTX PRO 6000
static bool mm_ids_counting_sort_faster(const int n_tokens) {
    return n_tokens >= 512;
}

// cuBLAS fallback: the device counting sort against the host sort, which loops over all n_tokens*n_expert_used ids once per expert;
// the device sort was faster in every measured cell from n_experts*n_tokens*n_expert_used >= 16384 on, and up to 3% slower below
static bool mm_ids_device_sort_faster(const int n_experts, const int n_tokens, const int n_expert_used) {
    return (int64_t) n_experts*n_tokens*n_expert_used >= 16384;
}

static bool mm_ids_use_counting_sort(const int n_experts, const int n_tokens, const int n_expert_used) {
    // an empty batch would launch an empty grid, the single-warp kernel writes the zero bounds instead
    if (n_tokens == 0 || !mm_ids_counting_sort_possible(n_experts)) {
        return false;
    }
    if (!mm_ids_legacy_possible(n_tokens, n_expert_used)) {
        return true; // the single-warp kernel cannot run at all
    }
    return mm_ids_counting_sort_enabled() && mm_ids_counting_sort_faster(n_tokens);
}

static __global__ void mm_ids_invert(
        const int32_t * __restrict__ ids_dst, int32_t * __restrict__ ids_inverse, const int n) {
    const int ic = blockIdx.x*blockDim.x + threadIdx.x;

    if (ic >= n) {
        return;
    }

    // out of range ids leave unwritten rows in ids_dst: skip them, no OOB write
    const int32_t id = ids_dst[ic];
    if (id < 0 || id >= n) {
        return;
    }

    ids_inverse[id] = ic;
}

void ggml_cuda_launch_mm_ids_invert(
        const int32_t * ids_dst, int32_t * ids_inverse, const int n, cudaStream_t stream) {
    if (n <= 0) {
        return;
    }

    const int block_size = 256;
    const int num_blocks = (n + block_size - 1) / block_size;
    mm_ids_invert<<<num_blocks, block_size, 0, stream>>>(ids_dst, ids_inverse, n);
}

// the device sort of the cuBLAS fallback always uses the counting sort (complete = true), it is only picked where that is faster
bool ggml_cuda_mm_ids_device_sort_supported(const int n_experts, const int n_tokens, const int n_expert_used) {
    if (n_tokens == 0 || !mm_ids_counting_sort_possible(n_experts)) {
        return false;
    }
    return mm_ids_counting_sort_enabled() && mm_ids_device_sort_faster(n_experts, n_tokens, n_expert_used);
}

// tile_spec from the expert bounds of the counting sort: the same tiles and order as the tail of mm_ids_helper. One thread per expert.
static __global__ void mm_ids_tile_spec(
        const int32_t * __restrict__ expert_bounds, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_slots, const uint3 tile_width) {
    const int expert = blockIdx.x*blockDim.x + threadIdx.x;

    if (expert >= n_experts) {
        return;
    }

    const int nex_prev = expert_bounds[expert];
    const int n_match  = expert_bounds[expert + 1] - nex_prev;

    int col_low  = nex_prev;
    int col_high = nex_prev + min(int(tile_width.z), n_match);

    // The while loop covers all tiles at the seams containing the column with % tile_width == 0.
    while (col_high > fastdiv(col_low + tile_width.z - 1, tile_width) * tile_width.z) {
        tile_spec[fastdiv(col_low + tile_width.z - 1, tile_width) + expert]
            = {expert, col_low, col_high, /*padding =*/ 0};

        col_low  = col_high;
        col_high = min(col_high + int(tile_width.z), nex_prev + n_match);
    }

    // Finally, at most one extra tile_spec between the seams per expert.
    tile_spec[fastdiv(nex_prev + n_match + tile_width.z - 1, tile_width) + expert]
        = {expert, col_low, col_high, /*padding =*/ 0};

    // The columns of the skipped slots come first and have no tiles; zero the seam slots before expert 0.
    if (expert == 0) {
        for (int s = 0; s < int(fastdiv(nex_prev + tile_width.z - 1, tile_width)); ++s) {
            tile_spec[s] = {0, 0, 0, 0};
        }
    }

    // Out-of-slice expert IDs leave expert_bounds[n_experts] < n_slots; zero the unused slots at the end.
    if (expert == n_experts - 1) {
        const int n_seams    = fastdiv(n_slots + tile_width.z - 1, tile_width);
        const int used_seams = fastdiv(expert_bounds[n_experts] + tile_width.z - 1, tile_width);
        for (int s = used_seams; s < n_seams; ++s) {
            tile_spec[s + n_experts] = {0, 0, 0, 0};
        }
    }
}

#define MM_IDS_SWITCH(...)                      \
    switch (n_expert_used) {                    \
        case  1: { constexpr int neu =  1; __VA_ARGS__; } break; \
        case  2: { constexpr int neu =  2; __VA_ARGS__; } break; \
        case  4: { constexpr int neu =  4; __VA_ARGS__; } break; \
        case  6: { constexpr int neu =  6; __VA_ARGS__; } break; \
        case  8: { constexpr int neu =  8; __VA_ARGS__; } break; \
        case 10: { constexpr int neu = 10; __VA_ARGS__; } break; \
        case 16: { constexpr int neu = 16; __VA_ARGS__; } break; \
        case 32: { constexpr int neu = 32; __VA_ARGS__; } break; \
        default: { constexpr int neu =  0; __VA_ARGS__; } break; \
    }
