// part of argsort.cu, included there

// Generalized bitonic argsort for ncols_pad > max block size: each of the 1024
// threads owns ncols_pad/1024 elements. Same compare-swap and padding rules as
// the one-element kernel above. Without this, the non-CUB (HIP) build launched
// a single block with ncols_pad threads, which is an illegal launch above 1024
// columns - hit by the DSV4 indexer top_k once a sequence passes position
// ratio*1024 (measured as an illegal memory access in the DSpark draft at
// prompt+block >= 4096).
template<ggml_sort_order order>
static __global__ void k_argsort_f32_i32_large(const float * x, int * dst, const int ncols, int ncols_pad) {
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    const int row = blockIdx.x;

    const float * x_row = x + (int64_t) row * ncols;
    extern __shared__ int dst_row[];

    for (int col = tid; col < ncols_pad; col += nth) {
        dst_row[col] = col;
    }
    __syncthreads();

    for (int k = 2; k <= ncols_pad; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            for (int col = tid; col < ncols_pad; col += nth) {
                const int ixj = col ^ j;
                if (ixj <= col) {
                    continue;
                }
                if ((col & k) == 0) {
                    if (dst_row[col] >= ncols ||
                        (dst_row[ixj] < ncols && (order == GGML_SORT_ORDER_ASC ?
                            x_row[dst_row[col]] > x_row[dst_row[ixj]] :
                            x_row[dst_row[col]] < x_row[dst_row[ixj]]))
                    ) {
                        ggml_cuda_swap(dst_row[col], dst_row[ixj]);
                    }
                } else {
                    if (dst_row[ixj] >= ncols ||
                        (dst_row[col] < ncols && (order == GGML_SORT_ORDER_ASC ?
                            x_row[dst_row[col]] < x_row[dst_row[ixj]] :
                            x_row[dst_row[col]] > x_row[dst_row[ixj]]))
                    ) {
                        ggml_cuda_swap(dst_row[col], dst_row[ixj]);
                    }
                }
            }
            __syncthreads();
        }
    }

    for (int col = tid; col < ncols; col += nth) {
        dst[(int64_t) row * ncols + col] = dst_row[col];
    }
}
