// part of getrows.cu, included there

// get_rows for rows that are a whole number of native 32-value blocks but not a whole
// number of QK_K super-blocks. The last super-block of each row is partial and the
// dequantizer is told how many sub-blocks of it are real.
template<typename dst_t, dequantize_kq_n_t<dst_t> dequantize_kq_n, int sub_per_sb>
static __global__ void k_get_rows_kq_n(
        const void * __restrict__ src0, const int32_t * __restrict__ src1, dst_t * __restrict__ dst,
        const int64_t ne00, /*const int64_t ne01, const int64_t ne02, const int64_t ne03,*/
        /*const int64_t ne10,*/ const int64_t ne11, const uint3 ne12_fdv, /*const int64_t ne13,*/
        /*const size_t s0,*/ const size_t s1, const size_t s2, const size_t s3,
        /*const size_t nb00,*/ const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t s10, const size_t s11, const size_t s12,/*const size_t s13,*/
        const int64_t row_lo, const int64_t n_rows) {

    ggml_cuda_pdl_sync();

    const int64_t n_sub_row = ne00/(QK_K/sub_per_sb);      // native blocks in a row
    const int64_t nsb       = (n_sub_row + sub_per_sb - 1)/sub_per_sb; // super-blocks, last may be partial

    for (int64_t z = blockIdx.z; z < ne11*(int64_t)ne12_fdv.z; z += gridDim.z) {
        const int i10 = blockIdx.x;
        const uint2 dm  = fast_div_modulo((uint32_t)z, ne12_fdv);
        const int i11 = dm.x;
        const int i12 = dm.y;

        const int i01g = src1[i10*s10 + i11*s11 + i12*s12];

        dst_t * dst_row = dst + i10*s1 + i11*s2 + i12*s3;

        // Sharded table: indices stay global while this device holds only
        // [row_lo, row_lo+n_rows). Rows owned by another device contribute zero, so
        // the per-device results sum to the whole gather under the reduce.
        const int i01 = i01g - row_lo;
        if (n_rows > 0 && (i01 < 0 || i01 >= n_rows)) {
            for (int64_t i = threadIdx.x; i < ne00; i += blockDim.x) {
                dst_row[i] = ggml_cuda_cast<dst_t, float>(0.0f);
            }
            continue;
        }

        const void * src0_row = (const char *) src0 + i01*nb01 + i11*nb02 + i12*nb03;

        for (int64_t ib = blockIdx.y; ib < nsb; ib += gridDim.y) {
            const int n_sub = (int) MIN((int64_t) sub_per_sb, n_sub_row - ib*sub_per_sb);
            dequantize_kq_n(src0_row, ib, dst_row + ib*QK_K, threadIdx.x, n_sub);
        }
    }
}

template<int block_dim, typename dst_t, dequantize_kq_n_t<dst_t> dequantize_kq_n, int sub_per_sb>
static void get_rows_cuda_kq_n(
        const void * src0_d, const int32_t * src1_d, dst_t * dst_d,
        const int64_t ne00, const size_t nb01, const size_t nb02, const size_t nb03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream, const int64_t row_lo = 0, const int64_t n_rows = 0) {
    const int64_t blk = QK_K/sub_per_sb;              // native block size, 32
    GGML_ASSERT(ne00 % blk == 0);
    const int64_t n_sub_row = ne00/blk;
    const int64_t nsb       = (n_sub_row + sub_per_sb - 1)/sub_per_sb;

    const dim3 block_dims(block_dim, 1, 1);
    const dim3 block_nums(ne10, MIN(nsb, UINT16_MAX), MIN(ne11*ne12, UINT16_MAX));

    const size_t s1 = nb1 / sizeof(dst_t);
    const size_t s2 = nb2 / sizeof(dst_t);
    const size_t s3 = nb3 / sizeof(dst_t);
    const size_t s10 = nb10 / sizeof(int32_t);
    const size_t s11 = nb11 / sizeof(int32_t);
    const size_t s12 = nb12 / sizeof(int32_t);

    const uint3 ne12_fdv = init_fastdiv_values(ne12);

    k_get_rows_kq_n<dst_t, dequantize_kq_n, sub_per_sb><<<block_nums, block_dims, 0, stream>>>(
        src0_d, src1_d, dst_d, ne00, ne11, ne12_fdv, s1, s2, s3, nb01, nb02, nb03, s10, s11, s12,
        row_lo, n_rows);
}
