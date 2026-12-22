// part of getrows.cu, included there

// vector width for the type-converting path: the wider of load and store is capped at 16 bytes
template<typename src0_t, typename dst_t>
struct get_rows_vec_width {
    static constexpr size_t elem_max = sizeof(src0_t) > sizeof(dst_t) ? sizeof(src0_t) : sizeof(dst_t);
    static constexpr int    value    = elem_max <= 16 ? int(16 / elem_max) : 1;
};

template<typename T, int N>
struct __align__(sizeof(T) * N) get_rows_vec_t {
    T v[N];
};

template<typename src0_t, typename dst_t, int VEC>
static __global__ void k_get_rows_float_convert_vec(
        const src0_t * src0_ptr, const int32_t * src1_ptr, dst_t * dst_ptr,
        const int64_t ne00v,
        const int64_t ne11, const uint3 ne12_fdv,
        const size_t s1, const size_t s2, const size_t s3,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t s10, const size_t s11, const size_t s12) {

    typedef get_rows_vec_t<src0_t, VEC> src_vec_t;
    typedef get_rows_vec_t<dst_t,  VEC> dst_vec_t;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    for (int64_t z = blockIdx.z; z < ne11*(int64_t)ne12_fdv.z; z += gridDim.z) {
        // The x and y dimensions of the grid are swapped because the maximum allowed grid size for x is higher.
        const int i10 = blockIdx.x;
        const uint2 dm = fast_div_modulo((uint32_t)z, ne12_fdv);
        const int i11 = dm.x;
        const int i12 = dm.y;

        const int i01 = src1_ptr[i10*s10 + i11*s11 + i12*s12];

        dst_vec_t       * GGML_CUDA_RESTRICT dst_row  = (dst_vec_t *)      (dst_ptr + i10*s1 + i11*s2 + i12*s3);
        const src_vec_t * GGML_CUDA_RESTRICT src0_row = (const src_vec_t *)((const char *) src0_ptr + i01*nb01 + i11*nb02 + i12*nb03);

        for (int64_t i = blockIdx.y*blockDim.x + threadIdx.x; i < ne00v; i += gridDim.y*blockDim.x) {
            const src_vec_t sv = src0_row[i];
            dst_vec_t dv;
#pragma unroll
            for (int j = 0; j < VEC; ++j) {
                dv.v[j] = ggml_cuda_cast<dst_t>(sv.v[j]);
            }
            dst_row[i] = dv;
        }
    }
}


// rows shorter than a block: one thread per element over all rows. T is the source type, or int4 for a vectorized copy
template<typename src0_t, typename dst_t>
static __global__ void k_get_rows_float_flat(
        const src0_t * src0_ptr, const int32_t * src1_ptr, dst_t * dst_ptr, const uint32_t n,
        const uint3 ne00_fdv, const uint3 ne10_fdv, const uint3 ne12_fdv,
        const size_t s1, const size_t s2, const size_t s3,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t s10, const size_t s11, const size_t s12) {

    ggml_cuda_pdl_lc();
    const int32_t * GGML_CUDA_RESTRICT src1 = src1_ptr;
    dst_t         * GGML_CUDA_RESTRICT dst  = dst_ptr;
    ggml_cuda_pdl_sync();
    for (uint32_t i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        const uint2 dm00 = fast_div_modulo(i,       ne00_fdv); // row, i00
        const uint2 dm10 = fast_div_modulo(dm00.x,  ne10_fdv); // z, i10
        const uint2 dm12 = fast_div_modulo(dm10.x,  ne12_fdv); // i11, i12
        const int64_t i00 = dm00.y;
        const int64_t i10 = dm10.y;
        const int64_t i11 = dm12.x;
        const int64_t i12 = dm12.y;

        const int64_t i01 = src1[i10*s10 + i11*s11 + i12*s12];

        const src0_t * src0_row = (const src0_t *)((const char *) src0_ptr + i01*nb01 + i11*nb02 + i12*nb03);
        if constexpr (std::is_same<src0_t, dst_t>::value) {
            dst[i10*s1 + i11*s2 + i12*s3 + i00] = src0_row[i00];
        } else {
            dst[i10*s1 + i11*s2 + i12*s3 + i00] = ggml_cuda_cast<dst_t>(src0_row[i00]);
        }
    }
}

// max elements (or int4 vectors) per row for k_get_rows_float_flat
#define GET_ROWS_FLAT_MAX_NE00 64
