// part of concat.cu, included there

// dim 0 concat where src1 is a transposed view (contiguous along dim 1), e.g. the conv input of GDN layers.
// Transposes src1 through a shared-memory tile so both the reads and the writes are coalesced.
static constexpr int CONCAT_T_TILE = 32;
static constexpr int CONCAT_T_ROWS = 8;

template <typename T>
static __global__ void concat_dim0_transposed(
        const char * src0, const char * src1, char * dst,
        const int64_t ne00, const int64_t ne10, const int64_t ne11,
        const int64_t nb01, const int64_t nb02, const int64_t nb10, const int64_t nb12,
        const int64_t nb1, const int64_t nb2) {
    __shared__ T tile[CONCAT_T_TILE][CONCAT_T_TILE + 1];

    const int64_t j0  = (int64_t) blockIdx.x * CONCAT_T_TILE; // src1 dim 0 (dst columns after ne00)
    const int64_t i10 = (int64_t) blockIdx.y * CONCAT_T_TILE; // src1 dim 1 (dst rows)
    const int64_t i2  = blockIdx.z;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    src0 += i2*nb02;
    src1 += i2*nb12;
    dst  += i2*nb2;

    for (int k = ty; k < CONCAT_T_TILE; k += CONCAT_T_ROWS) {
        const int64_t j = j0 + k;
        const int64_t i = i10 + tx;
        if (j < ne10 && i < ne11) {
            tile[k][tx] = *(const T *)(src1 + j*nb10 + i*sizeof(T));
        }
    }
    __syncthreads();
    for (int k = ty; k < CONCAT_T_TILE; k += CONCAT_T_ROWS) {
        const int64_t i = i10 + k;
        const int64_t j = j0 + tx;
        if (j < ne10 && i < ne11) {
            *(T *)(dst + i*nb1 + (ne00 + j)*sizeof(T)) = tile[tx][k];
        }
    }

    if (blockIdx.x == 0) {
        const int tid = ty*CONCAT_T_TILE + tx;
        for (int64_t idx = tid; idx < CONCAT_T_TILE*ne00; idx += CONCAT_T_TILE*CONCAT_T_ROWS) {
            const int64_t i = i10 + idx / ne00;
            const int64_t c = idx % ne00;
            if (i < ne11) {
                *(T *)(dst + i*nb1 + c*sizeof(T)) = *(const T *)(src0 + i*nb01 + c*sizeof(T));
            }
        }
    }
}

static bool concat_dim0_transposed_ok(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int dim) {
    const size_t ts = ggml_type_size(dst->type);
    return dim == 0 && !ggml_is_quantized(dst->type) && ts == 4 &&
        ggml_is_contiguous(dst) && src0->nb[0] == ts && src1->nb[1] == ts && src1->nb[0] >= ts*src1->ne[1] &&
        src0->ne[1] == src1->ne[1] && src0->ne[2] == src1->ne[2] &&
        src0->ne[3] == 1 && src1->ne[3] == 1 && src1->ne[2] <= 65535 && src1->ne[1] / CONCAT_T_TILE < 65535;
}
