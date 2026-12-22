// part of allreduce.cu, included there

// Copy-engine AllReduce of an F32 tensor that mul_mat computed in token slabs (ggml_cuda_ar_slab_state).
// Each slab is converted to BF16 and copied to the host as soon as its slab event fires, so the transfer
// overlaps the GEMM of the following slabs. The arithmetic matches the BF16 copy-engine path.
// Returns false without issuing any work when the shape does not fit; the caller then takes the normal path.
static bool ggml_cuda_ar_allreduce_slabs(
        ggml_cuda_ar_pipeline * p, ggml_backend_t * backends, ggml_tensor ** tensors) {
    GGML_ASSERT(p->n_devices == 2);
    ggml_backend_cuda_context * cuda_ctx[2];
    for (int i = 0; i < 2; ++i) {
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
    }
    const ggml_cuda_ar_slab_state & st = cuda_ctx[0]->ar_slab;

    const int64_t ne         = ggml_nelements(tensors[0]);
    const int64_t slab_elems = st.slab_rows * tensors[0]->ne[0];
    const size_t  nbytes     = (size_t) ne * sizeof(nv_bfloat16);
    if (nbytes > p->copy_bytes || ne > std::numeric_limits<int>::max()) {
        return false;
    }

    // Chunks never cross a slab boundary, so each one depends on a single slab event.
    const size_t chunk_bytes = ggml_cuda_ar_chunk_bytes(p, nbytes);
    size_t chunk_off[GGML_CUDA_AR_COPY_MAX_CHUNKS];
    size_t chunk_len[GGML_CUDA_AR_COPY_MAX_CHUNKS];
    int    chunk_end[ggml_cuda_ar_slab_state::MAX_SLABS]; // one past the last chunk of each slab
    int    n_chunks = 0;
    for (int k = 0; k < st.n_slabs; ++k) {
        const size_t s_off = (size_t) (k * slab_elems) * sizeof(nv_bfloat16);
        const size_t s_len = (size_t) std::min(slab_elems, ne - k * slab_elems) * sizeof(nv_bfloat16);
        for (size_t o = 0; o < s_len; o += chunk_bytes) {
            if (n_chunks == GGML_CUDA_AR_COPY_MAX_CHUNKS) {
                return false;
            }
            chunk_off[n_chunks] = s_off + o;
            chunk_len[n_chunks] = std::min(chunk_bytes, s_len - o);
            n_chunks++;
        }
        chunk_end[k] = n_chunks;
    }

    const int slot = ggml_cuda_ar_acquire_slot(p);
    const to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);

    // Stage 1: per slab, wait for its GEMM, convert to BF16 and copy it to pinned host memory.
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);
        cudaStream_t stream = p->streams[i];
        if (p->host_large_read_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, p->host_large_read_done[peer]));
        }
        const float * src = static_cast<const float *>(tensors[i]->data);
        nv_bfloat16 * src_bf16 = reinterpret_cast<nv_bfloat16 *>(p->dev_src[i]);
        int c = 0;
        for (int k = 0; k < st.n_slabs; ++k) {
            const int64_t e0 = k * slab_elems;
            CUDA_CHECK(cudaStreamWaitEvent(stream, cuda_ctx[i]->ar_slab.ready[k]));
            to_bf16(src + e0, src_bf16 + e0, std::min(slab_elems, ne - e0), stream);
            CUDA_CHECK(cudaGetLastError());
            for (; c < chunk_end[k]; ++c) {
                CUDA_CHECK(cudaMemcpyAsync(p->host_large[i].host + chunk_off[c], p->dev_src[i] + chunk_off[c],
                    chunk_len[c], cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[c], stream));
            }
        }
        CUDA_CHECK(cudaEventRecord(p->src_read_done[i], stream));
    }

    // Stage 2: pull the peer's chunks as they land, then add in place on the compute stream.
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);
        cudaStream_t h2d_stream = p->h2d_streams[i];
        if (p->dev_tmp_kernel_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(h2d_stream, p->dev_tmp_kernel_done[i]));
        }
        for (int c = 0; c < n_chunks; ++c) {
            CUDA_CHECK(cudaStreamWaitEvent(h2d_stream, p->ev_pool[peer][slot].cpy[c]));
            CUDA_CHECK(cudaMemcpyAsync(p->dev_tmp[i] + chunk_off[c], p->host_large[peer].host + chunk_off[c],
                chunk_len[c], cudaMemcpyHostToDevice, h2d_stream));
        }
        CUDA_CHECK(cudaEventRecord(p->host_large_read_done[i], h2d_stream));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, h2d_stream));

        cudaStream_t stream = cuda_ctx[i]->stream();
        CUDA_CHECK(cudaStreamWaitEvent(stream, p->ev_pool[i][slot].h2d));
        CUDA_CHECK(cudaStreamWaitEvent(stream, p->src_read_done[i]));

        const int block_size = 256;
        const int n_blocks   = (int) std::min<int64_t>((ne + block_size - 1) / block_size, 1024);
        ggml_cuda_ar_add_kernel<float, nv_bfloat16><<<n_blocks, block_size, 0, stream>>>(
            static_cast<float *>(tensors[i]->data), reinterpret_cast<const nv_bfloat16 *>(p->dev_tmp[i]), (int) ne);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], stream));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, stream));
    }
    p->host_large_read_done_valid = true;
    p->dev_tmp_kernel_done_valid  = true;
    return true;
}

// Launch the chunked kernel for one rank.  data points at the chunk start.
static void ggml_cuda_ar_launch_chunk(
        ggml_cuda_ar_pipeline * p, int i, cudaStream_t stream, void * data,
        size_t chunk_elems, ggml_type input_type, bool use_bf16) {
    const int peer = 1 - i;  // valid for n == 2 only

    int       n_blocks   = GGML_CUDA_AR_KERNEL_BLOCKS;
    uint8_t * host_mine  = p->host_buf[i].dev;
    uint8_t * host_other = p->host_buf[peer].dev;
    size_t    slot_bytes = p->buf_bytes;
    uint8_t * arrival    = p->arrival.dev;
    int     * counter    = p->counter[i];

#define LAUNCH_AR_KERNEL(T_dst, T_wire) \
    ggml_cuda_ar_kernel<T_dst, T_wire><<<dim3(n_blocks), dim3(256), 0, stream>>>( \
        reinterpret_cast<const T_dst *>(data), \
        reinterpret_cast<T_dst *>(data), \
        reinterpret_cast<T_wire *>(host_mine), \
        reinterpret_cast<const T_wire *>(host_other), \
        slot_bytes / sizeof(T_wire), \
        static_cast<int>(chunk_elems), \
        reinterpret_cast<int *>(arrival), \
        i, \
        counter)

    if (use_bf16) {
        GGML_ASSERT(input_type == GGML_TYPE_F32);
        LAUNCH_AR_KERNEL(float, nv_bfloat16);
    } else {
        switch (input_type) {
            case GGML_TYPE_F32:  LAUNCH_AR_KERNEL(float,       float);       break;
            case GGML_TYPE_F16:  LAUNCH_AR_KERNEL(half,        half);        break;
            case GGML_TYPE_BF16: LAUNCH_AR_KERNEL(nv_bfloat16, nv_bfloat16); break;
            default: GGML_ASSERT(false);
        }
    }

#undef LAUNCH_AR_KERNEL
    CUDA_CHECK(cudaGetLastError());
}
