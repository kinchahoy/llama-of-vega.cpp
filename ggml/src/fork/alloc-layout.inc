// part of ggml-alloc.c, included there

static bool ggml_gallocr_needs_realloc(ggml_gallocr_t galloc, struct ggml_cgraph * graph) {
    return !ggml_gallocr_graph_fits(galloc, graph, galloc->node_allocs, galloc->n_nodes, galloc->n_leafs);
}

// store the active layout into the cache under the graph's topology key plus
// the buffer-id assignment it was reserved with - same-topology graphs with
// different assignments (multi-buffer schedulers) get separate slots
static void ggml_gallocr_layout_store(ggml_gallocr_t galloc, uint64_t key, uint64_t key_ids) {
    if (key == 0) {
        return;
    }
    galloc->active_key_ids = key_ids;

    struct gallocr_layout * dst = NULL;
    for (int i = 0; i < GGML_GALLOC_MAX_LAYOUTS; i++) {
        if (galloc->layouts[i].key == key && galloc->layouts[i].key_ids == key_ids) {
            dst = &galloc->layouts[i];
            break;
        }
    }

    // never replace a cached layout that fully covers the new one - the
    // worst-case layouts reserved at context init must survive the smaller
    // per-chunk reserves that the scheduler's ids-changed path performs, or
    // later chunks can never fit the cache
    if (dst != NULL && dst->n_nodes == galloc->n_nodes && dst->n_leafs == galloc->n_leafs) {
        bool dominated = true;
        for (int i = 0; i < galloc->n_nodes && dominated; i++) {
            const struct node_alloc * a = &dst->node_allocs[i];
            const struct node_alloc * b = &galloc->node_allocs[i];
            if (a->dst.size_max < b->dst.size_max) {
                dominated = false;
            }
            for (int j = 0; j < GGML_MAX_SRC && dominated; j++) {
                if (a->src[j].size_max < b->src[j].size_max) {
                    dominated = false;
                }
            }
        }
        for (int i = 0; i < galloc->n_leafs && dominated; i++) {
            if (dst->leaf_allocs[i].leaf.size_max < galloc->leaf_allocs[i].leaf.size_max) {
                dominated = false;
            }
        }
        if (dominated) {
            dst->last_used = ++galloc->layout_uses;
            return;
        }
    }
    if (dst == NULL) {
        for (int i = 0; i < GGML_GALLOC_MAX_LAYOUTS; i++) {
            if (galloc->layouts[i].key == 0) {
                dst = &galloc->layouts[i];
                break;
            }
        }
    }
    if (dst == NULL) {
        dst = &galloc->layouts[0];
        for (int i = 1; i < GGML_GALLOC_MAX_LAYOUTS; i++) {
            if (galloc->layouts[i].last_used < dst->last_used) {
                dst = &galloc->layouts[i];
            }
        }
    }

    if (dst->n_nodes < galloc->n_nodes) {
        free(dst->node_allocs);
        dst->node_allocs = calloc(galloc->n_nodes, sizeof(struct node_alloc));
        GGML_ASSERT(dst->node_allocs != NULL);
    }
    if (dst->n_leafs < galloc->n_leafs) {
        free(dst->leaf_allocs);
        dst->leaf_allocs = calloc(galloc->n_leafs, sizeof(struct leaf_alloc));
        GGML_ASSERT(dst->leaf_allocs != NULL);
    }
    memcpy(dst->node_allocs, galloc->node_allocs, galloc->n_nodes*sizeof(struct node_alloc));
    memcpy(dst->leaf_allocs, galloc->leaf_allocs, galloc->n_leafs*sizeof(struct leaf_alloc));
    dst->n_nodes   = galloc->n_nodes;
    dst->n_leafs   = galloc->n_leafs;
    dst->key       = key;
    dst->key_ids   = key_ids;
    dst->last_used = ++galloc->layout_uses;
}

static bool ggml_gallocr_tensor_alloc_in_bounds(ggml_gallocr_t galloc, const struct tensor_alloc * ta) {
    if (ta->buffer_id < 0 || ta->size_max == 0 || ta->addr.chunk < 0) {
        return true;
    }
    const struct vbuffer * buf = galloc->buffers[ta->buffer_id];
    if (buf == NULL || ta->addr.chunk >= GGML_VBUFFER_MAX_CHUNKS || buf->chunks[ta->addr.chunk] == NULL) {
        return false;
    }
    const size_t chunk_size = ggml_backend_buffer_get_size(buf->chunks[ta->addr.chunk]);
    return ta->addr.offset <= chunk_size && ta->size_max <= chunk_size - ta->addr.offset;
}

// a cached layout is only valid while the buffers still hold all of its tensors
static bool ggml_gallocr_layout_in_bounds(ggml_gallocr_t galloc, const struct gallocr_layout * lay) {
    for (int i = 0; i < lay->n_nodes; i++) {
        if (!ggml_gallocr_tensor_alloc_in_bounds(galloc, &lay->node_allocs[i].dst)) {
            return false;
        }
    }
    for (int i = 0; i < lay->n_leafs; i++) {
        if (!ggml_gallocr_tensor_alloc_in_bounds(galloc, &lay->leaf_allocs[i].leaf)) {
            return false;
        }
    }
    return true;
}

// try to satisfy the graph from a cached layout - on hit the cached layout
// becomes the active allocation and no reserve (hence no scheduler drain)
// is needed
static bool ggml_gallocr_layout_restore(ggml_gallocr_t galloc, struct ggml_cgraph * graph, uint64_t key_ids) {
    // With many per-device buffers (-sm layer) a cached slot's buffer
    // assignment can disagree with the current split assignment, which binds
    // tensors into the wrong device's buffer - observed as illegal memory
    // access. Restoring there requires the caller to supply the current
    // assignment's checksum (key_ids != 0) so only an exactly-matching layout
    // is adopted. The two-buffer case (CPU plus one device or meta backend)
    // cannot disagree and stays valid without it.
    if (galloc->n_buffers > 2 && key_ids == 0) {
        return false;
    }

    const uint64_t key = ggml_gallocr_graph_key(graph);
    for (int i = 0; i < GGML_GALLOC_MAX_LAYOUTS; i++) {
        struct gallocr_layout * lay = &galloc->layouts[i];
        if (lay->key != key) {
            continue;
        }
        if (key_ids != 0 && lay->key_ids != key_ids) {
            continue;
        }
        if (!ggml_gallocr_graph_fits(galloc, graph, lay->node_allocs, lay->n_nodes, lay->n_leafs)) {
            return false;
        }
        if (!ggml_gallocr_layout_in_bounds(galloc, lay)) {
            return false;
        }

        if (galloc->n_nodes < lay->n_nodes) {
            free(galloc->node_allocs);
            galloc->node_allocs = calloc(lay->n_nodes, sizeof(struct node_alloc));
            GGML_ASSERT(galloc->node_allocs != NULL);
        }
        if (galloc->n_leafs < lay->n_leafs) {
            free(galloc->leaf_allocs);
            galloc->leaf_allocs = calloc(lay->n_leafs, sizeof(struct leaf_alloc));
            GGML_ASSERT(galloc->leaf_allocs != NULL);
        }
        memcpy(galloc->node_allocs, lay->node_allocs, lay->n_nodes*sizeof(struct node_alloc));
        memcpy(galloc->leaf_allocs, lay->leaf_allocs, lay->n_leafs*sizeof(struct leaf_alloc));
        galloc->n_nodes = lay->n_nodes;
        galloc->n_leafs = lay->n_leafs;
        galloc->active_key_ids = lay->key_ids;
        lay->last_used  = ++galloc->layout_uses;
        return true;
    }
    return false;
}
