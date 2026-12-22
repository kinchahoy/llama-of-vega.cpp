// part of ggml-alloc.c, included there

static uint64_t ggml_gallocr_graph_tensor_ordinal(
        const struct ggml_hash_set * tensors, const uint64_t * ordinals, const struct ggml_tensor * tensor) {
    if (tensor == NULL) {
        return 0;
    }
    const size_t slot = ggml_hash_find(tensors, tensor);
    if (slot == GGML_HASHSET_FULL || !ggml_bitset_get(tensors->used, slot)) {
        return UINT64_MAX;
    }
    return ordinals[slot];
}

// checksum over graph connectivity, ops and types. Floating-point shapes stay
// excluded so one worst-case prefill layout can serve smaller runtime chunks.
static uint64_t ggml_gallocr_graph_key(const struct ggml_cgraph * graph) {
    uint64_t h = 1469598103934665603ULL;
    const size_t n_tensors = (size_t) graph->n_nodes + (size_t) graph->n_leafs;
    if (n_tensors == 0) {
        return h;
    }

    struct ggml_hash_set tensors = ggml_hash_set_new(n_tensors);
    uint64_t * ordinals = calloc(tensors.size, sizeof(*ordinals));
    GGML_ASSERT(ordinals != NULL);

    for (int i = 0; i < graph->n_nodes; i++) {
        const size_t slot = ggml_hash_find_or_insert(&tensors, graph->nodes[i]);
        ordinals[slot] = (uint64_t) i + 1;
    }
    for (int i = 0; i < graph->n_leafs; i++) {
        const size_t slot = ggml_hash_find_or_insert(&tensors, graph->leafs[i]);
        ordinals[slot] = (uint64_t) graph->n_nodes + (uint64_t) i + 1;
    }

#define GGML_GALLOC_KEY_MIX(v) h = (h ^ (uint64_t)(v)) * 1099511628211ULL
    GGML_GALLOC_KEY_MIX(graph->n_nodes);
    GGML_GALLOC_KEY_MIX(graph->n_leafs);
    for (int i = 0; i < graph->n_nodes; i++) {
        const struct ggml_tensor * node = graph->nodes[i];
        GGML_GALLOC_KEY_MIX(node->op);
        GGML_GALLOC_KEY_MIX(node->type);
        GGML_GALLOC_KEY_MIX(node->flags);
        GGML_GALLOC_KEY_MIX(node->view_src != NULL || node->data != NULL);
        GGML_GALLOC_KEY_MIX(ggml_gallocr_graph_tensor_ordinal(&tensors, ordinals, node->view_src));
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            GGML_GALLOC_KEY_MIX(ggml_gallocr_graph_tensor_ordinal(&tensors, ordinals, node->src[j]));
        }
    }
    for (int i = 0; i < graph->n_leafs; i++) {
        const struct ggml_tensor * leaf = graph->leafs[i];
        GGML_GALLOC_KEY_MIX(leaf->op);
        GGML_GALLOC_KEY_MIX(leaf->type);
        GGML_GALLOC_KEY_MIX(leaf->flags);
        GGML_GALLOC_KEY_MIX(leaf->view_src != NULL || leaf->data != NULL);
        GGML_GALLOC_KEY_MIX(ggml_gallocr_graph_tensor_ordinal(&tensors, ordinals, leaf->view_src));
        // Integer graph inputs carry row, position and sequence plans. Their
        // dimensions can change the allocation lifetime topology even when the
        // op/type sequence is identical (for example, a DSV4 ubatch that first
        // mixes two server slots). Keep variable-size floating-point masks out
        // of the key so ordinary long-prefill chunks still share one layout.
        if ((leaf->flags & GGML_TENSOR_FLAG_INPUT) &&
                (leaf->type == GGML_TYPE_I32 || leaf->type == GGML_TYPE_I64)) {
            for (int d = 0; d < GGML_MAX_DIMS; d++) {
                GGML_GALLOC_KEY_MIX(leaf->ne[d]);
            }
        }
    }
#undef GGML_GALLOC_KEY_MIX
    free(ordinals);
    ggml_hash_set_free(&tensors);
    return h == 0 ? 1 : h;
}

// checksum of a buffer-id assignment, mixed per node/leaf in graph order
static uint64_t ggml_gallocr_ids_key(const struct ggml_cgraph * graph,
        const int * node_buffer_ids, const int * leaf_buffer_ids) {
    uint64_t h = 1469598103934665603ULL;
#define GGML_GALLOC_KEY_MIX(v) h = (h ^ (uint64_t)(v)) * 1099511628211ULL
    for (int i = 0; i < graph->n_nodes; i++) {
        GGML_GALLOC_KEY_MIX(node_buffer_ids ? node_buffer_ids[i] : 0);
    }
    for (int i = 0; i < graph->n_leafs; i++) {
        GGML_GALLOC_KEY_MIX(leaf_buffer_ids ? leaf_buffer_ids[i] : 0);
    }
#undef GGML_GALLOC_KEY_MIX
    return h == 0 ? 1 : h;
}

static void ggml_gallocr_layout_store(ggml_gallocr_t galloc, uint64_t key, uint64_t key_ids);
static bool ggml_gallocr_layout_restore(ggml_gallocr_t galloc, struct ggml_cgraph * graph, uint64_t key_ids);
