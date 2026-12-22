// part of ggml-backend-meta.cpp, included there

// A statically allocated MIRRORED tensor may name the lanes that hold a copy in nr[1], a bit per lane, with 0 meaning every lane.
// Only leaf tensors outside a compute buffer honor it, because a compute tensor inherits its sources' split state and must still exist on every lane.
static uint32_t ggml_backend_meta_mirror_lane_mask(const ggml_backend_meta_split_state & split_state, const struct ggml_tensor * tensor) {
    if (split_state.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED || split_state.n_segments != 1) {
        return 0;
    }
    if (tensor->op != GGML_OP_NONE || tensor->view_src != nullptr || tensor->buffer == nullptr ||
            ggml_backend_buffer_get_usage(tensor->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return 0;
    }
    return split_state.nr[1];
}

// True when lane j holds no copy of the MIRRORED tensor that owns this tensor's data, so reads, writes and compute must not touch that lane.
// A view carries its full shape on every lane, so presence is decided by the view root, which is where the mask left an empty tensor.
static bool ggml_backend_meta_mirror_lane_absent(const struct ggml_tensor * tensor, size_t j) {
    const ggml_tensor * root = tensor;
    while (root->view_src != nullptr) {
        root = root->view_src;
    }
    if (ggml_nelements(root) == 0 || root->buffer == nullptr || !ggml_backend_buffer_is_meta(root->buffer)) {
        return false;
    }
    const ggml_tensor * simple_root = ggml_backend_meta_buffer_simple_tensor(root, j);
    return simple_root != nullptr && ggml_nelements(simple_root) == 0;
}

// Ops that read whole rows. Keep in sync with the cases that route to handle_per_row below.
// A source split along axis 0 holds only part of each row, so the backend gathers it first.
static bool ggml_backend_meta_op_needs_full_rows(const struct ggml_tensor * tensor) {
    switch (tensor->op) {
        case GGML_OP_SUM_ROWS:
        case GGML_OP_CUMSUM:
        case GGML_OP_MEAN:
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_GROUP_NORM:
        case GGML_OP_L2_NORM:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            return true;
        default:
            return false;
    }
}
