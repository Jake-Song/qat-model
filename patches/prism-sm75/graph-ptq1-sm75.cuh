#pragma once

// Included after ggml_cuda_fwht_q8_find_uses in ggml-cuda.cu.
static bool ptq1_sm75_fusion_enabled(int cc) {
    static const bool enabled = ggml_cuda_env_tristate("GGML_CUDA_PTQ1_SM75") != 0 &&
                                ggml_cuda_env_tristate("GGML_CUDA_FWHT_FUSION") != 0 &&
                                ggml_cuda_env_tristate("GGML_CUDA_NORM_FWHT_FUSION") != 0 &&
                                ggml_cuda_env_tristate("GGML_CUDA_NORM_FWHT_Q8") != 0;
    return enabled && cc == GGML_CUDA_CC_TURING && !ggml_cuda_batch_invariant();
}

// Decode uses a private PT buffer so a later fused GLU cannot overwrite
// its input. For prefill, use the final F32 tensor only if it is disjoint
// from all inputs and large enough for the MMQ tile's padding.
static bool try_ptq1_sm75_transform(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int i_mm,
        const ggml_tensor * x, const ggml_tensor * signs, const ggml_tensor * rms, const ggml_tensor * weight,
        ggml_tensor * normed, const ggml_tensor * gate) {
    ggml_cuda_fwht_q8_uses u;
    const int64_t count = ggml_nelements(x);
    const bool mmq = gate && count > 4096;
    std::unique_ptr<ggml_cuda_pool_alloc<char>> buf;
    void * out;
    if (mmq) {
        static const int flag = ggml_cuda_env_tristate("GGML_CUDA_FWHT_MMQ");
        const int cc = GGML_CUDA_CC_TURING;
        const ggml_tensor * mm = graph->nodes[i_mm];
        if (!(flag < 0 ? sm75_fwht_mmq_default(cc) || ggml_cuda_prefill_opt(cc) : flag == 1) ||
                !ggml_cuda_fwht_mmq_find_uses(graph, i_mm, cc, u) || u.wtype != GGML_TYPE_PTQ1_0 ||
                u.K != 4096 || u.ncols != count/4096 ||
                size_t(count/128)*144 + 256*1024 > ggml_nbytes(mm)) {
            return false;
        }
        const uintptr_t base = (uintptr_t) mm->data;
        for (const ggml_tensor * in : {x, gate, weight, signs}) {
            if (in && (uintptr_t) in->data < base + ggml_nbytes(mm) &&
                    base < (uintptr_t) in->data + ggml_nbytes(in)) {
                return false;
            }
        }
        out = mm->data;
    } else {
        if (!ggml_cuda_fwht_q8_find_uses(graph, i_mm, GGML_CUDA_CC_TURING, false, u) ||
                u.wtype != GGML_TYPE_PTQ1_0 || u.K != count || u.ncols != 1 ||
                ggml_cuda_q8_1_layout_host(u.wtype, 1, false) != GGML_CUDA_Q8_1_PT) {
            return false;
        }
        buf = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), u.K/QK8_1*sizeof(block_q8_1));
        out = buf->get();
    }
    if (!ggml_cuda_try_fwht_ptq1_sm75(ctx, x, signs, out, rms, weight, normed, gate)) {
        return false;
    }
    ggml_cuda_fwht_q8 e;
    e.layout = mmq ? GGML_CUDA_Q8_1_MMQ_D4 : GGML_CUDA_Q8_1_PT;
    e.ne0 = u.K;
    e.ncols = u.ncols;
    e.data = out;
    for (int a = 0; a < u.n_aliases; ++a) {
        ctx.fwht_q8().set(u.aliases[a], e);
    }
    if (buf) {
        ctx.fwht_q8().held.push_back(std::move(buf));
    }
    return true;
}

// Fold the head permutation or strided gate copy into the output rotation.
// Accept only the exact views and single-use chains of the 4096-wide attention output.
static int try_ptq1_sm75_attention(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int i) {
    const auto n = graph->nodes + i;
    const bool gdn = n[0]->op == GGML_OP_RMS_NORM;
    const int last = gdn ? 10 : 5;
    const int64_t count = ggml_nelements(n[0]);
    const int64_t tokens = count/4096;
    if (count % 4096 != 0 || tokens < 1 || tokens > 1024 ||
            !ptq1_sm75_fusion_enabled(ggml_cuda_info().devices[ctx.device].cc) ||
            !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }
    const ggml_tensor * x;
    const ggml_tensor * gate;
    const ggml_tensor * weight = nullptr;
    if (gdn) {
        if (!ggml_can_fuse_subgraph(graph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_GLU, GGML_OP_RESHAPE,
                    GGML_OP_RESHAPE, GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_MUL,
                    GGML_OP_RESHAPE, GGML_OP_MUL_MAT }, { i + last })) {
            return 0;
        }
        x = n[0]->src[0];
        weight = n[1]->src[1];
        gate = n[2]->src[0];
        const ggml_tensor * perm = n[5];
        if (!x || !gate || !weight || x->ne[0] != 128 || x->ne[1] != 32 ||
                x->ne[2] != tokens || x->ne[3] != 1 || !ggml_are_same_shape(x, gate) ||
                !ggml_is_contiguous(gate) || !ggml_is_contiguous(n[2]) || n[1]->src[0] != n[0] || weight->type != GGML_TYPE_F32 ||
                weight->ne[0] != 128 || ggml_nelements(weight) != 128 || !ggml_is_contiguous(weight) ||
                n[2]->src[1] != n[1] || ggml_get_glu_op(n[2]) != GGML_GLU_OP_SWIGLU ||
                ggml_get_op_params_i32(n[2], 1) != 0 || perm->data != n[2]->data ||
                perm->ne[0] != 128 || perm->ne[1] != 2 || perm->ne[2] != 16 ||
                perm->nb[0] != 4 || perm->nb[1] != 8192 || perm->nb[2] != 512 ||
                (tokens > 1 && perm->nb[3] != 16384)) {
            return 0;
        }
    } else {
        if (!ggml_can_fuse_subgraph(graph, i, { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL,
                    GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT }, { i + last })) {
            return 0;
        }
        gate = n[0]->src[0];
        x = n[2]->src[0];
        if (!gate || !x || !ggml_are_same_shape(x, n[0]) || gate->ne[0] != 256 || gate->ne[1] != 16 ||
                gate->ne[2] != tokens || gate->ne[3] != 1 || gate->nb[0] != 4 || gate->nb[1] != 2048 ||
                (tokens > 1 && gate->nb[2] != 32768) ||
                n[1]->src[0] != n[0] || ggml_get_unary_op(n[1]) != GGML_UNARY_OP_SIGMOID ||
                n[2]->src[1] != n[1]) {
            return 0;
        }
    }
    for (int j = 0; j <= last; ++j) {
        if (n[j]->type != GGML_TYPE_F32 || ggml_nelements(n[j]) != count ||
                (j >= 3 && j < last && n[j]->src[0] != n[j-1]) ||
                (j < last && ggml_node_get_use_count(graph, i+j) != 1)) {
            return 0;
        }
    }
    const ggml_tensor * signs = n[last-2]->src[1];
    const ggml_tensor * mm = n[last];
    if (!ggml_is_contiguous(mm) || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || gate->type != GGML_TYPE_F32 ||
            !signs || signs->type != GGML_TYPE_F32 || !ggml_is_contiguous(signs) ||
            signs->ne[0] != 4096 || ggml_nelements(signs) != 4096 || n[last-2]->ne[0] != 4096 ||
            mm->src[1] != n[last-1] || mm->ne[0] != 512 || mm->src[0]->ne[0] != 512 ||
            (mm->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_get_op_params_i32(mm, 1) != GGML_HINT_SRC0_IS_HADAMARD) {
        return 0;
    }
    return try_ptq1_sm75_transform(ctx, graph, i+last, x, signs, gdn ? n[0] : nullptr, weight, nullptr, gate) ? last : 0;
}
