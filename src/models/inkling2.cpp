#include "models.h"
#include "../llama-memory-hybrid-iswa.h"

// ---------------------------------------------------------------------------
// Inkling 2 Mini (Thinking Machines): a looped decoder with a relative-distance
// attention bias instead of RoPE, short convolutions on K/V/attn-out/ffn-out,
// cross-layer attention residuals and a sigmoid-routed MoE.
//
// Ported from llama.cpp (PR #32694 / #32704) onto the BWE graph: the bias is
// gathered from a padded relative-bias table by the KV distance index that the
// hybrid-iswa memory already produces for the private Inkling arch.
// ---------------------------------------------------------------------------

// y = a*s + b, b broadcast to every element (the fused op is not in this fork)
static ggml_tensor * inkling2_scale_bias(ggml_context * ctx, ggml_tensor * a, float s, float b) {
    a = ggml_scale(ctx, a, s);
    if (b != 0.0f) {
        a = ggml_add(ctx, a, ggml_fill(ctx, a, b));
    }
    return a;
}

class llm_graph_input_inkling2 : public llm_graph_input_i {
public:
    llm_graph_input_inkling2(
            const llama_hparams & hparams,
            const llama_memory_hybrid_iswa_context * mctx) :
        hparams(hparams),
        mctx(mctx) {}
    virtual ~llm_graph_input_inkling2() = default;

    void set_input(const llama_ubatch * ubatch) override {
        if (tau) {
            GGML_ASSERT(ggml_backend_buffer_is_host(tau->buffer));
            float * data = (float *) tau->data;

            const float n_floor = (float) hparams.n_log_scale_floor;
            const float alpha   = hparams.f_log_scale_alpha;

            for (int64_t i = 0; i < (int64_t) ubatch->n_tokens; ++i) {
                const float eff = (float) (ubatch->pos[i] + 1) / n_floor;
                data[i] = 1.0f + alpha*logf(std::max(eff, 1.0f));
            }
        }

        if (rel_idx) {
            mctx->get_attn()->get_base()->set_input_pos_rel_flat(rel_idx, ubatch, hparams.n_relative_extent);
        }

        if (rel_idx_swa) {
            mctx->get_attn()->get_swa()->set_input_pos_rel_flat(rel_idx_swa, ubatch, hparams.n_relative_extent);
        }
    }

    // the tokens, positions and the KV index tables are rewritten by set_input, so the graph can be reused
    // as long as its shapes still fit: a rebuild per token is what keeps the graph (and its CUDA graph) from
    // ever being replayed
    bool can_reuse(const llm_graph_params & params) override {
        const auto * mctx_new = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx);

        bool res = true;

        const int64_t n_tokens = (int64_t) params.ubatch.n_tokens;

        res &= (tau != nullptr) == (hparams.n_log_scale_floor > 0);
        res &= tau == nullptr || tau->ne[2] == n_tokens;

        // the rel index tables are sized by the cache extents, which the flash path takes from the occupied run
        const int64_t n_kv_base = mctx_new->get_attn()->get_base()->get_n_kv();
        const int64_t n_kv_swa  = mctx_new->get_attn()->get_swa ()->get_n_kv();

        const uint32_t n_flash_base = flash_on ? mctx_new->get_attn()->get_base()->get_n_kv_pos_contiguous() : 0;
        const uint32_t n_flash_swa  = flash_on ? mctx_new->get_attn()->get_swa ()->get_n_kv_pos_contiguous() : 0;

        const int64_t n_rel_base = all_flash && n_flash_base > 0 ? (int64_t) n_flash_base : n_kv_base;
        const int64_t n_rel_swa  = all_flash && n_flash_swa  > 0 ? (int64_t) n_flash_swa  : n_kv_swa;

        res &= (rel_idx     == nullptr) == !has_rel_idx;
        res &= (rel_idx_swa == nullptr) == !has_rel_idx_swa;
        res &= rel_idx     == nullptr || (rel_idx->ne[0]     == n_rel_base && rel_idx->ne[1]     == n_tokens);
        res &= rel_idx_swa == nullptr || (rel_idx_swa->ne[0] == n_rel_swa  && rel_idx_swa->ne[1] == n_tokens);

        if (res) {
            // set_input reads the tables through this pointer
            this->mctx = mctx_new;
        }

        return res;
    }

    ggml_tensor * tau         = nullptr; // F32 [1, 1, n_tokens]
    ggml_tensor * rel_idx     = nullptr; // I32 [n_kv_base, n_tokens], flat gather into the padded table
    ggml_tensor * rel_idx_swa = nullptr; // I32 [n_kv_swa,  n_tokens]

    // the build's cache-extent decision, needed to recompute the table shapes in can_reuse
    bool all_flash        = false;
    bool flash_on         = false;
    bool has_rel_idx      = false;
    bool has_rel_idx_swa  = false;

    const llama_hparams hparams;

    const llama_memory_hybrid_iswa_context * mctx;
};

void llama_model_inkling2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_QK_CLIP,           hparams.f_qk_clip);
    ml.get_key(LLM_KV_ATTN_RES_BLOCK_SIZE,         hparams.attn_res_block_size);
    ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache);

    // relative-position bias, and the log-scaled positions of the full-attention layers
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_LENGTH, hparams.n_relative);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_EXTENT, hparams.n_relative_extent);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_CLIP,   hparams.f_relative_clip);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_FLOOR, hparams.n_log_scale_floor);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_ALPHA, hparams.f_log_scale_alpha);

    // the embedding and output tensors are padded past the vocabulary
    ml.get_key(LLM_KV_VOCAB_SIZE,          hparams.n_vocab_padded);
    ml.get_key(LLM_KV_VOCAB_SIZE_UNPADDED, hparams.n_vocab_unpadded);

    // MoE
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    ml.get_key(LLM_KV_ACTIVATION_SITU_BETA,        hparams.situ_beta);
    ml.get_key(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, hparams.situ_linear_beta);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);

    hparams.f_final_logit_softcapping = 0.0f;
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING, hparams.f_final_logit_softcapping, false);

    // sliding window
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa);
    ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl, hparams.n_layer());

    if (!hparams.n_relative || !hparams.n_relative_extent || !hparams.n_swa ||
        !hparams.attn_res_block_size || !hparams.n_log_scale_floor || hparams.n_shortconv_l_cache < 2 ||
        hparams.n_shortconv_l_cache > 64 || hparams.n_relative_extent > INT32_MAX || hparams.n_swa > INT32_MAX ||
        !hparams.n_vocab_unpadded || hparams.n_vocab_unpadded > hparams.n_vocab_padded) {
        throw std::runtime_error("inkling2: invalid dimensions, vocabulary, or layer pattern");
    }

    for (float value : {hparams.f_norm_rms_eps, hparams.f_qk_clip, hparams.f_relative_clip, hparams.situ_beta, hparams.situ_linear_beta}) {
        if (!std::isfinite(value) || value <= 0.0f) {
            throw std::runtime_error("inkling2: normalization, clipping and scaling parameters must be finite and positive");
        }
    }

    if (!std::isfinite(hparams.f_log_scale_alpha) || hparams.f_log_scale_alpha < 0.0f) {
        throw std::runtime_error("inkling2: invalid logarithmic scale");
    }

    hparams.swa_type                = LLAMA_SWA_TYPE_STANDARD;
    hparams.expert_router_f32       = true;
    hparams.expert_weights_norm_eps = 1e-20f;

    // no RoPE, the relative-position bias carries the positions
    hparams.rope_pattern.fill(0);

    // the convolution state keeps K, V, the attention output and the FFN output of the widest layer
    uint64_t n_channels_max = 0;

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.n_head_kv(il) || hparams.n_head(il) % hparams.n_head_kv(il) ||
            hparams.n_embd_head_k(il) != hparams.n_embd_head_v(il) || !hparams.n_expert_used(il) ||
            hparams.n_expert_used(il) > hparams.n_expert || !hparams.n_ff_exp(il)) {
            throw std::runtime_error("inkling2: invalid attention or expert dimensions");
        }

        n_channels_max = std::max<uint64_t>(n_channels_max, 2ull * hparams.n_embd_k_gqa(il) + 2ull * hparams.n_embd);
    }

    if (n_channels_max * (hparams.n_shortconv_l_cache - 1) > UINT32_MAX) {
        throw std::runtime_error("inkling2: convolution state is too large");
    }

    hparams.n_sconv_channels = n_channels_max;

    // every layer carries both an attention KV cache and a recurrent (conv) state
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        hparams.is_recr_impl[il] = 1;
    }

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_inkling2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    if (hparams.n_vocab_unpadded != vocab.n_tokens()) {
        throw std::runtime_error("inkling2: tokenizer size must equal the unpadded vocabulary size");
    }

    const int64_t n_vocab_padded = hparams.n_vocab_padded;
    const int64_t n_rel          = hparams.n_relative;
    const int64_t n_conv         = hparams.n_shortconv_l_cache;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,      "weight"),    {n_embd, n_vocab_padded}, 0);
    tok_norm = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "weight", 0), {n_embd}, 0);

    // output
    output           = create_tensor(tn(LLM_TENSOR_OUTPUT,           "weight"), {n_embd, n_vocab_padded}, 0);
    output_norm      = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,      "weight"), {n_embd}, 0);
    output_res_query = create_tensor(tn(LLM_TENSOR_OUTPUT_RES_QUERY, "weight"), {n_embd}, 0);

    for (int i = 0; i < n_layer_phys(); ++i) {
        auto & layer = layers[i];

        const int64_t n_head      = hparams.n_head(i);
        const int64_t n_head_kv   = hparams.n_head_kv(i);
        const int64_t n_embd_head = hparams.n_embd_head_k(i);
        const int64_t n_ff_exp    = hparams.n_ff_exp(i);
        const int64_t n_extent    = hparams.is_swa(i) ? hparams.n_swa : hparams.n_relative_extent;

        // attention
        layer.wq        = create_tensor(tn(LLM_TENSOR_ATTN_Q,    "weight", i), {n_embd, n_embd_head*n_head}, 0);
        layer.wk        = create_tensor(tn(LLM_TENSOR_ATTN_K,    "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
        layer.wv        = create_tensor(tn(LLM_TENSOR_ATTN_V,    "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
        layer.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "weight", i), {n_embd_head*n_head, n_embd}, 0);
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head*n_head}, 0);

        layer.attn_q_clip    = create_tensor(tn(LLM_TENSOR_ATTN_Q_CLIP,    "weight", i), {n_embd_head, n_head}, 0);
        layer.attn_sink_proj = create_tensor(tn(LLM_TENSOR_ATTN_SINK_PROJ, "weight", i), {n_embd, n_head}, 0);

        // relative-position bias
        layer.attn_rel      = create_tensor(tn(LLM_TENSOR_ATTN_REL,      "weight", i), {n_embd, n_rel*n_head}, 0);
        layer.attn_rel_bias = create_tensor(tn(LLM_TENSOR_ATTN_REL_BIAS, "weight", i), {n_rel, n_extent}, 0);
        layer.attn_rel_clip = create_tensor(tn(LLM_TENSOR_ATTN_REL_CLIP, "weight", i), {n_rel, n_head}, 0);

        // short convolutions
        layer.attn_k_conv    = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_v_conv    = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_post_conv = create_tensor(tn(LLM_TENSOR_ATTN_POST_CONV, "weight", i), {n_conv, n_embd}, 0);
        layer.ffn_post_conv  = create_tensor(tn(LLM_TENSOR_FFN_POST_CONV,  "weight", i), {n_conv, n_embd}, 0);

        if (hparams.is_swa(i)) {
            layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        } else {
            // full-attention layers: separate Q, K and V input norms, and input-dependent taps for the K and V convolutions
            layer.attn_q_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_K_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_v_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_V_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
            layer.attn_v_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
        }

        // block attention residuals
        if (i > 0) {
            layer.attn_res_query = create_tensor(tn(LLM_TENSOR_ATTN_RES_QUERY, "weight", i), {n_embd, hparams.is_swa(i) ? 1 : 3}, 0);
        }
        layer.ffn_res_query = create_tensor(tn(LLM_TENSOR_FFN_RES_QUERY, "weight", i), {n_embd}, 0);

        // MoE
        layer.ffn_norm         = create_tensor(tn(LLM_TENSOR_FFN_NORM,         "weight", i), {n_embd}, 0);
        layer.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, TENSOR_NOT_REQUIRED);
        layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", i), {n_embd, 2*n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {n_ff_exp, n_embd, n_expert}, 0);

        // per-expert weight scales, applied by build_moe_ffn via the *_s tensors below
        layer.ffn_up_exps_s   = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
        layer.ffn_down_exps_s = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "scale", i), {n_expert}, TENSOR_NOT_REQUIRED);
    }
}

std::unique_ptr<llm_graph_context> llama_model_inkling2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

// scale each row down to an L2 norm of at most threshold, after the optional per-channel scale
ggml_tensor * llama_model_inkling2::graph::clip(ggml_tensor * cur, ggml_tensor * scale, float threshold) {
    if (scale) {
        cur = ggml_mul(ctx0, cur, scale);
    }

    ggml_tensor * norm = ggml_sqrt(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, cur)));
    norm = inkling2_scale_bias(ctx0, norm, 1.0f, 1e-6f);

    ggml_tensor * factor = ggml_div(ctx0, ggml_fill(ctx0, norm, threshold), norm);

    return ggml_mul(ctx0, cur, ggml_clamp(ctx0, factor, 0.0f, 1.0f));
}

// attention over the depth: mix the earlier block outputs and cur with learned queries
ggml_tensor * llama_model_inkling2::graph::mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query) {
    ggml_tensor * states = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);
    for (ggml_tensor * block : blocks) {
        states = ggml_concat(ctx0, ggml_reshape_3d(ctx0, block, n_embd, 1, n_tokens), states, 1);
    }
    states = ggml_rms_norm(ctx0, states, 1e-6f);

    ggml_tensor * queries = ggml_repeat(ctx0, query, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, query->ne[1], n_tokens));

    ggml_tensor * scores = ggml_mul_mat(ctx0, states, queries);
    scores = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f/sqrtf(n_embd), 0.0f);

    return ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, states)), scores);
}

// causal short convolution with a residual; dynamic adds input-dependent taps per head
// the last n_conv - 1 inputs of each sequence live in the recurrent state at channel offset `offset`
ggml_tensor * llama_model_inkling2::graph::convolve(
        ggml_tensor * cur,
        ggml_tensor * weight,
        ggml_tensor * dynamic,
        ggml_tensor * state,
        ggml_tensor * history,
        llm_graph_input_rs * inp,
        int64_t offset) {
    (void) inp;

    const int64_t n_conv       = hparams.n_shortconv_l_cache;
    const int64_t n_channels   = cur->ne[0];
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;

    const size_t sz = ggml_element_size(history);

    ggml_tensor * past = ggml_view_3d(ctx0, history, n_conv - 1, n_channels, n_seqs,
            (n_conv - 1)*sz, history->nb[1], offset*(n_conv - 1)*sz);

    ggml_tensor * x = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, cur, n_channels, n_seq_tokens, n_seqs));
    x = ggml_concat(ctx0, past, x, 0); // {n_conv - 1 + n_seq_tokens, n_channels, n_seqs}

    // write the last n_conv - 1 time columns back into the cache
    {
        const size_t cell_offs = mctx_recr->get_head()*state->nb[1] + offset*(n_conv - 1)*sz;

        ggml_tensor * new_state = ggml_view_3d(ctx0, x, n_conv - 1, n_channels, n_seqs,
                x->nb[1], x->nb[2], (x->ne[0] - (n_conv - 1))*x->nb[0]);
        ggml_tensor * state_dst = ggml_view_3d(ctx0, state, n_conv - 1, n_channels, n_seqs,
                (n_conv - 1)*sz, state->nb[1], cell_offs);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state, state_dst));
    }

    ggml_tensor * out = ggml_ssm_conv(ctx0, x, weight);
    out = ggml_reshape_2d(ctx0, out, n_channels, n_tokens);

    if (dynamic) {
        const int64_t n_heads = dynamic->ne[0]/n_conv;

        dynamic = ggml_reshape_3d(ctx0, dynamic, n_conv, n_heads, n_tokens);

        for (int64_t lag = 0; lag < n_conv; ++lag) {
            ggml_tensor * tap    = ggml_view_3d(ctx0, dynamic, 1, n_heads, n_tokens, dynamic->nb[1], dynamic->nb[2], lag*dynamic->nb[0]);
            ggml_tensor * window = ggml_view_3d(ctx0, x, n_seq_tokens, n_channels, n_seqs, x->nb[1], x->nb[2], (n_conv - 1 - lag)*x->nb[0]);

            window = ggml_cont(ctx0, ggml_transpose(ctx0, window));
            window = ggml_reshape_3d(ctx0, window, n_channels/n_heads, n_heads, n_tokens);

            ggml_tensor * term = ggml_reshape_2d(ctx0, ggml_mul(ctx0, window, tap), n_channels, n_tokens);

            out = ggml_add(ctx0, out, term);
        }
    }

    return ggml_scale(ctx0, ggml_add(ctx0, cur, out), 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1));
}

// mix a cross-pass message into a looped layer input: (1 - forget)*cur + gain*message, both gated on cur and message
ggml_tensor * llama_model_inkling2::graph::control(ggml_tensor * cur, ggml_tensor * message, const loop_layer & loop, int ctrl) {
    ggml_tensor * gate = ggml_concat(ctx0, ggml_rms_norm(ctx0, cur, 1e-6f), ggml_rms_norm(ctx0, message, 1e-6f), 0);
    gate = build_lora_mm(loop.ctrl_down[ctrl], gate);

    ggml_tensor * gain   = ggml_tanh(ctx0, build_lora_mm(loop.ctrl_gain[ctrl],   gate));
    ggml_tensor * forget = ggml_tanh(ctx0, build_lora_mm(loop.ctrl_forget[ctrl], gate));

    return ggml_add(ctx0, ggml_sub(ctx0, cur, ggml_mul(ctx0, forget, cur)), ggml_mul(ctx0, gain, message));
}

ggml_tensor * llama_model_inkling2::graph::build_inputs() {
    inp_hybrid = build_inp_mem_hybrid_iswa();
    attn       = inp_hybrid->get_attn();
    recr       = inp_hybrid->get_recr();

    auto inp_own = std::make_unique<llm_graph_input_inkling2>(hparams, mctx_hyb);

    const auto * mctx_attn = mctx_hyb->get_attn();

    const int64_t n_kv_base = mctx_attn->get_base()->get_n_kv();
    const int64_t n_kv_swa  = mctx_attn->get_swa()->get_n_kv();

    // the banded kernel walks the KV by position, so it needs one contiguous run per sequence
    n_kv_flash_base = cparams.flash_attn ? mctx_attn->get_base()->get_n_kv_pos_contiguous() : 0;
    n_kv_flash_swa  = cparams.flash_attn ? mctx_attn->get_swa ()->get_n_kv_pos_contiguous() : 0;

    if (getenv("LLAMA_INKLING2_KV_DEBUG") != nullptr) {
        static int n_logged = 0;
        if (n_logged++ < 8) {
            LLAMA_LOG_WARN("%s: n_kv base %lld swa %lld | flash base %u swa %u | n_tokens %d\n", __func__,
                    (long long) n_kv_base, (long long) n_kv_swa, n_kv_flash_base, n_kv_flash_swa, (int) n_tokens);
        }
    }

    const auto banded_cache_type_supported = [](ggml_type type) {
        return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
    };

    // what the CUDA flash-attention kernels accept for K/V (see ggml_cuda_fattn_kv_type_supported)
    const auto flash_cache_type_supported = [](ggml_type type) {
        switch (type) {
            case GGML_TYPE_F32:
            case GGML_TYPE_F16:
            case GGML_TYPE_BF16:
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_Q5_1:
            case GGML_TYPE_Q8_0:
                return true;
            default:
                return false;
        }
    };

    use_banded.assign(n_layer, 0);
    use_flash.assign(n_layer, 0);
    flash_any = false;
    banded_any = false;
    bool needs_rel_idx_local  = false;
    bool needs_rel_idx_global = false;

    // the banded kernel is a win only where its MMA variant runs (Turing and up): on Volta the f32 kernel
    // ignores the sink slot and is slower than the dense path, so it stays opt-in
    const char * e_banded = getenv("LLAMA_INKLING2_BANDED_FA");
    const bool   banded_on = e_banded != nullptr && atoi(e_banded) != 0;

    // the mask-folded flash path: one additive mask per head, no materialised score matrix. It wins only when the
    // dense path's n_kv x n_tokens score matrix gets large; at short contexts it costs decode throughput, so it
    // switches on with the cache. LLAMA_INKLING2_MASK_FA: unset = by size, 0 = off, 1 = always on
    const char * e_flash = getenv("LLAMA_INKLING2_MASK_FA");
    const int    flash_sel = e_flash != nullptr ? atoi(e_flash) : -1;
    const uint32_t n_kv_ctx = mctx_attn->get_base()->get_n_kv();

    for (int il = 0; il < n_layer; ++il) {
        const bool      is_swa  = hparams.is_swa(il);
        const auto    * cache   = is_swa ? mctx_attn->get_swa() : mctx_attn->get_base();
        const uint32_t n_flash  = is_swa ? n_kv_flash_swa : n_kv_flash_base;
        const int64_t  head_dim = hparams.n_embd_head_k(il);

        // the mask is [n_kv, n_tokens, 1, n_stream]; the fold needs one stream to line up with the gathered bias
        const int64_t n_stream = (is_swa ? attn->get_kq_mask_swa() : attn->get_kq_mask())->ne[3];

        // a quantized V cache cannot go through the dense path: it transposes V (block-quantized), so it forces flash
        const bool cache_quant = ggml_is_quantized(cache->type_k()) || ggml_is_quantized(cache->type_v());
        const bool want_flash  = flash_sel == 1 || (flash_sel < 0 && (n_kv_ctx > 16384 || cache_quant));

        const bool ok_flash = want_flash && cparams.flash_attn && n_flash > 0 && n_stream == 1 &&
            (head_dim == 64 || head_dim == 128) &&
            hparams.n_embd_head_v(il) == head_dim &&
            hparams.n_head(il) % hparams.n_head_kv(il) == 0 &&
            flash_cache_type_supported(cache->type_k()) &&
            flash_cache_type_supported(cache->type_v());

        if (cache_quant && !ok_flash && cache->get_n_kv() > 32768) {
            // the dense fallback dequantizes V to f32, which is only affordable for a small cache
            throw std::runtime_error("inkling2: a quantized KV cache needs flash attention above 32K context "
                                     "(--flash-attn on and LLAMA_INKLING2_MASK_FA not 0)");
        }

        const bool ok_banded = banded_on && is_swa && cparams.flash_attn && n_flash > 0 &&
            (head_dim == 64 || head_dim == 128) &&
            hparams.n_embd_head_v(il) == head_dim &&
            hparams.n_head(il) % hparams.n_head_kv(il) == 0 &&
            banded_cache_type_supported(cache->type_k()) &&
            banded_cache_type_supported(cache->type_v()) &&
            // the bias table must carry exactly one row per distance the kernel can address
            model.layers[il].attn_rel_bias->ne[1] == (int64_t) (is_swa ? hparams.n_swa : hparams.n_relative_extent);

        use_flash[il]  = ok_flash;
        flash_any     |= ok_flash;
        use_banded[il] = !ok_flash && ok_banded;
        banded_any    |= use_banded[il];

        if (!use_banded[il]) {
            // the dense path and the mask fold both gather the bias by distance; only the banded kernel indexes
            // the table itself
            if (is_swa) {
                needs_rel_idx_local = true;
            } else {
                needs_rel_idx_global = true;
            }
        }
    }

    // the flash path gathers and slices over the occupied cells only (n_kv_flash); the dense path uses the full
    // cache, so the two need different index extents. All layers must agree.
    const bool all_flash = std::all_of(use_flash.begin(), use_flash.end(), [](uint8_t v) { return v != 0; });
    const int64_t n_rel_base = all_flash && n_kv_flash_base > 0 ? (int64_t) n_kv_flash_base : n_kv_base;
    const int64_t n_rel_swa  = all_flash && n_kv_flash_swa  > 0 ? (int64_t) n_kv_flash_swa  : n_kv_swa;

    inp_own->all_flash       = all_flash;
    inp_own->flash_on        = cparams.flash_attn;
    inp_own->has_rel_idx     = needs_rel_idx_global;
    inp_own->has_rel_idx_swa = needs_rel_idx_local;

    if (needs_rel_idx_global) {
        inp_own->rel_idx = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_rel_base, n_tokens);
        ggml_set_input(inp_own->rel_idx);
        ggml_set_name(inp_own->rel_idx, "inkling2_rel_idx");
    }

    if (needs_rel_idx_local) {
        inp_own->rel_idx_swa = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_rel_swa, n_tokens);
        ggml_set_input(inp_own->rel_idx_swa);
        ggml_set_name(inp_own->rel_idx_swa, "inkling2_rel_idx_swa");
    }

    if (hparams.n_log_scale_floor > 0) {
        inp_own->tau = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, n_tokens);
        ggml_set_input(inp_own->tau);
        ggml_set_name(inp_own->tau, "inkling2_tau");
    }

    tau         = inp_own->tau;
    rel_idx     = inp_own->rel_idx;
    rel_idx_swa = inp_own->rel_idx_swa;

    res->add_input(std::move(inp_own));

    inp_out_ids = build_inp_out_ids();

    ggml_tensor * cur = build_inp_embd(model.tok_embd);

    // important: do not normalize raw embeddings input (i.e. encoded image embeddings)
    if (ubatch.token) {
        cur = build_norm(cur, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }

    return cur;
}

ggml_tensor * llama_model_inkling2::graph::build_layer(int il, int ip, ggml_tensor * cur, std::vector<ggml_tensor *> & blocks,
        ggml_tensor * messages, const loop_layer * loop) {
    GGML_ASSERT(!messages == !loop);

    const auto & layer = model.layers[il];

    const bool    is_swa       = hparams.is_swa(il);
    const int64_t n_head       = hparams.n_head(il);
    const int64_t n_head_kv    = hparams.n_head_kv(il);
    const int64_t n_embd_head  = hparams.n_embd_head_k(il);
    const int64_t n_embd_k_gqa = n_embd_head*n_head_kv;

    // the message of controller ctrl, [n_embd, n_tokens]
    auto message = [&](int ctrl) {
        return ggml_cont(ctx0, ggml_view_2d(ctx0, messages, n_embd, n_tokens, messages->nb[2], ctrl*messages->nb[1]));
    };

    ggml_tensor * state   = mctx_recr->get_r_l(il);
    ggml_tensor * history = build_rs(recr, state, hparams.n_embd_r(), ubatch.n_seqs);

    ggml_tensor * inpSA = cur;

    // attention inputs: SWA layers mix one, full-attention layers one each for Q, K and V
    ggml_tensor * inputs[3] = {cur, cur, cur};
    if (layer.attn_res_query) {
        ggml_tensor * mixed = mix(blocks, cur, layer.attn_res_query);
        for (int j = 0; j < 3; ++j) {
            inputs[j] = ggml_cont(ctx0, ggml_view_2d(ctx0, mixed, n_embd, n_tokens, mixed->nb[2], (is_swa ? 0 : j)*mixed->nb[1]));
        }
    }

    if (messages) {
        // the messages make the Q, K and V inputs of a SWA layer differ
        for (int j = 0; j < 3; ++j) {
            inputs[j] = control(inputs[j], message(LOOP_CTRL_Q + j), *loop, LOOP_CTRL_Q + j);
        }
    }

    if (is_swa && messages) {
        for (int j = 0; j < 3; ++j) {
            inputs[j] = build_norm(inputs[j], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        }
    } else if (is_swa) {
        inputs[0] = build_norm(inputs[0], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = inputs[2] = inputs[0];
    } else {
        inputs[0] = build_norm(inputs[0], layer.attn_q_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = build_norm(inputs[1], layer.attn_k_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[2] = build_norm(inputs[2], layer.attn_v_inp_norm, nullptr, LLM_NORM_RMS, il);
    }

    // self-attention
    {
        ggml_tensor * Qcur = build_lora_mm(layer.wq, inputs[0]);
        ggml_tensor * Kcur = convolve(build_lora_mm(layer.wk, inputs[1]), layer.attn_k_conv,
                is_swa ? nullptr : build_lora_mm(layer.attn_k_conv_proj, inputs[1]), state, history, recr, 0);
        ggml_tensor * Vcur = convolve(build_lora_mm(layer.wv, inputs[2]), layer.attn_v_conv,
                is_swa ? nullptr : build_lora_mm(layer.attn_v_conv_proj, inputs[2]), state, history, recr, n_embd_k_gqa);
        ggml_tensor * Rcur = build_lora_mm(layer.attn_rel, inputs[0]);

        Qcur = clip(ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens), layer.attn_q_clip, hparams.f_qk_clip);
        Kcur = clip(ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens), nullptr,           hparams.f_qk_clip);
        Vcur = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens), hparams.f_norm_rms_eps);
        Rcur = clip(ggml_reshape_3d(ctx0, Rcur, hparams.n_relative, n_head, n_tokens), layer.attn_rel_clip, hparams.f_relative_clip);

        if (!is_swa) {
            Qcur = ggml_mul(ctx0, Qcur, tau);
            Rcur = ggml_mul(ctx0, Rcur, tau);
        }

        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
        cb(Rcur, "Rcur", il);

        // the bias table: one row per distance, the kernel adds it unscaled after (q*k)*scale
        ggml_tensor * rel_logits = nullptr;

        // the sink logit t is per query: exp(s - t)/(1 + sum(exp(s - t))) = exp(s)/(exp(t) + sum(exp(s)))
        ggml_tensor * sinks = build_lora_mm(layer.attn_sink_proj, inputs[0]);

        // both paths keep a virtual key with logit 0 (the "+1" of the sink normalisation); the real sink is
        // folded into the bias, which is exact for the gathered path and needs the kernel's sink slot otherwise
        ggml_tensor * sinks_zero = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head), 0.0f);

        const bool use_fa_path = use_banded[il] || use_flash[il];

        // the flash path folds the bias into the mask, so q*k takes the 1/sqrt(d) and the bias stays raw.
        // scaling q here keeps the permuted operand a pure view (no copy per layer)
        if (use_flash[il]) {
            Qcur = ggml_scale(ctx0, Qcur, 1.0f/sqrtf(float(n_embd_head)));
        }

        if (use_fa_path) {
            rel_logits = ggml_mul_mat(ctx0, layer.attn_rel_bias, Rcur); // {extent, n_head, n_tokens}
            // the sink is per query: folded into the bias, and a virtual key with logit 0 supplies the "+1"
            rel_logits = ggml_sub(ctx0, rel_logits, ggml_reshape_3d(ctx0, sinks, 1, n_head, n_tokens));
        } else {
            // pad the small table, not the full projection: the extra row is the zero bias of a far cell
            rel_logits = ggml_mul_mat(ctx0, ggml_pad(ctx0, layer.attn_rel_bias, 0, 1, 0, 0), Rcur); // {extent + 1, ...}
        }
        cb(rel_logits, "inkling2_rel_logits", il);

        if (use_fa_path) {
            auto * k_rot = is_swa ? attn->self_k_rot_swa : attn->self_k_rot;
            auto * v_rot = is_swa ? attn->self_v_rot_swa : attn->self_v_rot;

            if (k_rot) {
                Qcur = llama_mul_mat_hadamard(ctx0, Qcur, k_rot);
                Kcur = llama_mul_mat_hadamard(ctx0, Kcur, k_rot);
            }
            if (v_rot) {
                Vcur = llama_mul_mat_hadamard(ctx0, Vcur, v_rot);
            }

            ggml_build_forward_expand(gf, Qcur);
            ggml_build_forward_expand(gf, Kcur);
            ggml_build_forward_expand(gf, Vcur);

            const auto * cache  = is_swa ? attn->mctx->get_swa() : attn->mctx->get_base();
            const auto & k_idxs = is_swa ? attn->get_k_idxs_swa() : attn->get_k_idxs();
            const auto & v_idxs = is_swa ? attn->get_v_idxs_swa() : attn->get_v_idxs();

            ggml_build_forward_expand(gf, cache->cpy_k(ctx0, Kcur, k_idxs, il));
            ggml_build_forward_expand(gf, cache->cpy_v(ctx0, Vcur, v_idxs, il));

            const int64_t n_stream = (is_swa ? attn->get_kq_mask_swa() : attn->get_kq_mask())->ne[3];
            GGML_ASSERT(n_tokens % n_stream == 0);

            ggml_tensor * q_fa = ggml_view_4d(ctx0, Qcur,                    Qcur->ne[0], Qcur->ne[1], Qcur->ne[2]/n_stream, n_stream,
                    Qcur->nb[1], Qcur->nb[2], Qcur->nb[3]/n_stream, 0);
            ggml_tensor * k_fa = cache->get_k(ctx0, il);
            ggml_tensor * v_fa = cache->get_v(ctx0, il);

            // the fold's index table is sized at build time and the mask/K/V slices must match it, or a reserve graph
            // and a runtime graph would disagree. The banded path instead slices to the occupied run.
            ggml_tensor * rel_idx_use = is_swa ? rel_idx_swa : rel_idx;
            const int64_t n_kv_flash = (use_flash[il] && rel_idx_use != nullptr) ? rel_idx_use->ne[0]
                                    : is_swa ? n_kv_flash_swa : n_kv_flash_base;
            GGML_ASSERT(n_stream == 1 && n_kv_flash <= k_fa->ne[2]);

            k_fa = ggml_view_4d(ctx0, k_fa,
                    k_fa->ne[0], k_fa->ne[1], n_kv_flash, k_fa->ne[3],
                    k_fa->nb[1], k_fa->nb[2], k_fa->nb[3], 0);

            const bool v_trans = v_fa->nb[1] > v_fa->nb[2];
            if (v_trans) {
                GGML_ASSERT(n_kv_flash <= v_fa->ne[0]);
                v_fa = ggml_view_4d(ctx0, v_fa,
                        n_kv_flash, v_fa->ne[1], v_fa->ne[2], v_fa->ne[3],
                        v_fa->nb[1], v_fa->nb[2], v_fa->nb[3], 0);
            } else {
                GGML_ASSERT(n_kv_flash <= v_fa->ne[2]);
                v_fa = ggml_view_4d(ctx0, v_fa,
                        v_fa->ne[0], v_fa->ne[1], n_kv_flash, v_fa->ne[3],
                        v_fa->nb[1], v_fa->nb[2], v_fa->nb[3], 0);
            }

            q_fa = ggml_permute(ctx0, q_fa, 0, 2, 1, 3);
            k_fa = ggml_permute(ctx0, k_fa, 0, 2, 1, 3);
            v_fa = ggml_permute(ctx0, v_fa, 0, 2, 1, 3);

            if (v_trans) {
                v_fa = ggml_transpose(ctx0, v_fa);
            }
            if (k_fa->type == GGML_TYPE_F32) {
                k_fa = ggml_cast(ctx0, k_fa, GGML_TYPE_F16);
            }
            if (v_fa->type == GGML_TYPE_F32) {
                v_fa = ggml_cast(ctx0, v_fa, GGML_TYPE_F16);
            }

            const int64_t rel_extent = layer.attn_rel_bias->ne[1];

            ggml_tensor * rel_fa = ggml_reshape_4d(ctx0, rel_logits,
                    rel_extent, n_head, n_tokens/n_stream, n_stream);

            ggml_tensor * mask = is_swa ? attn->get_kq_mask_swa() : attn->get_kq_mask();
            mask = ggml_cont(ctx0, ggml_view_4d(ctx0, mask,
                    n_kv_flash, mask->ne[1], mask->ne[2], mask->ne[3],
                    mask->nb[1], mask->nb[2], mask->nb[3], 0));

            ggml_tensor * mask_f16 = mask->type == GGML_TYPE_F16 ? mask
                                                                : ggml_cont(ctx0, ggml_cast(ctx0, mask, GGML_TYPE_F16));

            // fold the gathered relative bias into the mask: flash attention then has one additive mask per
            // head and never materialises the n_kv x n_tokens score matrix
            ggml_tensor * mask_fold = nullptr;
            if (use_flash[il]) {
                ggml_tensor * idx = rel_idx_use;
                const int64_t n_kv_g = idx->ne[0];

                // gather in f16: the folded mask is n_kv x n_tokens x n_head, so a f32 intermediate doubles the peak
                ggml_tensor * table = ggml_pad(ctx0, rel_logits, 1, 0, 0, 0); // zero row at index E
                table = ggml_cont(ctx0, ggml_permute(ctx0, table, 1, 0, 2, 3)); // {n_head, E + 1, n_tokens}
                table = ggml_cont(ctx0, ggml_cast(ctx0, table, GGML_TYPE_F16));

                ggml_tensor * table_2d = ggml_reshape_2d(ctx0, table, n_head, (rel_extent + 1)*n_tokens);
                ggml_tensor * idx_1d   = ggml_reshape_1d(ctx0, idx, n_kv_g*n_tokens);

                ggml_tensor * kq_b = ggml_get_rows_as(ctx0, table_2d, idx_1d, GGML_TYPE_F16); // {n_head, n_kv*n_tokens}
                kq_b = ggml_reshape_3d(ctx0, kq_b, n_head, n_kv_g, n_tokens);
                kq_b = ggml_permute(ctx0, kq_b, 2, 0, 1, 3);  // {n_kv, n_tokens, n_head, 1}
                kq_b = ggml_cont(ctx0, kq_b);

                ggml_tensor * base = ggml_reshape_4d(ctx0, ggml_cont(ctx0, mask_f16), n_kv_g, n_tokens, 1, 1);

                mask_fold = ggml_add(ctx0, kq_b, base); // broadcast over the head axis
                mask_fold = ggml_cont(ctx0, mask_fold);
                cb(mask_fold, "inkling2_kq_mask_rel", il);
            } else if (mask->type != GGML_TYPE_F16) {
                mask = ggml_cont(ctx0, ggml_cast(ctx0, mask, GGML_TYPE_F16));
            }

            ggml_tensor * attn_out = nullptr;
            if (use_flash[il]) {
                // like upstream: q*k carries 1/sqrt(d), the relative bias is added raw; a zero-logit virtual key
                // supplies the "+1" of the sink normalisation (the per-query sink is already in the mask).
                // q was scaled before the view, so this operand is a pure view
                attn_out = ggml_flash_attn_ext(ctx0, q_fa, k_fa, v_fa, mask_fold, 1.0f, 0.0f, 0.0f);
                ggml_flash_attn_ext_add_sinks(attn_out, sinks_zero);
                ggml_prec_set_acc(attn_out, GGML_PREC_F32);
                res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN, attn_out, il});
            } else {
                attn_out = ggml_flash_attn_ext_banded(ctx0, q_fa, k_fa, v_fa, mask, rel_fa,
                        1.0f/sqrtf(float(n_embd_head)), rel_extent);
                ggml_flash_attn_ext_add_sinks(attn_out, sinks_zero);
                ggml_prec_set_acc(attn_out, GGML_PREC_F32);
                res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN, attn_out, il});
            }
            cur = attn_out;

            // [D, n_head, n_tokens, n_batch] -> [D*n_head, n_tokens*n_batch]
            cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);
            ggml_build_forward_expand(gf, cur);
            cb(cur, "kqv_out", il);

            if (v_rot) {
                cur = llama_mul_mat_hadamard(ctx0, cur, v_rot);
            }
        } else {
            // the padded table is indexed flat: token i owns rows [i*(E + 1), (i + 1)*(E + 1))
            ggml_tensor * table = ggml_sub(ctx0, rel_logits, ggml_reshape_3d(ctx0, sinks, 1, n_head, n_tokens));
            table = ggml_cont(ctx0, ggml_permute(ctx0, table, 1, 0, 2, 3)); // {n_head, E + 1, n_tokens}

            ggml_tensor * idx = is_swa ? rel_idx_swa : rel_idx;
            GGML_ASSERT(idx != nullptr);
            const int64_t n_kv = idx->ne[0];

            ggml_tensor * table_2d = ggml_reshape_2d(ctx0, table, n_head, (hparams.n_relative_extent + 1)*n_tokens);
            ggml_tensor * idx_1d   = ggml_reshape_1d(ctx0, idx, n_kv*n_tokens);

            ggml_tensor * kq_b = ggml_get_rows(ctx0, table_2d, idx_1d); // {n_head, n_kv*n_tokens}
            kq_b = ggml_reshape_3d(ctx0, kq_b, n_head, n_kv, n_tokens);
            kq_b = ggml_cont(ctx0, ggml_permute(ctx0, kq_b, 2, 0, 1, 3)); // {n_kv, n_tokens, n_head}
            cb(kq_b, "inkling2_kq_b", il);

            const int64_t n_stream = (is_swa ? attn->get_kq_mask_swa() : attn->get_kq_mask())->ne[3];
            GGML_ASSERT(n_tokens % n_stream == 0);

            // streamed kq is [n_kv, n_tokens/n_stream, n_head, n_stream], tokens stream-major: view kq_b to match
            if (n_stream > 1) {
                kq_b = ggml_view_4d(ctx0, kq_b, n_kv, n_tokens/n_stream, n_head, n_stream,
                        kq_b->nb[1],
                        kq_b->nb[2],
                        (n_tokens/n_stream)*kq_b->nb[1],
                        0);
            }

            // soft_max_ext scales kq + kq_b jointly, so the query carries 1/sqrt(d) and the bias stays unscaled
            Qcur = ggml_scale(ctx0, ggml_cont(ctx0, Qcur), 1.0f/sqrtf(float(n_embd_head)));

            cur = build_attn(attn,
                    nullptr, nullptr, nullptr,
                    Qcur, Kcur, Vcur, kq_b, sinks_zero, nullptr, 1.0f, il);
        }

        cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, build_lora_mm(layer.wqkv_gate, inputs[0])));
        cur = convolve(build_lora_mm(layer.wo, cur), layer.attn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa);
        cb(cur, "attn_out", il);
    }

    // the first layer of each block starts a new residual stream, the earlier one joins the mixed blocks
    if (ip % hparams.attn_res_block_size == 0) {
        blocks.push_back(inpSA);
    } else {
        cur = ggml_add(ctx0, inpSA, cur);
    }

    ggml_tensor * ffn_inp = cur;
    cb(ffn_inp, "ffn_inp", il);

    // MoE
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, layer.ffn_res_query), n_embd, n_tokens);
    if (messages) {
        cur = control(cur, message(LOOP_CTRL_FFN), *loop, LOOP_CTRL_FFN);
    }
    cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);

    cur = build_moe_ffn(cur,
            layer.ffn_gate_inp,
            nullptr,
            nullptr,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            hparams.n_expert,
            hparams.n_expert_used(il),
            LLM_FFN_SITU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
            il,
            nullptr,
            layer.ffn_gate_up_exps,
            layer.ffn_up_exps_s,
            nullptr,
            layer.ffn_down_exps_s,
            nullptr);

    cur = convolve(cur, layer.ffn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa + n_embd);
    cb(cur, "ffn_out", il);

    cur = ggml_add(ctx0, ffn_inp, cur);
    cb(cur, "l_out", il);

    return cur;
}

void llama_model_inkling2::graph::build_output(ggml_tensor * cur, const std::vector<ggml_tensor *> & blocks) {
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, model.output_res_query), n_embd, n_tokens);
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    res->t_layer_inp[n_layer] = cur;

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);

    if (hparams.f_final_logit_softcapping != 0.0f) {
        const float cap = hparams.f_final_logit_softcapping;

        cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/cap)), cap);
    }

    // drop the padded vocabulary
    cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, hparams.n_vocab_unpadded, cur->ne[1], cur->nb[1], 0));

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

llama_model_inkling2::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params), model(model) {
    const auto * hyb = static_cast<const llama_memory_hybrid_iswa_context *>(mctx);
    mctx_hyb  = hyb;
    mctx_recr = hyb->get_recr();

    ggml_tensor * cur = build_inputs();

    std::vector<ggml_tensor *> blocks;
    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = cur;
        cur = build_layer(il, il, cur, blocks);
    }

    build_output(cur, blocks);
}

llama_model_inkling2::graph::graph(const llama_model & model, const llm_graph_params & params, no_build) :
    llm_graph_context(params), model(model) {
    const auto * hyb = static_cast<const llama_memory_hybrid_iswa_context *>(mctx);
    mctx_hyb  = hyb;
    mctx_recr = hyb->get_recr();
}

// ---------------------------------------------------------------------------
// inkling2_loop: the cache slots past the stored layers repeat the core
// [core_start, core_end) once per extra pass; each slot keeps its own KV and
// conv state, the weights are shared.
// ---------------------------------------------------------------------------

int llama_model_inkling2_loop::layer_phys(int il) const {
    return il < n_phys ? il : core_start + (il - n_phys) % (core_end - core_start);
}

void llama_model_inkling2_loop::load_arch_hparams(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_hparams(ml);

    ml.get_key(LLM_KV_LOOP_START,     core_start);
    ml.get_key(LLM_KV_LOOP_END,       core_end);
    ml.get_key(LLM_KV_LOOP_COUNT,     n_passes);
    ml.get_key(LLM_KV_LOOP_GATE_RANK, gate_rank);
    ml.get_key(LLM_KV_LOOP_VARYING,   varying, false);

    n_phys = hparams.n_layer();
    const uint32_t block = hparams.attn_res_block_size;
    // a fixed loop needs at least 2 passes, a variable loop at least 1
    if (n_passes < (varying ? 1u : 2u) || !gate_rank || !core_start || core_start >= core_end || core_end > (uint32_t) n_phys ||
        core_start % block || core_end % block || hparams.n_layer_nextn) {
        throw std::runtime_error(format("inkling2_loop: invalid loop core [%u, %u) with block size %u, %u passes or gate rank %u for %d layers",
                core_start, core_end, block, n_passes, gate_rank, n_phys));
    }
    const size_t n_slot = n_phys + (size_t) (n_passes - 1)*(core_end - core_start);
    if (n_slot > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("inkling2_loop: %zu cache slots exceed the maximum of %d", n_slot, LLAMA_MAX_LAYERS));
    }

    // expand to the cache slots before load_tensors() allocates the layers and the memory
    hparams.n_layer_all = n_slot;
    for (int il = n_phys; il < (int) n_slot; ++il) {
        const int p = layer_phys(il);
        hparams.n_head_arr[il]        = hparams.n_head_arr[p];
        hparams.n_head_kv_arr[il]     = hparams.n_head_kv_arr[p];
        hparams.n_ff_arr[il]          = hparams.n_ff_arr[p];
        hparams.n_ff_exp_arr[il]      = hparams.n_ff_exp_arr[p];
        hparams.n_expert_used_arr[il] = hparams.n_expert_used_arr[p];
        hparams.is_swa_impl[il]       = hparams.is_swa_impl[p];
        hparams.is_recr_impl[il]      = hparams.is_recr_impl[p];
    }
}

void llama_model_inkling2_loop::load_arch_tensors(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_tensors(ml);

    const int64_t n_embd = hparams.n_embd;
    const int64_t rank   = gate_rank;
    const llm_tensor down[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_DOWN,   LLM_TENSOR_LOOP_K_CTRL_DOWN,   LLM_TENSOR_LOOP_V_CTRL_DOWN,   LLM_TENSOR_LOOP_FFN_CTRL_DOWN   };
    const llm_tensor gain[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_GAIN,   LLM_TENSOR_LOOP_K_CTRL_GAIN,   LLM_TENSOR_LOOP_V_CTRL_GAIN,   LLM_TENSOR_LOOP_FFN_CTRL_GAIN   };
    const llm_tensor forget[LOOP_CTRL_COUNT] = { LLM_TENSOR_LOOP_Q_CTRL_FORGET, LLM_TENSOR_LOOP_K_CTRL_FORGET, LLM_TENSOR_LOOP_V_CTRL_FORGET, LLM_TENSOR_LOOP_FFN_CTRL_FORGET };

    loop_layers.resize(core_end - core_start);
    for (uint32_t il = core_start; il < core_end; ++il) {
        auto & l = loop_layers[il - core_start];
        // the q, k, v and ffn message queries
        l.msg_query = create_tensor(tn(LLM_TENSOR_LOOP_MSG_QUERY, "weight", il), {n_embd, LOOP_CTRL_COUNT}, 0);
        for (int c = 0; c < LOOP_CTRL_COUNT; ++c) {
            l.ctrl_down[c]   = create_tensor(tn(down[c],   "weight", il), {2*n_embd, rank}, 0);
            l.ctrl_gain[c]   = create_tensor(tn(gain[c],   "weight", il), {rank, n_embd}, 0);
            l.ctrl_forget[c] = create_tensor(tn(forget[c], "weight", il), {rank, n_embd}, 0);
        }
    }

    // share the physical weights, each cache slot keeps its own KV and conv state
    for (int il = n_phys; il < (int) hparams.n_layer(); ++il) {
        layers[il] = layers[layer_phys(il)];
    }
}

std::unique_ptr<llm_graph_context> llama_model_inkling2_loop::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

llama_model_inkling2_loop::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llama_model_inkling2::graph(model, params, no_build{}) {
    const auto & m = static_cast<const llama_model_inkling2_loop &>(model);
    const int start = m.core_start;
    const int end   = m.core_end;

    auto * cur = build_inputs();
    std::vector<ggml_tensor *> blocks;
    int visit = 0;
    for (int il = 0; il < start; ++il) {
        res->t_layer_inp[visit++] = cur;
        cur = build_layer(il, il, cur, blocks);
    }

    // every pass starts from the prelude output
    auto * prelude = cur;
    const auto prelude_blocks = blocks;
    for (uint32_t pass = 0; pass < m.n_passes; ++pass) {
        // the bank of the previous pass: its blocks after the first core block, and its output
        std::vector<ggml_tensor *> bank;
        ggml_tensor * bank_out = nullptr;
        if (pass > 0) {
            bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }
        for (int ip = start; ip < end; ++ip) {
            const int il = pass == 0 ? ip : m.n_phys + (pass - 1)*(end - start) + (ip - start);
            res->t_layer_inp[visit++] = cur;
            if (pass == 0) {
                cur = build_layer(il, ip, cur, blocks);
                continue;
            }
            const auto & loop = m.loop_layers[ip - start];
            cur = build_layer(il, ip, cur, blocks, mix(bank, bank_out, loop.msg_query), &loop);
        }
    }

    for (int il = end; il < m.n_phys; ++il) {
        res->t_layer_inp[visit++] = cur;
        cur = build_layer(il, il, cur, blocks);
    }
    build_output(cur, blocks);
}
