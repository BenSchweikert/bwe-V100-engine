#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"

#include <cstdint>
#include <map>

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// Set whether the context outputs nextn embeddings or not
// If masked == true,  output the embeddings only for the tokens with batch.logits != 0
// If masked == false, output the embeddings for all tokens in the batch regardless of batch.logits
LLAMA_API void llama_set_embeddings_nextn(struct llama_context * ctx, bool value, bool masked);

// Select which appended NextN block the DECODER_MTP graph runs (offset past
// the trunk: il = n_layer() + offset). Used by the speculative NextN driver to
// chain multiple trained NextN heads. Default 0 (first head).
LLAMA_API void llama_set_nextn_layer_offset(struct llama_context * ctx, int32_t offset);

// mirrors:
// LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_nextn(struct llama_context * ctx);

// LLAMA_API float * llama_get_embeddings_ith(struct llama_context * ctx, int32_t i);
LLAMA_API float * llama_get_embeddings_nextn_ith(struct llama_context * ctx, int32_t i);

// [PR33695] which input a layer captures for a draft: none, the hyper-connection stream mean
// (every earlier DFlash target), or the attention-mix input (Qwen4-35B-A3B DFlash2 only)
enum llama_layer_input : uint8_t {
    LLAMA_LAYER_INPUT_NONE = 0,
    LLAMA_LAYER_INPUT_DEFAULT,
    LLAMA_LAYER_INPUT_ATTN_MIX,
};

// [PR33695] DFlash generation of a draft model, read from its own metadata
enum llama_dflash_variant : uint8_t {
    LLAMA_DFLASH_VARIANT_DFLASH  = 0,
    LLAMA_DFLASH_VARIANT_DFLASH2,
};

// Set whether the context outputs the input embeddings of a specific layer
LLAMA_API void llama_set_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid, bool value);

// [PR33695] the same, choosing the capture kind the draft was trained on
LLAMA_API void llama_set_embeddings_layer_inp_for_draft(struct llama_context * ctx, uint32_t lid, enum llama_dflash_variant variant);

// mirrors:
// LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid);

// [TAG_DFLASH2_FEAT_DEV] a target keeps the enabled layer inputs of a decode that is one ubatch of at most n_rows_max
// tokens on the device instead of copying them to the host (0 = never); llama_get_embeddings_layer_inp_dev_rows gives the last
// decode's row count held so (0: they went to the host, read them with llama_get_embeddings_layer_inp)
LLAMA_API void    llama_set_embeddings_layer_inp_dev     (struct llama_context * ctx, int32_t n_rows_max);
LLAMA_API int32_t llama_get_embeddings_layer_inp_dev_rows(struct llama_context * ctx);
// ... and a DFlash2 draft's next embd decodes take their features from its ctx_other's device-held layer inputs (the batch's embd
// rows are then not read) while this is set
LLAMA_API void    llama_set_inject_dev(struct llama_context * ctx, bool value);
// ... which of the target's device-held rows those decodes take, in order, one per embd row (n = 0: all of them, the batch is
// the whole decode); set on the target
LLAMA_API void    llama_set_embeddings_layer_inp_dev_select(struct llama_context * ctx, const int32_t * rows, int32_t n);

LLAMA_API llama_context * llama_get_ctx_other(struct llama_context * ctx);

//
// RidgeFill: approximate prefill of long prompts
// the filled tokens run the layers [0, split) only, the K/V of the later layers are predicted by a linear map
//

struct llama_ridgefill;

// load a projector (GGUF, see convert_ridgefill_to_gguf.py) for the model, returns nullptr on error
LLAMA_API struct llama_ridgefill * llama_ridgefill_init(const struct llama_model * model, const char * path);
// Keep maps/corrections in host RAM; alpha zero only. The server/scorer layer-major sweep stages two maps per layer device.
LLAMA_API struct llama_ridgefill * llama_ridgefill_init_streamed(const struct llama_model * model, const char * path);
LLAMA_API bool llama_ridgefill_is_streamed(const struct llama_ridgefill * rf);
LLAMA_API void                     llama_ridgefill_free(struct llama_ridgefill * rf);
LLAMA_API int32_t                  llama_ridgefill_split(const struct llama_ridgefill * rf);

// attach a projector to the context (nullptr to detach), it must outlive the context. Reserves the compute buffers of
// every RidgeFill graph (fill, sweep parts, S1 probe, vtail) at once, so a request never re-allocates them: returns 0,
// or < 0 if they do not fit (refused by name in the log; the projector is then not attached)
LLAMA_API int32_t llama_set_ridgefill(struct llama_context * ctx, const struct llama_ridgefill * rf);

// from now on, the tokens of seq_id at positions < p_end are filled (p_end <= 0: none)
// a filled token cannot be an output, llama_decode() returns -1 for such a batch
// the two-sweep prefill (quality+qattn, RF27-INTERFACE.md §3): the next decodes of seq_id run one part of the model.
//   LOWER: layers [0, split) of every row (stock lower caches, no output head, no row may be an output); h_S of the
//          row at position p is written to row p of h_buf; optionally the inputs of win_layers (< split) at positions
//          [win_begin, win_begin + win_n) to row (pos - win_begin) of win_bufs[i].
//   LATE:  a replay over positions already decoded (in LOWER): h_S from row p of h_buf, then for rows < p_end the fill
//          of the late layers (bulk or exact rows R, the correction on the ubatch holding p_end - 1), for rows >= p_end
//          the stock late layers and the output head. The lower layers' caches and the cache cells are untouched; the
//          late layers' recurrent states start from zero when the replay starts at the sequence's first position.
//   FULL:  the single pass (default).
// Buffers: 2-D ggml tensors [n_embd, n] (F32, F16 or BF16) in a backend buffer, owned by the caller until the
// decodes that use them have finished. One sweep sequence per batch; a LATE batch holds LATE rows of one sequence only.
// Returns 0, or < 0 refused (logged by name). Qwen3.5 (qwen35) only.
enum llama_ridgefill_part {
    LLAMA_RIDGEFILL_PART_FULL     = 0,
    LLAMA_RIDGEFILL_PART_LOWER    = 1,
    LLAMA_RIDGEFILL_PART_LATE     = 2,
    LLAMA_RIDGEFILL_PART_S1_FILL  = 3, // API v2: the late attention layers' K/V of the prefix [0, p_end) from the fill
    LLAMA_RIDGEFILL_PART_S1_PROBE = 4, // API v2: the window [s1_begin, s1_end) through the late layers; S1 mass
};

struct llama_ridgefill_part_params {
    enum llama_ridgefill_part part;
    struct ggml_tensor * h_buf;

    int32_t                     n_win_layers;
    const int32_t             * win_layers;
    struct ggml_tensor * const * win_bufs;
    llama_pos                   win_begin;
    int32_t                     win_n;

    llama_pos                   s1_begin; // S1_PROBE: the window [s1_begin, s1_end), API v2
    llama_pos                   s1_end;
};

LLAMA_API struct llama_ridgefill_part_params llama_ridgefill_part_default_params(void);

LLAMA_API int32_t llama_ridgefill_seq_set_part(struct llama_context * ctx, llama_seq_id seq_id,
        const struct llama_ridgefill_part_params * params);

// API version: 1 = everything before the S1 selector (implicit), 2 = S1_FILL / S1_PROBE, the S1 mass, vtail
// (RF27-INTERFACE.md "Addition 2026-10-21"). Callers check at build time and at run time.
#define LLAMA_RIDGEFILL_API_VERSION 2
LLAMA_API int32_t llama_ridgefill_api_version(void);

// the S1 window's attention mass of positions [0, p_end): summed over the late attention layers, all query heads and
// the window queries of softmax(q . k / sqrt(d)) over the visible cells (the prefix as S1_FILL filled it + the window
// rows, causal). Copies p_end values to out (room for n); returns p_end, < 0 if the probe of seq is not complete.
LLAMA_API int32_t llama_ridgefill_seq_get_s1_mass(struct llama_context * ctx, llama_seq_id seq_id, double * out, int32_t n);

// vtail for seq (default off, rows 512): the first tail ubatch of its LATE replay (starting at p_end) scales the cached
// V of the bulk prefix rows of every late attention layer by s_h = mean over tail rows [p_end, p_end + c_eff) of
// ||V_true|| / ||V_fill|| per KV head, c_eff = min(rows, N - p_end), before that layer's tail attention; exact rows keep
// their V. That ubatch must hold >= c_eff rows (else llama_decode refuses it); a single-pass tail with vtail on is
// refused. Per prompt: llama_ridgefill_seq_set resets vtail to off. Returns 0, < 0 refused (rows < 1).
LLAMA_API int32_t llama_ridgefill_seq_set_vtail(struct llama_context * ctx, llama_seq_id seq_id, bool enabled, int32_t rows);

// the scales applied: [n_late_attn_layers][n_head_kv] row-major into out (room for n); returns the count, < 0 if none yet
LLAMA_API int32_t llama_ridgefill_seq_get_vtail_scales(struct llama_context * ctx, llama_seq_id seq_id, float * out, int32_t n);

// recurrent rollback (n_rs_seq > 0): a filled ubatch never holds exact tokens, so the snapshots of a decode whose exact
// run is shorter than n_rs_seq + 1 cover only that run; roll back only into the tokens of the last exact ubatch (as
// stock, where older slots are caller-owned) - never into filled prompt rows
LLAMA_API void llama_ridgefill_seq_set(struct llama_context * ctx, llama_seq_id seq_id, llama_pos p_end);

// RF27 (qwen35): defaults from the projector GGUF (format 2; format-1 files report the built-in defaults)
LLAMA_API float        llama_ridgefill_alpha_default (const struct llama_ridgefill * rf);
LLAMA_API int32_t      llama_ridgefill_tail_default  (const struct llama_ridgefill * rf);
LLAMA_API int32_t      llama_ridgefill_tail_min      (const struct llama_ridgefill * rf);
LLAMA_API float        llama_ridgefill_share_default (const struct llama_ridgefill * rf);
LLAMA_API bool         llama_ridgefill_digits_default(const struct llama_ridgefill * rf);
LLAMA_API float        llama_ridgefill_qattn_default (const struct llama_ridgefill * rf);
LLAMA_API const char * llama_ridgefill_desc          (const struct llama_ridgefill * rf); // "name (authors; license; doi ...)"

// class + digit exact rows of a prompt (SPEC §4, per prompt; the oracle's class_rows + select.digits): of the rows
// [0, n_prefix) whose token has a finite class score, the round-half-even(share x matches) rarest, ties by lower
// position, united (digits) with the rows whose token text has an ASCII digit (added tokens excluded). Writes the
// sorted positions to out (room for n_prefix), returns their count, < 0 refused (format-1 projector, bad arguments).
LLAMA_API int32_t llama_ridgefill_select_rows(const struct llama_ridgefill * rf, const llama_token * tokens,
        int32_t n_prefix, float share, bool digits, llama_pos * out);

// the same, with the chat-template rules (CHAT-PLAN H1/H2; defaults: off): special_exact keeps the rows whose token
// is an added token exact (vocab attribute control, user-defined or unknown = HF tokenizer added_tokens_decoder, e.g.
// <|im_start|>, <|im_end|>, <think>); header_rows K keeps the K rows after each added token exact (positions i+1 ..
// i+K for an added token at i, within the prefix; independent of special_exact)
struct llama_ridgefill_select_params {
    float   share;         // class rows, [0, 1]
    bool    digits;        // digit rows
    bool    special_exact; // added-token rows
    int32_t header_rows;   // rows after each added token, >= 0
};

// share and digits from the projector, special_exact off, header_rows 0
LLAMA_API struct llama_ridgefill_select_params llama_ridgefill_select_default_params(const struct llama_ridgefill * rf);

LLAMA_API int32_t llama_ridgefill_select_rows_ext(const struct llama_ridgefill * rf, const llama_token * tokens,
        int32_t n_prefix, const struct llama_ridgefill_select_params * params, llama_pos * out);

// the token is an added token (the special_exact / header_rows rule)
LLAMA_API bool llama_ridgefill_token_is_special(const struct llama_ridgefill * rf, llama_token id);

// question window = the last turn (CHAT-PLAN H3): the start of the last occurrence of the token sequence `marker`
// (e.g. the tokens of "<|im_start|>user", tokenized with special parsing) in tokens[0, n), -1 if none. The window
// is then [start, window_end) capped to its last C rows by the caller (the sweep driver)
LLAMA_API int32_t llama_ridgefill_last_marker(const llama_token * tokens, int32_t n, const llama_token * marker, int32_t n_marker);

// the recurrent-state correction scale in [0, 1] (default: the projector's alpha_default); 0 ok, < 0 refused
LLAMA_API int32_t llama_ridgefill_set_alpha(struct llama_context * ctx, float alpha);

// the exact rows R of seq_id (sorted, unique, < p_end; n = 0: speed mode); call after llama_ridgefill_seq_set,
// which clears them. 0 ok, < 0 refused. llama_decode() refuses filled rows of a sequence with exact rows when alpha
// != 0 (the rho-scaled correction is not implemented) or with parallel sequences on a non-unified KV cache.
LLAMA_API int32_t llama_ridgefill_seq_set_rows(struct llama_context * ctx, llama_seq_id seq_id,
        const llama_pos * rows, int32_t n);

//
// model/context data extraction
//

LLAMA_API int32_t llama_model_dflash_selector_top_k(const struct llama_model * model);

// [PR33695] DFlash1 or DFlash2 (a draft with a selector top-k is DFlash2)
LLAMA_API enum llama_dflash_variant llama_model_dflash_variant(const struct llama_model * model);

// Inkling2 DSpark drafts: rank of the embedding-space Markov head (0 for every other draft)
LLAMA_API int32_t llama_model_dspark_context_rank(const struct llama_model * model);

// DSpine refinement tail candidate count (0 when the draft has no code bridge)
LLAMA_API int32_t llama_model_dspine_tail_top_k(const struct llama_model * model);

// every layer of the model attends through a sliding window (llama_model_n_swa)
LLAMA_API bool llama_model_all_swa(const struct llama_model * model);

// [TAG_DRAFT_VOCAB] give a draft model a row subset of its LM head: the rows ids[0..n) of output, copied to the head's
// own device, so its graphs compute logits over those tokens only (the draft's backend samplers map rows back to ids).
// Call before the draft context's first decode. Returns false, and changes nothing, if the head does not allow it.
LLAMA_API bool llama_model_set_head_subset(const struct llama_model * model, const llama_token * ids, int32_t n);

// [TAG_DRAFT_VOCAB] the same for a DFlash2 draft, which borrows the target's head: the rows ids[0..n) of head_model's
// output, or, when head_file is set, of the output.weight tensor in that GGUF file (e.g. the MTP draft's Q3_K head), on the draft's
// device and repacked by its routes. The draft's graph then computes its logits over those tokens only and maps its candidates back
// to token ids. Call before the draft context's first decode. Returns false, and changes nothing, if it cannot.
LLAMA_API bool llama_model_set_head_subset_dflash(const struct llama_model * model, const struct llama_model * head_model,
        const char * head_file, const llama_token * ids, int32_t n);

// returns pointer to the target-model layer indices
LLAMA_API const int32_t * llama_model_target_layer_ids  (const struct llama_model * model);
// returns the number of extracted layers from target model
LLAMA_API uint32_t        llama_model_target_layer_ids_n(const struct llama_model * model);

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

//
// [TAG_SPEC_PIPELINE] pipelined speculative decoding
//

// the output slot (0 or 1) the next decode writes, and the output getters read. a decode into one slot leaves the
// other slot's outputs (logits, backend sampling results, nextn rows) intact, so a batch can be read while the next
// one is in flight. reading a slot that is older than the latest decode waits only for that slot's decode
LLAMA_API void llama_pipe_select(struct llama_context * ctx, int32_t slot);

// reserve both output slots now (at load), for the most outputs a decode can have, so the first
// pipelined decodes do not pin and clear the n_batch-row buffers; the live slot is unchanged
LLAMA_API void llama_pipe_reserve(struct llama_context * ctx);

// with two-user scheduling engaged: reserve the live output slot and the prompt job's slot now (at load), each
// for the most outputs a decode can have, so a job's publish (it swaps its slot in) is not followed by a pinned-buffer
// growth at the next decode. returns false when the context cannot run jobs or LLAMA_TU_OUT_RESERVE=0 (nothing changes)
LLAMA_API bool llama_tu_out_reserve(struct llama_context * ctx);

// the effective LLAMA_TU_OUT_RESERVE and LLAMA_TU_INJ_DECODE, as the context reads them
LLAMA_API void llama_tu_switches(const struct llama_context * ctx, int32_t * out_reserve, int32_t * inj_decode);

// flags for the next decode: async submits it without waiting for the previous decode to finish (no graph-reuse or
// copy-slot synchronize); backup first copies the recurrent rollback snapshots of the previous decode aside, so that
// a later seq_rm can still roll back into it once this decode is discarded
LLAMA_API void llama_pipe_decode_flags(struct llama_context * ctx, bool async, bool backup);

// wait for every decode in flight
LLAMA_API void llama_pipe_drain(struct llama_context * ctx);

// the next decode (one ubatch) stops before its last GPU's half: that half and the outputs follow at
// llama_pipe_resume, or never with llama_pipe_abort (a chunk found wrong before its second half ran). nothing else
// may be decoded on the context in between
LLAMA_API void llama_pipe_hold_next(struct llama_context * ctx, bool hold);
LLAMA_API bool llama_pipe_resume   (struct llama_context * ctx);
LLAMA_API void llama_pipe_abort    (struct llama_context * ctx);

// [TAG_SPEC_PIPE_LOOSE] whether every row of the latest decode (one ubatch) depends only on its own
// prefix and the batch size, not on the other tokens of its batch: its graph did not gather the QSA union
// (LLAMA_QSA_UNION, qwen4exp-qsa-compact.h), the one place a verify row reads its batch's other tokens.
// with n_more > 0 the answer also covers every decode of the same shape while the cache view grows by up to
// n_more cells: true when the union is off, or when that view stays within the padded selection, the width below
// which the compact path, and so the union, never applies. a graph without QSA attention is independent
LLAMA_API bool llama_pipe_rows_independent(struct llama_context * ctx, int64_t n_more);

//
// [TAG_SPEC_REJECTION] rejection sampling for the MTP draft
//

// one uniform draw in [0, 1) from the random number generator of the chain's last sampler, when that is dist: the
// same generator, and the same kind of draw, its apply takes. false (u untouched) when the chain does not end in dist
LLAMA_API bool llama_sampler_chain_draw_uniform(struct llama_sampler * chain, double * u);

//
// the MTP draft's steps chained on the device
//

// whether this context can chain its draft steps in one graph: an MTP draft context of an architecture that builds the
// chain (qwen35), with flash attention and the draft vocabulary subset (llama_model_set_head_subset) and its embedding rows
LLAMA_API bool llama_mtp_chain_supported(const struct llama_context * ctx);

// the next decode chains n_steps draft steps (0: off) with k device candidates per step: its batch holds n_steps rows of
// each sequence at its next n_steps positions, row 0 with the token and hidden row to start from (the other rows' token
// and hidden row are not read). Every sequence of the batch needs its pick parameters (llama_mtp_chain_set_params). The
// setting holds for that one decode
LLAMA_API void llama_mtp_chain_set(struct llama_context * ctx, int32_t n_steps, int32_t k);

// a sequence's pick parameters for the chained steps: n_steps rows of GGML_DRAFT_PICK_NP floats (ggml-draft-pick.h)
LLAMA_API void llama_mtp_chain_set_params(struct llama_context * ctx, llama_seq_id seq_id, const float * prm, int32_t n);

// a sequence's pick at a step of the last chained decode (waits for it): GGML_DRAFT_PICK_HDR + 2*k ints
// (ggml-draft-pick.h), or nullptr. width: the ints of a pick
LLAMA_API const int32_t * llama_mtp_chain_get(struct llama_context * ctx, llama_seq_id seq_id, int32_t step, int32_t * width);

// (LLAMA_TU_DIAG) the recurrent rollback index that the first ubatch of seq_id after the last reset consumed (its
// s_copy source snapshot), or -1 if none ran since the reset; -1 without a recurrent memory
LLAMA_API void    llama_rs_idx_seen_reset(struct llama_context * ctx, llama_seq_id seq_id);
LLAMA_API int32_t llama_rs_idx_seen(const struct llama_context * ctx, llama_seq_id seq_id);
