/*
 * trnscrb ONNX Runtime bridge.
 *
 * C facade over the ONNX Runtime C API for the semantic-search embedding
 * backend (sentence-transformers ONNX export). The package build ships the
 * stub (onnx_shim.c, reports "not built"); the release build swaps in
 * onnx_shim_real.c, which dlopen()s libonnxruntime and walks the OrtApi
 * table — no link-time dependency, so the stub stays CI-safe.
 *
 * The facade takes tokenized input (int64 input_ids + int32 attention_mask
 * batches); tokenization itself is decided with the ONNX export batch.
 */
#ifndef TRNSCRB_ONNX_SHIM_H
#define TRNSCRB_ONNX_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct trnscrb_orx_session trnscrb_orx_session;

/*
 * Load an ONNX embedding model. input_name/output_name select the graph's
 * input/output tensors (NULL = the model's single input/output).
 * Returns a session handle or NULL (see trnscrb_orx_last_error).
 */
trnscrb_orx_session* trnscrb_orx_load(
    const char* model_path,
    const char* input_name,
    const char* output_name,
    int intra_op_threads);

/* The embedding dimension of the loaded model. */
int trnscrb_orx_output_dim(const trnscrb_orx_session* session);

/*
 * Embed a batch of token sequences. input_ids and attention_mask are row
 * major: n rows of seq_len tokens. out must hold n * trnscrb_orx_output_dim
 * floats (row major). Returns 0 on success, -1 on failure (see
 * trnscrb_orx_last_error).
 */
int trnscrb_orx_embed(
    const trnscrb_orx_session* session,
    const int64_t* input_ids,
    const int32_t* attention_mask,
    int n,
    int seq_len,
    float* out);

void trnscrb_orx_unload(const trnscrb_orx_session* session);

/* Last error message, or NULL. Valid until the next call. */
const char* trnscrb_orx_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* TRNSCRB_ONNX_SHIM_H */