/*
 * trnscrb ONNX Runtime bridge.
 *
 * C facade over the ONNX Runtime C API for the semantic-search embedding
 * backend (sentence-transformers ONNX export) and the diarization models.
 * onnx_shim_real.c dlopen()s libonnxruntime and walks the OrtApi table —
 * no link-time dependency, so the package builds and CI runs everywhere;
 * when the runtime is missing at load time, trnscrb_orx_last_error says
 * so and the caller degrades. Set TRNSCRB_ONNXRUNTIME_LIB to the runtime's
 * path when it is not on the default dlopen search path (pip wheel).
 *
 * Two input contracts:
 *  - the tokenized path (trnscrb_orx_embed) for the sentence-transformers
 *    embedding export (int64 input_ids + int32 attention_mask batches);
 *  - the generic tensor path (trnscrb_orx_run) for the diarization models
 *    (float waveform in, float segmentation output), decided with the
 *    pyannote ONNX export batch.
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

/* How many outputs the loaded graph produces (sizes the run's output array). */
int trnscrb_orx_num_outputs(const trnscrb_orx_session* session);

/*
 * Embed a batch of token sequences. input_ids and attention_mask are row
 * major: n rows of seq_len tokens. The graph's fixed input names
 * "input_ids"/"attention_mask" are used; the output is the one selected at
 * load. out must hold n * trnscrb_orx_output_dim floats (row major).
 * Returns 0 on success, -1 on failure (see trnscrb_orx_last_error); -1 also
 * when the output dim is not statically known (use the run path).
 */
int trnscrb_orx_embed(
    const trnscrb_orx_session* session,
    const int64_t* input_ids,
    const int32_t* attention_mask,
    int n,
    int seq_len,
    float* out);

/* Tensor element types the generic run path understands (int field values). */
enum {
    TRNSCRB_ORX_FLOAT32 = 1,
    TRNSCRB_ORX_INT64 = 2,
    TRNSCRB_ORX_INT32 = 3,
};

/* A named input tensor: row-major data, shape of num_dims entries. */
typedef struct trnscrb_orx_tensor {
    const char* name;
    int type;
    const int64_t* shape;
    int64_t num_dims;
    const void* data;
    int64_t num_elems;
} trnscrb_orx_tensor;

/* An owned output tensor. */
typedef struct trnscrb_orx_output {
    char* name;
    int type;
    int64_t* shape;
    int64_t num_dims;
    void* data;
    int64_t num_elems;
} trnscrb_orx_output;

/*
 * Run the session's graph with named inputs (matched against the graph's
 * input names; NULL name = the model's single input). outputs must hold
 * space for the graph's outputs; *n_outputs is set on success. Returns 0 on
 * success, -1 on failure (see trnscrb_orx_last_error); on failure no output
 * is written and *n_outputs is left untouched.
 */
int trnscrb_orx_run(
    const trnscrb_orx_session* session,
    const trnscrb_orx_tensor* inputs,
    int n_inputs,
    trnscrb_orx_output* outputs,
    int* n_outputs);

/* Free the data/name/shape arrays held by an outputs array. */
void trnscrb_orx_outputs_free(trnscrb_orx_output* outputs, int n);

void trnscrb_orx_unload(const trnscrb_orx_session* session);

/* Last error message, or NULL. Valid until the next call. */
const char* trnscrb_orx_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* TRNSCRB_ONNX_SHIM_H */