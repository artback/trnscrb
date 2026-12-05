/*
 * Stub implementation of the trnscrb ONNX Runtime bridge.
 *
 * Reports "not built" until the release build swaps in onnx_shim_real.c
 * (dlopen + OrtApi table, see include/onnx_shim.h).
 */
#include "onnx_shim.h"

static const char* last_error = NULL;

trnscrb_orx_session* trnscrb_orx_load(
    const char* model_path,
    const char* input_name,
    const char* output_name,
    int intra_op_threads)
{
    (void)model_path;
    (void)input_name;
    (void)output_name;
    (void)intra_op_threads;
    last_error = "onnxruntime backend not built in this configuration";
    return NULL;
}

int trnscrb_orx_output_dim(const trnscrb_orx_session* session) {
    (void)session;
    return 0;
}

int trnscrb_orx_num_outputs(const trnscrb_orx_session* session) {
    (void)session;
    return 0;
}

int trnscrb_orx_embed(
    const trnscrb_orx_session* session,
    const int64_t* input_ids,
    const int32_t* attention_mask,
    int n,
    int seq_len,
    float* out)
{
    (void)session;
    (void)input_ids;
    (void)attention_mask;
    (void)n;
    (void)seq_len;
    (void)out;
    last_error = "onnxruntime backend not built in this configuration";
    return -1;
}

int trnscrb_orx_run(
    const trnscrb_orx_session* session,
    const trnscrb_orx_tensor* inputs,
    int n_inputs,
    trnscrb_orx_output* outputs,
    int* n_outputs)
{
    (void)session;
    (void)inputs;
    (void)n_inputs;
    (void)outputs;
    (void)n_outputs;
    last_error = "onnxruntime backend not built in this configuration";
    return -1;
}

void trnscrb_orx_outputs_free(trnscrb_orx_output* outputs, int n) {
    (void)outputs;
    (void)n;
}

void trnscrb_orx_unload(const trnscrb_orx_session* session) {
    (void)session;
}

const char* trnscrb_orx_last_error(void) {
    return last_error;
}