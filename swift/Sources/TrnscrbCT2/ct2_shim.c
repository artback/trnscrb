/*
 * Stub implementation: reports "not built" until the release build links
 * the real CTranslate2 C++ library (see include/ct2_shim.h).
 */
#include "ct2_shim.h"

static const char* last_error = NULL;

trnscrb_ct2_model* trnscrb_ct2_load(const char* model_path, const char* device) {
    (void)model_path;
    (void)device;
    last_error = "ctranslate2 backend not built in this configuration";
    return NULL;
}

int trnscrb_ct2_transcribe(
    trnscrb_ct2_model* model,
    const char* wav_path,
    int sample_rate,
    int beam_size,
    const char* language,
    trnscrb_ct2_result* out)
{
    (void)model;
    (void)wav_path;
    (void)sample_rate;
    (void)beam_size;
    (void)language;
    last_error = "ctranslate2 backend not built in this configuration";
    return -1;
}

void trnscrb_ct2_result_free(trnscrb_ct2_result* result) {
    (void)result;
}

void trnscrb_ct2_unload(trnscrb_ct2_model* model) {
    (void)model;
}

const char* trnscrb_ct2_last_error(void) {
    return last_error;
}