/*
 * Stub implementation of the trnscrb CTranslate2 bridge.
 *
 * Reports "not built" until the release build swaps in ct2_shim_real.cpp,
 * which links libctranslate2 and fills the result with the translator's
 * timestamped segments (see include/ct2_shim.h for the contract).
 */
#include "ct2_shim.h"

#include <stdlib.h>
#include <string.h>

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
    const char* initial_prompt,
    trnscrb_ct2_result* out)
{
    (void)model;
    (void)wav_path;
    (void)sample_rate;
    (void)beam_size;
    (void)language;
    (void)initial_prompt;
    memset(out, 0, sizeof(*out));
    last_error = "ctranslate2 backend not built in this configuration";
    return -1;
}

void trnscrb_ct2_result_free(trnscrb_ct2_result* result) {
    if (result == NULL) {
        return;
    }
    for (int i = 0; i < result->num_segments; i++) {
        free(result->segments[i].text);
    }
    if (result->segments != NULL) {
        free(result->segments);
    }
    free(result->language);
    result->segments = NULL;
    result->num_segments = 0;
    result->language = NULL;
}

void trnscrb_ct2_unload(trnscrb_ct2_model* model) {
    (void)model;
}

const char* trnscrb_ct2_last_error(void) {
    return last_error;
}