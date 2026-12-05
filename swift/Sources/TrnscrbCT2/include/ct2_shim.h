/*
 * trnscrb CTranslate2 bridge.
 *
 * C facade over the CTranslate2 C++ API (the engine under faster-whisper),
 * so the Swift layer never sees C++. The current build is a stub that
 * reports "not built"; the release build replaces ct2_shim.c with
 * ct2_shim.cpp linking libctranslate2 (Metal on macOS, CPU elsewhere).
 */
#ifndef TRNSCRB_CT2_SHIM_H
#define TRNSCRB_CT2_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct trnscrb_ct2_model trnscrb_ct2_model;

/* One Whisper/Parakeet segment with model timestamps. */
typedef struct trnscrb_ct2_segment {
    float start; /* seconds */
    float end;   /* seconds */
    char* text;  /* NUL-terminated, owned by the result */
} trnscrb_ct2_segment;

/* Opaque per-call result: one row per segment. */
typedef struct trnscrb_ct2_result {
    trnscrb_ct2_segment* segments; /* num_segments entries, owned */
    int num_segments;
    char* language; /* detected ISO-639-1 code, or NULL, owned */
} trnscrb_ct2_result;

/*
 * Load a CTranslate2 model (Whisper/Parakeet, int8 or float).
 * device: "cpu" | "coreml" | "cuda". Returns a model handle or NULL (see
 * trnscrb_ct2_last_error).
 */
trnscrb_ct2_model* trnscrb_ct2_load(const char* model_path, const char* device);

/*
 * Transcribe one audio file. sample_rate must match the model's expected
 * rate (16000 for Whisper/Parakeet). beam_size 1 = greedy.
 * language NULL = auto-detect; initial_prompt NULL = none — Whisper hotword
 * biasing rides on the initial prompt, the same lever faster-whisper uses.
 * On success fills *out (the caller frees it with trnscrb_ct2_result_free)
 * and returns 0; on failure returns -1 and leaves *out zeroed.
 */
int trnscrb_ct2_transcribe(
    trnscrb_ct2_model* model,
    const char* wav_path,
    int sample_rate,
    int beam_size,
    const char* language,
    const char* initial_prompt,
    trnscrb_ct2_result* out);

/* Free strings held by a result (the result struct itself is caller-owned). */
void trnscrb_ct2_result_free(trnscrb_ct2_result* result);

void trnscrb_ct2_unload(trnscrb_ct2_model* model);

/* Last error message, or NULL. Valid until the next call. */
const char* trnscrb_ct2_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* TRNSCRB_CT2_SHIM_H */