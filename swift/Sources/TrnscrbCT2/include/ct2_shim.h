/*
 * trnscrb CTranslate2 bridge.
 *
 * C facade over the CTranslate2 C++ API (the engine under faster-whisper),
 * so the Swift layer never sees C++. The current build is a stub that
 * reports "not built"; the real implementation links libctranslate2 on
 * macOS (Metal/CPU) and libonnx-free CPU builds elsewhere, and is turned
 * on by the CMake/SPM package configuration in the release build.
 */
#ifndef TRNSCRB_CT2_SHIM_H
#define TRNSCRB_CT2_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct trnscrb_ct2_model trnscrb_ct2_model;

/* Opaque per-model result: one row per hypothesis. */
typedef struct trnscrb_ct2_result {
    char* const* texts;     /* null-terminated C strings, owned by the model */
    float* const* scores;   /* per-token log-probs flattened, or NULL */
    int* num_scores;
    int num_hypotheses;
} trnscrb_ct2_result;

/*
 * Load a CTranslate2 model (Whisper/Parakeet, int8 or float).
 * device: "cpu" | "coreml" | "cuda". Returns a model handle or NULL.
 */
trnscrb_ct2_model* trnscrb_ct2_load(const char* model_path, const char* device);

/*
 * Transcribe one audio file. sample_rate must match the model's expected
 * rate (16000 for Whisper/Parakeet). beam_size 1 = greedy.
 * The caller frees the result with trnscrb_ct2_result_free.
 */
int trnscrb_ct2_transcribe(
    trnscrb_ct2_model* model,
    const char* wav_path,
    int sample_rate,
    int beam_size,
    const char* language,        /* NULL = auto-detect */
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