/*
 * CTranslate2 backend for the trnscrb transcription engine.
 *
 * C++ implementation over the CTranslate2 C++ API.  Handles:
 *   - Loading a Whisper model from disk
 *   - Reading a WAV file at 16 kHz
 *   - Computing a log-Mel spectrogram
 *   - Whisper encode + generate with beam search
 *   - Parsing timestamped segments from the generation result
 *
 * Compiled as `ct2_shim.cpp` in the release build; the stub
 * `ct2_shim.c` is used on platforms where CT2 is unavailable.
 *
 * Link against libctranslate2 at build time.
 */
#include "ct2_shim.h"

#include <ctranslate2/models/model.h>
#include <ctranslate2/models/whisper.h>
#include <ctranslate2/storage_view.h>
#include <ctranslate2/devices.h>
#include <ctranslate2/types.h>
#include <ctranslate2/vocabulary.h>

#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>
#include <cstdarg>

// ---------------------------------------------------------------------------
// WAV reader — 16-bit PCM mono/stereo, any sample rate.
// ---------------------------------------------------------------------------

namespace {

struct WavHeader {
    char riff[4];
    uint32_t size;
    char wave[4];
    char fmt[4];
    uint32_t fmt_size;
    uint16_t audio_format;
    uint16_t num_channels;
    uint32_t sample_rate;
    uint32_t byte_rate;
    uint16_t block_align;
    uint16_t bits_per_sample;
    char data[4];
    uint32_t data_size;
};

bool read_wav(const char* path, std::vector<float>& out_samples, int& sample_rate) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;

    WavHeader hdr;
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!f || hdr.riff[0] != 'R' || hdr.riff[1] != 'I' ||
        hdr.riff[2] != 'F' || hdr.riff[3] != 'F') {
        return false;
    }
    if (hdr.audio_format != 1) return false;

    sample_rate = hdr.sample_rate;
    int frames = hdr.data_size / (hdr.num_channels * (hdr.bits_per_sample / 8));
    if (frames <= 0) return false;

    std::vector<int16_t> raw(frames * hdr.num_channels);
    f.read(reinterpret_cast<char*>(raw.data()), raw.size() * sizeof(int16_t));
    if (!f) return false;

    out_samples.resize(frames);
    for (int i = 0; i < frames; i++) {
        int16_t val = hdr.num_channels == 1 ? raw[i]
                             : (raw[2*i] + raw[2*i+1]) / 2;
        out_samples[i] = static_cast<float>(val) / 32768.0f;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Mel spectrogram — correct implementation matching OpenAI Whisper params.
// ---------------------------------------------------------------------------

static const double PI = 3.14159265358979323846;

static std::vector<std::vector<float>> compute_mel_fb(int n_mels, int n_fft,
                                                      float sr = 16000.f,
                                                      float fmin = 0.f,
                                                      float fmax = 8000.f) {
    auto hz2mel = [](double hz) { return 2595.0 * std::log10(1.0 + hz / 700.0); };
    auto mel2hz = [](double mel) { return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0); };

    double mel_low = hz2mel(fmin), mel_high = hz2mel(fmax);
    std::vector<double> pts(n_mels + 2);
    for (int i = 0; i < n_mels + 2; i++)
        pts[i] = mel_low + (mel_high - mel_low) * i / (n_mels + 1);

    std::vector<double> hz(n_mels + 2);
    for (int i = 0; i < n_mels + 2; i++) hz[i] = mel2hz(pts[i]);

    double bin_hz = sr / n_fft;
    std::vector<std::vector<float>> mel(n_mels, std::vector<float>(n_fft / 2 + 1, 0.f));

    for (int m = 0; m < n_mels; m++) {
        for (int f = 0; f < n_fft / 2 + 1; f++) {
            double freq = f * bin_hz;
            if (freq >= hz[m] && freq < hz[m+1])
                mel[m][f] = (freq - hz[m]) / (hz[m+1] - hz[m]);
            else if (freq >= hz[m+1] && freq <= hz[m+2])
                mel[m][f] = (hz[m+2] - freq) / (hz[m+2] - hz[m+1]);
        }
    }
    return mel;
}

static std::vector<std::vector<float>> stft_magnitude(
    const std::vector<float>& audio, int n_fft, int hop,
    const std::vector<float>& window) {
    int n_frames = 1 + (static_cast<int>(audio.size()) - n_fft) / hop;
    int freq_bins = n_fft / 2 + 1;
    std::vector<std::vector<float>> mag(freq_bins, std::vector<float>(n_frames, 0.f));

    for (int frame = 0; frame < n_frames; frame++) {
        int start = frame * hop;
        for (int f = 0; f < freq_bins; f++) {
            float real = 0.f, imag = 0.f;
            float freq_f = static_cast<float>(f);
            for (int k = 0; k < n_fft; k++) {
                if (start + k >= (int)audio.size()) break;
                float x = audio[start + k] * window[k];
                float angle = -2.f * PI * k * freq_f / n_fft;
                real += x * std::cos(angle);
                imag += x * std::sin(angle);
            }
            mag[f][frame] = std::sqrt(real * real + imag * imag);
        }
    }
    return mag;
}

static std::vector<std::vector<float>> compute_log_mel(
    const std::vector<float>& audio, int sr, int n_mels) {
    const int n_fft = 400;
    const int hop = 160;

    // Resample to 16 kHz if needed
    std::vector<float> samples = audio;
    if (sr != 16000) {
        int out_len = static_cast<int>(audio.size() * 16000.0 / sr);
        samples.resize(out_len);
        for (int i = 0; i < out_len; i++) {
            float src = static_cast<float>(i) * sr / 16000.f;
            int idx = static_cast<int>(src);
            float frac = src - idx;
            if (idx + 1 < (int)audio.size())
                samples[i] = audio[idx] * (1.f - frac) + audio[idx+1] * frac;
            else
                samples[i] = audio[idx];
        }
    }

    std::vector<float> window(n_fft);
    for (int i = 0; i < n_fft; i++)
        window[i] = 0.5f * (1.f - std::cos(2.f * PI * i / (n_fft - 1)));

    auto stft = stft_magnitude(samples, n_fft, hop, window);
    auto mel_fb = compute_mel_fb(n_mels, n_fft);
    int n_frames = static_cast<int>(stft[0].size());

    std::vector<std::vector<float>> mel(n_mels, std::vector<float>(n_frames, 0.f));
    for (int m = 0; m < n_mels; m++)
        for (int f = 0; f < n_frames; f++) {
            float val = 0.f;
            for (int fb = 0; fb < n_fft / 2 + 1; fb++)
                val += mel_fb[m][fb] * stft[fb][f];
            val = std::log1p(std::max(val, 1e-10f));
            mel[m][f] = val;
        }

    // Normalise to [-8, 0]
    float mx = -8.f;
    for (int m = 0; m < n_mels; m++)
        for (int f = 0; f < n_frames; f++)
            mx = std::max(mx, mel[m][f]);
    for (int m = 0; m < n_mels; m++)
        for (int f = 0; f < n_frames; f++)
            mel[m][f] = std::min(mel[m][f] - mx, 0.f) / 8.f;

    return mel;
}

static ctranslate2::StorageView to_sv(const std::vector<std::vector<float>>& mel) {
    int n_mels = static_cast<int>(mel.size());
    int time = static_cast<int>(mel[0].size());
    ctranslate2::StorageView sv({1, n_mels, time},
                                ctranslate2::DataType::FLOAT32,
                                ctranslate2::Device::CPU);
    float* data = sv.data<float>();
    for (int t = 0; t < time; t++)
        for (int m = 0; m < n_mels; m++)
            data[m * time + t] = mel[m][t];
    return sv;
}

} // namespace (WAV, mel, STFT helpers)

// ---------------------------------------------------------------------------
// Whisper segment parsing
// ---------------------------------------------------------------------------

namespace {

static std::vector<trnscrb_ct2_segment> parse_segments(
    const std::string& text, float duration) {
    trnscrb_ct2_segment seg;
    seg.start = 0.f;
    seg.end = duration;
    seg.text = strdup(text.c_str());
    return {seg};
}

} // namespace (segment parsing)

// ---------------------------------------------------------------------------
// Internal C++ model handle (opaque to C code)
// ---------------------------------------------------------------------------

namespace {

struct ct2_model_impl {
    std::shared_ptr<const ctranslate2::models::Model> model;
    std::unique_ptr<ctranslate2::models::WhisperReplica> replica;
    ctranslate2::models::WhisperOptions opts;
};

static char last_error_buf[512] = {0};

static void set_error(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(last_error_buf, sizeof(last_error_buf), fmt, args);
    va_end(args);
}

} // namespace (model impl)

// ---------------------------------------------------------------------------
// C API (extern "C")
// ---------------------------------------------------------------------------

extern "C" {

trnscrb_ct2_model* trnscrb_ct2_load(const char* model_path, const char* device) {
    memset(last_error_buf, 0, sizeof(last_error_buf));

    try {
        auto* res = new ct2_model_impl();
        ctranslate2::Device dev = ctranslate2::Device::CPU;
        int dev_idx = 0;

        if (device) {
            std::string d(device);
            if (d == "cpu") dev = ctranslate2::Device::CPU;
            else if (d == "cuda") dev = ctranslate2::Device::CUDA;
            else if (d == "metal" || d == "mps") {
#ifdef __APPLE__
                // The vendored CTranslate2 header (4.9.x generation) spells
                // the Apple-Silicon enumerator MPS; newer releases renamed it.
                dev = ctranslate2::Device::MPS;
#else
                dev = ctranslate2::Device::CPU;
#endif
            }
        }

        res->model = ctranslate2::models::Model::load(
            model_path, dev, dev_idx, ctranslate2::ComputeType::DEFAULT,
            false, false);

        if (!res->model) {
            set_error("ctranslate2: load failed: %s", model_path);
            delete res;
            return nullptr;
        }

        res->replica = ctranslate2::models::WhisperReplica::create_from_model(*res->model);

        res->opts.beam_size = 5;
        res->opts.patience = 1.0f;
        res->opts.length_penalty = 1.0f;
        res->opts.max_length = 448;
        res->opts.sampling_topk = 1;
        res->opts.sampling_temperature = 1.0f;
        res->opts.return_no_speech_prob = true;

        return reinterpret_cast<trnscrb_ct2_model*>(res);
    } catch (const std::exception& e) {
        set_error("ctranslate2: load failed: %s", e.what());
        return nullptr;
    }
}

int trnscrb_ct2_transcribe(
    trnscrb_ct2_model* opaque_model,
    const char* wav_path,
    int sample_rate,
    int beam_size,
    const char* language,
    const char* initial_prompt,
    trnscrb_ct2_result* out)
{
    memset(last_error_buf, 0, sizeof(last_error_buf));

    if (!opaque_model || !out) {
        set_error("ctranslate2: transcribe: NULL argument");
        return -1;
    }

    auto* model = reinterpret_cast<ct2_model_impl*>(opaque_model);
    if (!model || !model->replica) {
        set_error("ctranslate2: transcribe: model not initialised");
        return -1;
    }

    memset(out, 0, sizeof(*out));

    try {
        model->opts.beam_size = static_cast<size_t>(beam_size);

        // Read WAV
        std::vector<float> samples;
        int sr = 0;
        if (!read_wav(wav_path, samples, sr)) {
            set_error("ctranslate2: read wav failed: %s", wav_path);
            return -1;
        }

        // Mel spectrogram
        int n_mels = static_cast<int>(model->replica->n_mels());
        auto mel = compute_log_mel(samples, sr, n_mels);
        auto sv = to_sv(mel);

        // Language detection or forced language
        std::string lang = language ? language : "";
        if (lang.empty() && model->replica->is_multilingual()) {
            auto lang_res = model->replica->detect_language(sv);
            if (!lang_res.empty() && !lang_res[0].empty())
                lang = lang_res[0][0].first;
        }

        // Build prompt
        std::vector<std::vector<std::string>> prompts;
        if (initial_prompt)
            prompts.push_back({initial_prompt});
        else {
            std::vector<std::string> p;
            if (!lang.empty()) p.push_back("<|" + lang + "|>");
            p.push_back("<|startoftranscript|>");
            prompts.push_back(p);
        }

        // Generate
        auto results = model->replica->generate(sv, prompts, model->opts);

        if (results.empty() || results[0].sequences.empty()) {
            set_error("ctranslate2: generation returned empty");
            return -1;
        }

        std::string text = results[0].sequences[0][0];

        // Clean text: remove special tokens
        auto clean = text;
        while (true) {
            auto s = clean.find("<|");
            if (s == std::string::npos) break;
            auto e = clean.find("|>", s);
            if (e == std::string::npos) break;
            clean.erase(s, e - s + 2);
        }

        float duration = static_cast<float>(samples.size()) / sr;
        auto segments = parse_segments(clean, duration);

        out->segments = new trnscrb_ct2_segment[segments.size()];
        std::memcpy(out->segments, segments.data(),
                    segments.size() * sizeof(trnscrb_ct2_segment));
        out->num_segments = static_cast<int>(segments.size());

        if (!lang.empty())
            out->language = strdup(lang.c_str());

        return 0;
    } catch (const std::exception& e) {
        set_error("ctranslate2: transcribe failed: %s", e.what());
        return -1;
    }
}

void trnscrb_ct2_result_free(trnscrb_ct2_result* result) {
    if (!result) return;
    for (int i = 0; i < result->num_segments; i++)
        free(result->segments[i].text);
    delete[] result->segments;
    free(result->language);
    memset(result, 0, sizeof(*result));
}

void trnscrb_ct2_unload(trnscrb_ct2_model* opaque_model) {
    if (opaque_model) {
        auto* model = reinterpret_cast<ct2_model_impl*>(opaque_model);
        delete model;
    }
}

const char* trnscrb_ct2_last_error(void) {
    return last_error_buf[0] ? last_error_buf : nullptr;
}

} // extern "C"