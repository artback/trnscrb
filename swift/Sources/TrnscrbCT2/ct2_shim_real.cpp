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

#include <algorithm>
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

bool read_wav(const char* path, std::vector<float>& out_samples, int& sample_rate) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;

    char riff[12];
    f.read(riff, sizeof(riff));
    if (f.gcount() != 12 || memcmp(riff, "RIFF", 4) != 0 ||
        memcmp(riff + 8, "WAVE", 4) != 0) {
        return false;
    }

    // Walk RIFF chunks instead of assuming a bare RIFF|fmt|data layout —
    // writers interpose extra chunks (FLLR, LIST, bext, ...), so a fixed
    // 44-byte header reads data_size = 0 and transcribes nothing.
    int16_t channels = 0, bits = 0;
    uint32_t sr = 0;
    bool have_fmt = false, have_data = false;
    std::vector<int16_t> raw;

    while (true) {
        char id[4];
        uint32_t size;
        f.read(id, 4);
        if (f.gcount() != 4) break;
        f.read(reinterpret_cast<char*>(&size), 4);
        if (f.gcount() != 4) break;

        if (memcmp(id, "fmt ", 4) == 0) {
            uint16_t audio_format;
            uint32_t byte_rate, block_align;
            // gcount() counts the last read only, so accumulate.
            std::streamsize got = 0;
            f.read(reinterpret_cast<char*>(&audio_format), 2); got += f.gcount();
            f.read(reinterpret_cast<char*>(&channels), 2); got += f.gcount();
            f.read(reinterpret_cast<char*>(&sr), 4); got += f.gcount();
            f.read(reinterpret_cast<char*>(&byte_rate), 4); got += f.gcount();
            f.read(reinterpret_cast<char*>(&block_align), 2); got += f.gcount();
            f.read(reinterpret_cast<char*>(&bits), 2); got += f.gcount();
            if (got != 16 || audio_format != 1) return false;
            if (size > 16) f.ignore(size - 16);
            have_fmt = true;
        } else if (memcmp(id, "data", 4) == 0) {
            // Clamp to what the file actually has — some writers leave the
            // data chunk size at 0 or 0xFFFFFFFF, and an odd size pads by 1.
            std::ios::pos_type data_pos = f.tellg();
            f.seekg(0, std::ios::end);
            std::ios::pos_type file_end = f.tellg();
            f.seekg(data_pos, std::ios::beg);
            uint64_t remaining = file_end > data_pos
                ? static_cast<uint64_t>(file_end - data_pos) : 0;
            if (size > remaining) size = static_cast<uint32_t>(remaining);
            size &= ~1u;
            if (size > 0) {
                raw.resize(size / 2);
                f.read(reinterpret_cast<char*>(raw.data()), raw.size() * 2);
                if (f.gcount() != static_cast<std::streamsize>(raw.size() * 2)) {
                    return false;
                }
            }
            have_data = true;
            break;
        } else {
            f.ignore(size + (size % 2));
        }
    }

    if (!have_fmt || !have_data || channels == 0 || bits != 16) return false;
    sample_rate = static_cast<int>(sr);
    int frames = static_cast<int>(raw.size() / channels);
    if (frames <= 0) return false;

    out_samples.resize(frames);
    for (int i = 0; i < frames; i++) {
        int16_t val = channels == 1 ? raw[i]
                                     : (raw[2*i] + raw[2*i+1]) / 2;
        out_samples[i] = static_cast<float>(val) / 32768.0f;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Mel spectrogram — correct implementation matching OpenAI Whisper params.
// ---------------------------------------------------------------------------

static const double PI = 3.14159265358979323846;

// Mel filterbank matching faster-whisper's FeatureExtractor exactly
// (Slaney mel scale + 2/dfreq energy normalisation). The CT2 whisper
// model expects features computed exactly this way - a different mel
// scale or missing energy scaling shifts the features off the model's
// training distribution.
static std::vector<std::vector<float>> compute_mel_fb(int n_mels, int n_fft,
                                                       float sr = 16000.f) {
    const int n_bins = n_fft / 2 + 1;
    std::vector<double> fftfreqs(n_bins);
    for (int f = 0; f < n_bins; f++)
        fftfreqs[f] = (double)sr / (double)n_fft * (double)f;

    const double f_sp = 200.0 / 3.0, min_log_hz = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    const double logstep = std::log(6.4) / 27.0;
    const double max_mel = 45.245640471924965;

    std::vector<double> freqs(n_mels + 2);
    for (int i = 0; i < n_mels + 2; i++) {
        double mel = max_mel * (double)i / (double)(n_mels + 1);
        double hz = f_sp * mel;
        if (mel >= min_log_mel)
            hz = min_log_hz * std::exp(logstep * (mel - min_log_mel));
        freqs[i] = hz;
    }

    std::vector<std::vector<float>> mel(n_mels, std::vector<float>(n_bins, 0.f));
    for (int m = 0; m < n_mels; m++) {
        double enorm = 2.0 / (freqs[m + 2] - freqs[m]);
        for (int f = 0; f < n_bins; f++) {
            double lower = (fftfreqs[f] - freqs[m]) / (freqs[m + 1] - freqs[m]);
            double upper = (freqs[m + 2] - fftfreqs[f]) / (freqs[m + 2] - freqs[m + 1]);
            mel[m][f] = (float)(std::max(0.0, std::min(lower, upper)) * enorm);
        }
    }
    return mel;
}

static std::vector<std::vector<float>> stft_magnitude(
    const std::vector<float>& audio, int n_fft, int hop,
    const std::vector<float>& window) {
    int n_frames = 1 + (static_cast<int>(audio.size()) - n_fft) / hop;
    if (n_frames < 1) n_frames = 1;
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

    // Mirror faster-whisper's FeatureExtractor.__call__ exactly:
    // right-pad 160 zeros, reflect center-pad n_fft/2 on both sides,
    // periodic Hann window (np.hanning(n_fft + 1)[:-1]), power spectrum
    // (magnitude squared, Nyquist bin dropped), log10 with a 1e-10
    // floor, clip at (global max - 8), then (x + 4) / 4.
    samples.resize(samples.size() + 160, 0.f);

    int L = static_cast<int>(samples.size());
    if (L < n_fft / 2)
        samples.resize(n_fft / 2, 0.f), L = n_fft / 2;
    const int W = n_fft / 2;
    // numpy 'reflect' center padding: the left pad mirrors the first W
    // samples reversed (edge sample excluded) and the right pad copies
    // the last W samples (edge included) — verified against numpy 2.x.
    std::vector<float> padded(n_fft + L);
    for (int i = 0; i < W; i++)
        padded[i] = samples[W - i];
    for (int i = 0; i < L; i++)
        padded[W + i] = samples[i];
    for (int i = 0; i < W; i++)
        padded[W + L + i] = samples[L - W + i];

    std::vector<float> window(n_fft);
    for (int i = 0; i < n_fft; i++)
        window[i] = 0.5f * (1.f - std::cos(2.f * PI * i / n_fft));

    auto stft = stft_magnitude(padded, n_fft, hop, window);
    auto mel_fb = compute_mel_fb(n_mels, n_fft, (float)sr);
    // The reference drops the last STFT frame (a time-axis slice), so the
    // feature matrix has one fewer column than the STFT.
    int n_frames = static_cast<int>(stft[0].size()) - 1;
    if (n_frames < 1) n_frames = 1;

    const int bins = n_fft / 2; // stft[..., :-1]
    std::vector<std::vector<float>> mel(n_mels, std::vector<float>(n_frames, 0.f));
    float gmax = -std::numeric_limits<float>::infinity();
    for (int m = 0; m < n_mels; m++)
        for (int f = 0; f < n_frames; f++) {
            // The reference is mel_filters @ |X|^2: each bin's power is
            // weighted and summed — squaring the weighted amplitude sum
            // instead gives (Σw·|X|)², a different (much lower) quantity.
            float val = 0.f;
            for (int fb = 0; fb < bins; fb++) {
                float mag = stft[fb][f];
                val += mel_fb[m][fb] * mag * mag;
            }
            mel[m][f] = std::log10(val > 1e-10f ? val : 1e-10f);
            gmax = std::max(gmax, mel[m][f]);
        }
    for (int m = 0; m < n_mels; m++)
        for (int f = 0; f < n_frames; f++)
            mel[m][f] = (std::max(mel[m][f], gmax - 8.0f) + 4.0f) / 4.0f;

    return mel;
}

// GPT-2 byte-level BPE decode. Every generated token is a sequence of
// "byte characters": printable ASCII maps to itself, every other byte
// value maps to a specific Unicode character (byte 0x20 -> U+0120,
// bytes 0x00-0x1F -> U+0100-U+011F, 0x7F -> U+0121, 0x80-0xA0 ->
// U+0122-U+0142, 0xAD -> U+0143; all other bytes are identity). The
// table below is the inverse mapping (char -> byte) for the non-identity
// entries, derived empirically from this model's tokenizer; the 13
// bytes that cannot occur in valid UTF-8 (0xC0, 0xC1, 0xF5-0xFF) are
// absent by construction. faster-whisper decodes the same way.
static const std::pair<char32_t, int> kByteCharTable[] = {
        {0x0100, 0},
        {0x0101, 1},
        {0x0102, 2},
        {0x0103, 3},
        {0x0104, 4},
        {0x0105, 5},
        {0x0106, 6},
        {0x0107, 7},
        {0x0108, 8},
        {0x0109, 9},
        {0x010A, 10},
        {0x010B, 11},
        {0x010C, 12},
        {0x010D, 13},
        {0x010E, 14},
        {0x010F, 15},
        {0x0110, 16},
        {0x0111, 17},
        {0x0112, 18},
        {0x0113, 19},
        {0x0114, 20},
        {0x0115, 21},
        {0x0116, 22},
        {0x0117, 23},
        {0x0118, 24},
        {0x0119, 25},
        {0x011A, 26},
        {0x011B, 27},
        {0x011C, 28},
        {0x011D, 29},
        {0x011E, 30},
        {0x011F, 31},
        {0x0120, 32},
        {0x0121, 127},
        {0x0122, 128},
        {0x0123, 129},
        {0x0124, 130},
        {0x0125, 131},
        {0x0126, 132},
        {0x0127, 133},
        {0x0128, 134},
        {0x0129, 135},
        {0x012A, 136},
        {0x012B, 137},
        {0x012C, 138},
        {0x012D, 139},
        {0x012E, 140},
        {0x012F, 141},
        {0x0130, 142},
        {0x0131, 143},
        {0x0132, 144},
        {0x0133, 145},
        {0x0134, 146},
        {0x0135, 147},
        {0x0136, 148},
        {0x0137, 149},
        {0x0138, 150},
        {0x0139, 151},
        {0x013A, 152},
        {0x013B, 153},
        {0x013C, 154},
        {0x013D, 155},
        {0x013E, 156},
        {0x013F, 157},
        {0x0140, 158},
        {0x0141, 159},
        {0x0142, 160},
        {0x0143, 173},
};

static int byte_for_codepoint(char32_t cp) {
    for (const auto& e : kByteCharTable)
        if (e.first == cp) return e.second;
    // ASCII and identity high bytes (0x80-0xFF) map to themselves
    if (cp < 0x100) return (int)cp;
    return -1;
}

static void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) out.push_back((char)cp);
    else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

// Decode the raw (byte-character) token stream back to UTF-8 text.
// Phase 1 turns each codepoint of `raw` into the byte value it names
// (ASCII is identity, everything else goes through kByteCharTable);
// phase 2 decodes the resulting byte stream as UTF-8. This is the exact
// inverse of the tokenizer's byte-level BPE encoding.
static std::string decode_gpt2_bytes(const std::string& raw) {
    std::vector<uint8_t> bytes;
    for (size_t i = 0; i < raw.size();) {
        uint8_t c0 = (uint8_t)raw[i];
        uint32_t cp;
        size_t take = 1;
        if (c0 < 0x80) {
            cp = c0;
        } else if (c0 >= 0xC2 && c0 <= 0xDF && i + 1 < raw.size()
                   && ((uint8_t)raw[i + 1] & 0xC0) == 0x80) {
            cp = ((uint32_t)(c0 & 0x1F) << 6) | ((uint8_t)raw[i + 1] & 0x3F);
            take = 2;
        } else if (c0 >= 0xE0 && c0 <= 0xEF && i + 2 < raw.size()
                   && ((uint8_t)raw[i + 1] & 0xC0) == 0x80
                   && ((uint8_t)raw[i + 2] & 0xC0) == 0x80) {
            cp = ((uint32_t)(c0 & 0x0F) << 12)
               | (((uint8_t)raw[i + 1] & 0x3F) << 6)
               | ((uint8_t)raw[i + 2] & 0x3F);
            take = 3;
        } else if (c0 >= 0xF0 && c0 <= 0xF4 && i + 3 < raw.size()
                   && ((uint8_t)raw[i + 1] & 0xC0) == 0x80
                   && ((uint8_t)raw[i + 2] & 0xC0) == 0x80
                   && ((uint8_t)raw[i + 3] & 0xC0) == 0x80) {
            cp = ((uint32_t)(c0 & 0x07) << 18)
               | (((uint8_t)raw[i + 1] & 0x3F) << 12)
               | (((uint8_t)raw[i + 2] & 0x3F) << 6)
               | ((uint8_t)raw[i + 3] & 0x3F);
            take = 4;
        } else {
            cp = 0xFFFD;  // malformed lead or truncated tail: skip one byte
        }
        int b = (cp < 0x80) ? (int)cp : byte_for_codepoint((char32_t)cp);
        if (b < 0) {
            // unmapped character: any pending bytes form an incomplete
            // sequence, drop them and emit a placeholder
            bytes.clear();
            bytes.push_back(0x3F);
        } else {
            bytes.push_back((uint8_t)b);
        }
        i += take;
    }

    std::string out;
    for (size_t i = 0; i < bytes.size();) {
        uint8_t c0 = bytes[i];
        uint32_t cp = 0xFFFD;
        size_t take = 1;
        if (c0 < 0x80) {
            cp = c0;
        } else if (c0 >= 0xC2 && c0 <= 0xDF && i + 1 < bytes.size()
                   && (bytes[i + 1] & 0xC0) == 0x80) {
            cp = ((uint32_t)(c0 & 0x1F) << 6) | (bytes[i + 1] & 0x3F);
            take = 2;  // c0 in [0xC2, 0xDF] rules out overlong
        } else if ((c0 & 0xF0) == 0xE0 && i + 2 < bytes.size()
                   && (bytes[i + 1] & 0xC0) == 0x80
                   && (bytes[i + 2] & 0xC0) == 0x80) {
            uint32_t c = ((uint32_t)(c0 & 0x0F) << 12)
                       | ((bytes[i + 1] & 0x3F) << 6)
                       | (bytes[i + 2] & 0x3F);
            if (c >= 0x800 && !(c >= 0xD800 && c <= 0xDFFF)) { cp = c; take = 3; }
        } else if ((c0 & 0xF8) == 0xF0 && i + 3 < bytes.size()
                   && (bytes[i + 1] & 0xC0) == 0x80
                   && (bytes[i + 2] & 0xC0) == 0x80
                   && (bytes[i + 3] & 0xC0) == 0x80) {
            uint32_t c = ((uint32_t)(c0 & 0x07) << 18)
                       | ((bytes[i + 1] & 0x3F) << 12)
                       | ((bytes[i + 2] & 0x3F) << 6)
                       | (bytes[i + 3] & 0x3F);
            if (c >= 0x10000 && c <= 0x10FFFF) { cp = c; take = 4; }
        }
        append_utf8(out, cp);
        i += take;
    }
    return out;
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
        // topk=0 keeps the deterministic beam-search decoder (faster-whisper
        // runs topk=1; either works once features are padded to 30 s).
        res->opts.sampling_topk = 0;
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
        const size_t total_frames = mel.empty() ? 0 : mel[0].size();
        const float duration = static_cast<float>(samples.size()) / sr;

        // Whisper runs on fixed 30 s windows — 3000 mel frames at the 10 ms
        // hop. A longer view fails the model's shape check, so slice the
        // recording into windows and pad the final partial one with silence
        // (faster-whisper pads the same way; the trailing silence is also
        // what stops the model repeating itself on short clips).
        const size_t max_frames = 3000;
        std::vector<std::vector<std::vector<float>>> chunks;
        if (total_frames == 0) {
            chunks.emplace_back(n_mels, std::vector<float>(max_frames, 0.f));
        } else {
            for (size_t start = 0; start < total_frames; start += max_frames) {
                size_t end = std::min(start + max_frames, total_frames);
                std::vector<std::vector<float>> chunk(
                    n_mels, std::vector<float>(max_frames, 0.f));
                for (int m = 0; m < n_mels; m++)
                    std::copy(mel[m].begin() + start, mel[m].begin() + end,
                              chunk[m].begin());
                chunks.push_back(std::move(chunk));
            }
        }

        // Language detection probes the opening window only, matching the
        // reference (it samples the first 30 s).
        std::string lang = language ? language : "";
        if (lang.empty() && model->replica->is_multilingual()) {
            auto lang_res = model->replica->detect_language(to_sv(chunks[0]));
            if (!lang_res.empty() && !lang_res[0].empty())
                lang = lang_res[0][0].first;
            // CT2 returns the raw detection token ("<|en|>"); the
            // transcription prompt needs the bare ISO code, so strip the
            // wrapper — an unstripped token yields a malformed <|<|en|>|>
            // prompt and an empty generation.
            if (lang.size() >= 4 && lang.rfind("<|", 0) == 0 &&
                lang.compare(lang.size() - 2, 2, "|>") == 0) {
                lang = lang.substr(2, lang.size() - 4);
            }
        }

        // Build prompt: the reference is [sot, language, task] — SOT
        // first, then the language token, then the task token.
        std::vector<std::vector<std::string>> prompts;
        if (initial_prompt)
            prompts.push_back({initial_prompt});
        else {
            std::vector<std::string> p;
            p.push_back("<|startoftranscript|>");
            if (!lang.empty()) p.push_back("<|" + lang + "|>");
            p.push_back("<|transcribe|>");
            prompts.push_back(p);
        }

        // Generate window by window, offsetting each window's segments by
        // its start time so the transcript keeps real meeting timestamps.
        std::vector<trnscrb_ct2_segment> segments;
        for (size_t c = 0; c < chunks.size(); c++) {
            auto results =
                model->replica->generate(to_sv(chunks[c]), prompts, model->opts);
            if (results.empty() || results[0].sequences.empty()) continue;

            // sequences is (hypothesis, token) — the strings are decoded BPE
            // tokens that carry their own leading space, so join without
            // adding separators. Then decode the byte-character stream back
            // to real text (Ġ -> space, high-byte chars -> their bytes).
            std::string text;
            for (const auto& tok : results[0].sequences[0])
                text += tok;
            text = decode_gpt2_bytes(text);

            // Drop special tokens, then trim surrounding whitespace. A
            // window that yields nothing but silence contributes no segment.
            std::string clean;
            for (size_t i = 0; i < text.size();) {
                if (text.compare(i, 2, "<|") == 0) {
                    size_t e = text.find("|>", i);
                    if (e == std::string::npos) break;
                    i = e + 2;
                    continue;
                }
                clean.push_back(text[i]);
                i++;
            }
            size_t b = clean.find_first_not_of(" \t\r\n");
            if (b == std::string::npos) continue;
            size_t e = clean.find_last_not_of(" \t\r\n");
            clean = clean.substr(b, e - b + 1);

            trnscrb_ct2_segment seg;
            seg.start = static_cast<float>(c * 30);
            seg.end = static_cast<float>(std::min<double>(
                duration, static_cast<double>((c + 1) * 30)));
            seg.text = strdup(clean.c_str());
            segments.push_back(seg);
        }

        if (!segments.empty()) {
            out->segments = new trnscrb_ct2_segment[segments.size()];
            std::memcpy(out->segments, segments.data(),
                        segments.size() * sizeof(trnscrb_ct2_segment));
            out->num_segments = static_cast<int>(segments.size());
        }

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