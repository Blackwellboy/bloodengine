/*
 * be_parakeet_common.h — Clean-Room Parakeet-TDT 0.6B v3 Audio Frontend, Safetensors Loader,
 *                        2-Layer LSTM + Token-and-Duration Transducer (TDT) Decoder & WAV I/O.
 *
 * Implements:
 *   - 16 kHz mono WAV reader (PCM16 & Float32)
 *   - Pre-emphasis (0.97) + 512-pt Radix-2 FFT + Centered 400-pt Hann STFT (hop=160)
 *   - 128-bin Area-Normalized Slaney Mel Filterbank (0..8000 Hz)
 *   - Natural Log + Per-Feature Bessel-Corrected Standardization
 *   - Multi-schema Safetensors tensor index (MLX OHWI/OKI & HF OIHW/OIK)
 *   - 2-Layer 640-dim LSTM Prediction Network + TDT Greedy Duration-Skip Decoder
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_PARAKEET_COMMON_H
#define BLOODENGINE_PARAKEET_COMMON_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(__CUDACC__)
#define BE_HAS_HOST_NEON 1
#include <arm_neon.h>
#else
#define BE_HAS_HOST_NEON 0
#endif
#if defined(__aarch64__) && !defined(__CUDA_ARCH__) && !BE_HAS_HOST_NEON
#define BE_HAS_HOST_NEON_ASM 1
#else
#define BE_HAS_HOST_NEON_ASM 0
#endif

struct BeWavAudio {
    uint32_t sample_rate = 16000;
    std::vector<float> pcm; /* normalized [-1, 1] mono 16 kHz */
};

static inline bool be_load_wav_16k(const std::string& path, BeWavAudio& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 44) { fclose(f); return false; }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (fread(buf.data(), 1, buf.size(), f) != buf.size()) { fclose(f); return false; }
    fclose(f);
    if (memcmp(buf.data(), "RIFF", 4) != 0 || memcmp(buf.data() + 8, "WAVE", 4) != 0) return false;

    uint16_t audio_fmt = 1, channels = 1, bits_per_sample = 16;
    uint32_t sr = 16000;
    const uint8_t* data_ptr = nullptr;
    uint32_t data_bytes = 0;

    size_t pos = 12;
    while (pos + 8 <= buf.size()) {
        uint32_t cid = 0, csz = 0;
        memcpy(&cid, buf.data() + pos, 4);
        memcpy(&csz, buf.data() + pos + 4, 4);
        pos += 8;
        if (pos + csz > buf.size()) csz = static_cast<uint32_t>(buf.size() - pos);
        if (memcmp(&cid, "fmt ", 4) == 0 && csz >= 16) {
            memcpy(&audio_fmt, buf.data() + pos, 2);
            memcpy(&channels, buf.data() + pos + 2, 2);
            memcpy(&sr, buf.data() + pos + 4, 4);
            memcpy(&bits_per_sample, buf.data() + pos + 14, 2);
            /* WAVE_FORMAT_EXTENSIBLE: the real tag opens the SubFormat GUID. */
            if (audio_fmt == 0xFFFEu && csz >= 40) memcpy(&audio_fmt, buf.data() + pos + 24, 2);
        } else if (memcmp(&cid, "data", 4) == 0) {
            data_ptr = buf.data() + pos;
            data_bytes = csz;
            break;
        }
        pos += csz + (csz & 1u);
    }
    if (!data_ptr || data_bytes == 0 || channels == 0) return false;

    std::vector<float> mono;
    if (audio_fmt == 1 && bits_per_sample == 16) {
        size_t frames = data_bytes / (2u * channels);
        mono.resize(frames);
        for (size_t i = 0; i < frames; ++i) {
            float s = 0.0f;
            for (uint16_t c = 0; c < channels; ++c) {
                int16_t v = 0;
                memcpy(&v, data_ptr + (i * channels + c) * 2u, 2);
                s += static_cast<float>(v) * (1.0f / 32768.0f);
            }
            mono[i] = s / static_cast<float>(channels);
        }
    } else if (audio_fmt == 3 && bits_per_sample == 32) {
        size_t frames = data_bytes / (4u * channels);
        mono.resize(frames);
        for (size_t i = 0; i < frames; ++i) {
            float s = 0.0f;
            for (uint16_t c = 0; c < channels; ++c) {
                float v = 0.0f;
                memcpy(&v, data_ptr + (i * channels + c) * 4u, 4);
                s += v;
            }
            mono[i] = s / static_cast<float>(channels);
        }
    } else {
        return false;
    }

    if (sr != 16000 && sr > 0 && mono.size() > 1) {
        double ratio = 16000.0 / static_cast<double>(sr);
        size_t n_out = static_cast<size_t>(static_cast<double>(mono.size()) * ratio);
        std::vector<float> res(n_out);
        for (size_t i = 0; i < n_out; ++i) {
            double src = static_cast<double>(i) / ratio;
            size_t i0 = std::min(static_cast<size_t>(src), mono.size() - 1);
            size_t i1 = std::min(i0 + 1, mono.size() - 1);
            float f = static_cast<float>(src - static_cast<double>(i0));
            res[i] = mono[i0] * (1.0f - f) + mono[i1] * f;
        }
        mono.swap(res);
    }
    out.sample_rate = 16000;
    out.pcm.swap(mono);
    return !out.pcm.empty();
}

static inline void be_fft512_real(const float* in512, float* out_pow257) {
    double re[512], im[512];
    for (uint32_t i = 0; i < 512u; ++i) { re[i] = in512[i]; im[i] = 0.0; }
    /* Bit-reversal permutation for N=512 (9 bits) */
    for (uint32_t i = 1, j = 0; i < 512u; ++i) {
        uint32_t bit = 256u;
        for (; j & bit; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
    }
    constexpr double kPi = 3.14159265358979323846;
    for (uint32_t len = 2u; len <= 512u; len <<= 1u) {
        const double ang = -2.0 * kPi / static_cast<double>(len);
        const double wlen_r = cos(ang), wlen_i = sin(ang);
        const uint32_t half = len >> 1u;
        for (uint32_t i = 0; i < 512u; i += len) {
            double wr = 1.0, wi = 0.0;
            for (uint32_t j = 0; j < half; ++j) {
                double ur = re[i + j], ui = im[i + j];
                double vr = re[i + j + half] * wr - im[i + j + half] * wi;
                double vi = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j] = ur + vr;        im[i + j] = ui + vi;
                re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
                double nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
    for (uint32_t k = 0; k <= 256u; ++k) {
        out_pow257[k] = static_cast<float>(re[k] * re[k] + im[k] * im[k]);
    }
}

/* Compute Parakeet 128-bin pre-emphasized Slaney log-mel spectrogram [T_frames, 128]. */
static inline void be_parakeet_slaney_mel128(
    const std::vector<float>& pcm,
    uint32_t& out_frames,
    uint32_t& out_valid_frames,
    std::vector<float>& out_mel
) {
    const size_t N = pcm.size();
    std::vector<float> pre(N);
    if (N > 0) {
        pre[0] = pcm[0];
        for (size_t i = 1; i < N; ++i) pre[i] = pcm[i] - 0.97f * pcm[i - 1];
    }
    const uint32_t T = 1u + static_cast<uint32_t>(N / 160u);
    const uint32_t T_valid = (T > 1u) ? (T - 1u) : T;
    out_frames = T;
    out_valid_frames = T_valid;

    /* Cached 400-pt Hann window & 128x257 Slaney Mel Filterbank (computed once per process) */
    struct MelCache {
        float win[400];
        float fb[128u * 257u];
        MelCache() {
            constexpr double kPi = 3.14159265358979323846;
            for (uint32_t i = 0; i < 400u; ++i) {
                win[i] = static_cast<float>(0.5 - 0.5 * cos(2.0 * kPi * static_cast<double>(i) / 399.0));
            }
            auto hz_to_mel = [](double f) -> double {
                return (f < 1000.0) ? (3.0 * f / 200.0) : (15.0 + 27.0 * log(f / 1000.0) / log(6.4));
            };
            auto mel_to_hz = [](double m) -> double {
                return (m < 15.0) ? (200.0 * m / 3.0) : (1000.0 * pow(6.4, (m - 15.0) / 27.0));
            };
            const double m_max = hz_to_mel(8000.0);
            double edges[130];
            for (uint32_t i = 0; i < 130u; ++i) edges[i] = mel_to_hz(m_max * static_cast<double>(i) / 129.0);
            memset(fb, 0, sizeof(fb));
            for (uint32_t b = 0; b < 128u; ++b) {
                const double el = edges[b], ec = edges[b + 1], er = edges[b + 2];
                const double enorm = 2.0 / (er - el);
                for (uint32_t k = 0; k <= 256u; ++k) {
                    const double fk = 16000.0 * static_cast<double>(k) / 512.0;
                    const double up = (ec > el) ? ((fk - el) / (ec - el)) : 0.0;
                    const double dn = (er > ec) ? ((er - fk) / (er - ec)) : 0.0;
                    const double tri = std::max(0.0, std::min(up, dn));
                    fb[b * 257u + k] = static_cast<float>(tri * enorm);
                }
            }
        }
    };
    static const MelCache kMel;
    const float* win = kMel.win;
    const float* fb = kMel.fb;

    out_mel.assign(static_cast<size_t>(T) * 128u, 0.0f);
    const float log_guard = ldexpf(1.0f, -24);
    float frame_buf[512], pow_buf[257];
    for (uint32_t t = 0; t < T; ++t) {
        memset(frame_buf, 0, sizeof(frame_buf));
        const int64_t center_start = static_cast<int64_t>(t) * 160 - 200;
        for (uint32_t i = 0; i < 400u; ++i) {
            int64_t idx = center_start + static_cast<int64_t>(i);
            if (idx >= 0 && static_cast<size_t>(idx) < N) {
                frame_buf[56u + i] = win[i] * pre[static_cast<size_t>(idx)];
            }
        }
        be_fft512_real(frame_buf, pow_buf);
        for (uint32_t b = 0; b < 128u; ++b) {
            const float* frow = &fb[b * 257u];
            double acc = 0.0;
            for (uint32_t k = 0; k <= 256u; ++k) acc += static_cast<double>(frow[k]) * static_cast<double>(pow_buf[k]);
            out_mel[static_cast<size_t>(t) * 128u + b] = static_cast<float>(log(acc + static_cast<double>(log_guard)));
        }
    }

    /* Per-bin Bessel standardization over [0, T_valid) */
    if (T_valid > 1u) {
        for (uint32_t b = 0; b < 128u; ++b) {
            double mean = 0.0;
            for (uint32_t t = 0; t < T_valid; ++t) mean += out_mel[static_cast<size_t>(t) * 128u + b];
            mean /= static_cast<double>(T_valid);
            double var = 0.0;
            for (uint32_t t = 0; t < T_valid; ++t) {
                double d = out_mel[static_cast<size_t>(t) * 128u + b] - mean;
                var += d * d;
            }
            var /= static_cast<double>(T_valid - 1u);
            const float inv = static_cast<float>(1.0 / (sqrt(var) + 1e-5));
            for (uint32_t t = 0; t < T_valid; ++t) {
                out_mel[static_cast<size_t>(t) * 128u + b] =
                    static_cast<float>(out_mel[static_cast<size_t>(t) * 128u + b] - mean) * inv;
            }
            for (uint32_t t = T_valid; t < T; ++t) out_mel[static_cast<size_t>(t) * 128u + b] = 0.0f;
        }
    }
}

/* Load SentencePiece vocab.txt or tokenizer.vocab and detokenize piece IDs */
static inline std::vector<std::string> be_parakeet_load_vocab(const std::string& model_dir) {
    std::vector<std::string> pieces;
    std::ifstream tv(model_dir + "/tokenizer.vocab");
    if (tv.is_open()) {
        std::string line;
        while (std::getline(tv, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            size_t tab = line.find('\t');
            pieces.push_back(tab == std::string::npos ? line : line.substr(0, tab));
        }
        if (!pieces.empty()) return pieces;
    }
    std::ifstream vt(model_dir + "/vocab.txt");
    if (vt.is_open()) {
        std::string line;
        while (std::getline(vt, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            pieces.push_back(line);
        }
    }
    return pieces;
}

static inline std::string be_parakeet_detokenize(
    const std::vector<std::string>& pieces,
    const std::vector<uint32_t>& ids
) {
    std::string s;
    const std::string sp = "\xE2\x96\x81"; /* UTF-8 '▁' */
    for (uint32_t id : ids) {
        if (id >= pieces.size()) continue;
        std::string p = pieces[id];
        size_t pos = 0;
        while ((pos = p.find(sp, pos)) != std::string::npos) {
            p.replace(pos, sp.size(), " ");
            pos += 1;
        }
        s += p;
    }
    size_t first = s.find_first_not_of(' ');
    return (first == std::string::npos) ? std::string() : s.substr(first);
}

/* Minimal Safetensors F32/BF16/F16 reader for single-file model.safetensors */
struct BeAudioTensor {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t off = 0;
    uint64_t len = 0;
};

struct BeAudioSafetensors {
    FILE* f = nullptr;
    std::unordered_map<std::string, BeAudioTensor> map;
    ~BeAudioSafetensors() { if (f) fclose(f); }

    bool open(const std::string& path) {
        f = fopen(path.c_str(), "rb");
        if (!f) return false;
        uint64_t hl = 0;
        if (fread(&hl, 8, 1, f) != 1 || hl == 0 || hl > 64 * 1024 * 1024) return false;
        std::string hdr(hl, '\0');
        if (fread(hdr.data(), 1, hl, f) != hl) return false;
        const uint64_t base = 8 + hl;

        /* Lightweight scanner for {"tensor_name":{"dtype":"F32","shape":[...],"data_offsets":[s,e]}} */
        size_t pos = 0;
        auto skip_ws = [&]() { while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\n' || hdr[pos] == '\r' || hdr[pos] == '\t' || hdr[pos] == ',')) ++pos; };
        auto read_str = [&](std::string& out) -> bool {
            skip_ws();
            if (pos >= hdr.size() || hdr[pos] != '"') return false;
            ++pos; out.clear();
            while (pos < hdr.size() && hdr[pos] != '"') {
                if (hdr[pos] == '\\' && pos + 1 < hdr.size()) ++pos;
                out.push_back(hdr[pos++]);
            }
            if (pos >= hdr.size()) return false;
            ++pos; return true;
        };
        skip_ws();
        if (pos >= hdr.size() || hdr[pos] != '{') return false;
        ++pos;
        while (pos < hdr.size()) {
            skip_ws();
            if (pos >= hdr.size() || hdr[pos] == '}') break;
            std::string tname;
            if (!read_str(tname)) break;
            skip_ws();
            if (pos >= hdr.size() || hdr[pos] != ':') break;
            ++pos; skip_ws();
            if (pos >= hdr.size() || hdr[pos] != '{') break;
            int depth = 1;
            size_t obj_start = ++pos;
            while (pos < hdr.size() && depth > 0) {
                if (hdr[pos] == '"') {
                    ++pos;
                    while (pos < hdr.size() && hdr[pos] != '"') { if (hdr[pos] == '\\') ++pos; ++pos; }
                } else if (hdr[pos] == '{') ++depth;
                else if (hdr[pos] == '}') --depth;
                ++pos;
            }
            if (tname == "__metadata__") continue;
            std::string sub = hdr.substr(obj_start, (pos - 1) - obj_start);
            BeAudioTensor t;
            size_t dp = sub.find("\"dtype\"");
            if (dp != std::string::npos) {
                size_t q1 = sub.find('"', dp + 7);
                size_t q2 = (q1 != std::string::npos) ? sub.find('"', q1 + 1) : std::string::npos;
                if (q1 != std::string::npos && q2 != std::string::npos) t.dtype = sub.substr(q1 + 1, q2 - q1 - 1);
            }
            size_t sp = sub.find("\"shape\"");
            if (sp != std::string::npos) {
                size_t b1 = sub.find('[', sp), b2 = sub.find(']', sp);
                if (b1 != std::string::npos && b2 != std::string::npos && b2 > b1 + 1) {
                    std::stringstream ss(sub.substr(b1 + 1, b2 - b1 - 1));
                    std::string item;
                    while (std::getline(ss, item, ',')) t.shape.push_back(strtoull(item.c_str(), nullptr, 10));
                }
            }
            size_t op = sub.find("\"data_offsets\"");
            if (op != std::string::npos) {
                size_t b1 = sub.find('[', op), b2 = sub.find(']', op);
                if (b1 != std::string::npos && b2 != std::string::npos) {
                    std::string inner = sub.substr(b1 + 1, b2 - b1 - 1);
                    size_t cm = inner.find(',');
                    if (cm != std::string::npos) {
                        uint64_t s0 = strtoull(inner.substr(0, cm).c_str(), nullptr, 10);
                        uint64_t s1 = strtoull(inner.substr(cm + 1).c_str(), nullptr, 10);
                        t.off = base + s0;
                        t.len = s1 - s0;
                    }
                }
            }
            map[tname] = std::move(t);
        }
        return !map.empty();
    }

    bool read_f32(const std::string& name, std::vector<float>& out) const {
        auto it = map.find(name);
        if (it == map.end()) return false;
        const auto& t = it->second;
        size_t n = 1;
        for (uint64_t d : t.shape) n *= static_cast<size_t>(d);
        out.resize(n);
        if (t.dtype == "F32") {
            fseek(f, static_cast<long>(t.off), SEEK_SET);
            return fread(out.data(), 4, n, f) == n;
        }
        std::vector<uint16_t> tmp(n);
        fseek(f, static_cast<long>(t.off), SEEK_SET);
        if (fread(tmp.data(), 2, n, f) != n) return false;
        if (t.dtype == "BF16") {
            for (size_t i = 0; i < n; ++i) {
                uint32_t bits = static_cast<uint32_t>(tmp[i]) << 16u;
                memcpy(&out[i], &bits, 4);
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                uint16_t h = tmp[i];
                uint32_t s = (h & 0x8000u) << 16u, e = (h >> 10u) & 31u, m = h & 0x3FFu;
                if (e == 0u) {
                    if (m == 0u) {
                        memcpy(&out[i], &s, 4);
                    } else {
                        float val = ldexpf(static_cast<float>(m), -24);
                        out[i] = (s != 0u) ? -val : val;
                    }
                } else {
                    uint32_t fb = (e == 31u)
                        ? (s | 0x7F800000u | (m << 13u))
                        : (s | ((e + 112u) << 23u) | (m << 13u));
                    memcpy(&out[i], &fb, 4);
                }
            }
        }
        return true;
    }
};

/* Parakeet TDT 2-Layer 640-dim LSTM + Joint Duration-Skip Greedy Decoder */
struct BeParakeetTdtDecoder {
    uint32_t vocab_size = 8192;
    uint32_t blank_id = 8192;
    uint32_t pred_h = 640;
    uint32_t joint_h = 640;
    uint32_t joint_out = 8198; /* 8193 token classes + 5 durations [0..4] */
    std::vector<float> embed;  /* [8193, 640] */
    std::vector<float> wx[2], wh[2], bias[2]; /* [2560, 640], [2560] */
    std::vector<float> pred_w, pred_b; /* [640, 640], [640] */
    std::vector<float> jout_w, jout_b; /* [8198, 640], [8198] */

    bool load(const BeAudioSafetensors& st) {
        if (!st.read_f32("decoder.prediction.embed.weight", embed)) return false;
        for (int l = 0; l < 2; ++l) {
            std::string lp = "decoder.prediction.dec_rnn.lstm." + std::to_string(l);
            if (!st.read_f32(lp + ".Wx", wx[l])) return false;
            if (!st.read_f32(lp + ".Wh", wh[l])) return false;
            if (!st.read_f32(lp + ".bias", bias[l])) return false;
        }
        if (!st.read_f32("joint.pred.weight", pred_w)) return false;
        if (!st.read_f32("joint.pred.bias", pred_b)) return false;
        if (!st.read_f32("joint.joint_net.2.weight", jout_w)) return false;
        if (!st.read_f32("joint.joint_net.2.bias", jout_b)) return false;
        joint_out = static_cast<uint32_t>(jout_b.size());
        vocab_size = joint_out - 6u; /* 8198 - 5 durations - 1 blank = 8192 */
        blank_id = vocab_size;
        return true;
    }

    static inline float dot_f32(const float* __restrict__ w, const float* __restrict__ x, uint32_t n) {
#if BE_HAS_HOST_NEON
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
        uint32_t j = 0;
        for (; j + 16u <= n; j += 16u) {
            s0 = vfmaq_f32(s0, vld1q_f32(w + j),       vld1q_f32(x + j));
            s1 = vfmaq_f32(s1, vld1q_f32(w + j + 4u),  vld1q_f32(x + j + 4u));
            s2 = vfmaq_f32(s2, vld1q_f32(w + j + 8u),  vld1q_f32(x + j + 8u));
            s3 = vfmaq_f32(s3, vld1q_f32(w + j + 12u), vld1q_f32(x + j + 12u));
        }
        float acc = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        for (; j < n; ++j) acc = fmaf(w[j], x[j], acc);
        return acc;
#elif BE_HAS_HOST_NEON_ASM
        float acc = 0.0f;
        uint32_t j = 0;
        if (n >= 16u) {
            const uint32_t n16 = n & ~15u;
            const float* wp = w;
            const float* xp = x;
            const float* wend = w + n16;
            float* acc_p = &acc;
            asm volatile(
                "movi v0.4s, #0\n"
                "movi v1.4s, #0\n"
                "movi v2.4s, #0\n"
                "movi v3.4s, #0\n"
                "1:\n"
                "ldp q4, q5, [%[wp]], #32\n"
                "ldp q6, q7, [%[wp]], #32\n"
                "ldp q16, q17, [%[xp]], #32\n"
                "ldp q18, q19, [%[xp]], #32\n"
                "fmla v0.4s, v4.4s, v16.4s\n"
                "fmla v1.4s, v5.4s, v17.4s\n"
                "fmla v2.4s, v6.4s, v18.4s\n"
                "fmla v3.4s, v7.4s, v19.4s\n"
                "cmp %[wp], %[wend]\n"
                "b.lo 1b\n"
                "fadd v0.4s, v0.4s, v1.4s\n"
                "fadd v2.4s, v2.4s, v3.4s\n"
                "fadd v0.4s, v0.4s, v2.4s\n"
                "faddp v0.4s, v0.4s, v0.4s\n"
                "faddp s0, v0.2s\n"
                "str s0, [%[acc_p]]\n"
                : [wp] "+r"(wp), [xp] "+r"(xp)
                : [wend] "r"(wend), [acc_p] "r"(acc_p)
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                  "v16", "v17", "v18", "v19", "cc", "memory"
            );
            j = n16;
        }
        for (; j < n; ++j) acc = fmaf(w[j], x[j], acc);
        return acc;
#else
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        uint32_t j = 0;
        for (; j + 8u <= n; j += 8u) {
            s0 = fmaf(w[j],      x[j],      s0); s1 = fmaf(w[j + 1u], x[j + 1u], s1);
            s2 = fmaf(w[j + 2u], x[j + 2u], s2); s3 = fmaf(w[j + 3u], x[j + 3u], s3);
            s4 = fmaf(w[j + 4u], x[j + 4u], s4); s5 = fmaf(w[j + 5u], x[j + 5u], s5);
            s6 = fmaf(w[j + 6u], x[j + 6u], s6); s7 = fmaf(w[j + 7u], x[j + 7u], s7);
        }
        float acc = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
        for (; j < n; ++j) acc = fmaf(w[j], x[j], acc);
        return acc;
#endif
    }

    static inline void dot4_f32(
        const float* __restrict__ w0, const float* __restrict__ w1,
        const float* __restrict__ w2, const float* __restrict__ w3,
        const float* __restrict__ x, uint32_t n, float out[4]
    ) {
#if BE_HAS_HOST_NEON
        float32x4_t a0 = vdupq_n_f32(0.0f), b0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
        uint32_t j = 0;
        for (; j + 8u <= n; j += 8u) {
            float32x4_t xv0 = vld1q_f32(x + j), xv1 = vld1q_f32(x + j + 4u);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + j), xv0); b0 = vfmaq_f32(b0, vld1q_f32(w0 + j + 4u), xv1);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + j), xv0); b1 = vfmaq_f32(b1, vld1q_f32(w1 + j + 4u), xv1);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + j), xv0); b2 = vfmaq_f32(b2, vld1q_f32(w2 + j + 4u), xv1);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + j), xv0); b3 = vfmaq_f32(b3, vld1q_f32(w3 + j + 4u), xv1);
        }
        out[0] = vaddvq_f32(vaddq_f32(a0, b0));
        out[1] = vaddvq_f32(vaddq_f32(a1, b1));
        out[2] = vaddvq_f32(vaddq_f32(a2, b2));
        out[3] = vaddvq_f32(vaddq_f32(a3, b3));
        for (; j < n; ++j) {
            out[0] = fmaf(w0[j], x[j], out[0]);
            out[1] = fmaf(w1[j], x[j], out[1]);
            out[2] = fmaf(w2[j], x[j], out[2]);
            out[3] = fmaf(w3[j], x[j], out[3]);
        }
#elif BE_HAS_HOST_NEON_ASM
        out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 0.0f;
        uint32_t j = 0;
        if (n >= 8u) {
            const uint32_t n8 = n & ~7u;
            const float* wp0 = w0;
            const float* wp1 = w1;
            const float* wp2 = w2;
            const float* wp3 = w3;
            const float* xp = x;
            const float* xend = x + n8;
            float* outp = out;
            asm volatile(
                "movi v0.4s, #0\n"
                "movi v1.4s, #0\n"
                "movi v2.4s, #0\n"
                "movi v3.4s, #0\n"
                "movi v4.4s, #0\n"
                "movi v5.4s, #0\n"
                "movi v6.4s, #0\n"
                "movi v7.4s, #0\n"
                "1:\n"
                "ldp q16, q17, [%[xp]], #32\n"
                "ldp q18, q19, [%[wp0]], #32\n"
                "ldp q20, q21, [%[wp1]], #32\n"
                "fmla v0.4s, v18.4s, v16.4s\n"
                "fmla v1.4s, v19.4s, v17.4s\n"
                "ldp q22, q23, [%[wp2]], #32\n"
                "fmla v2.4s, v20.4s, v16.4s\n"
                "fmla v3.4s, v21.4s, v17.4s\n"
                "ldp q24, q25, [%[wp3]], #32\n"
                "fmla v4.4s, v22.4s, v16.4s\n"
                "fmla v5.4s, v23.4s, v17.4s\n"
                "fmla v6.4s, v24.4s, v16.4s\n"
                "fmla v7.4s, v25.4s, v17.4s\n"
                "cmp %[xp], %[xend]\n"
                "b.lo 1b\n"
                "fadd v0.4s, v0.4s, v1.4s\n"
                "fadd v2.4s, v2.4s, v3.4s\n"
                "fadd v4.4s, v4.4s, v5.4s\n"
                "fadd v6.4s, v6.4s, v7.4s\n"
                "faddp v0.4s, v0.4s, v2.4s\n"
                "faddp v4.4s, v4.4s, v6.4s\n"
                "faddp v0.4s, v0.4s, v4.4s\n"
                "str q0, [%[outp]]\n"
                : [wp0] "+r"(wp0), [wp1] "+r"(wp1), [wp2] "+r"(wp2), [wp3] "+r"(wp3), [xp] "+r"(xp)
                : [xend] "r"(xend), [outp] "r"(outp)
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                  "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
                  "cc", "memory"
            );
            j = n8;
        }
        for (; j < n; ++j) {
            out[0] = fmaf(w0[j], x[j], out[0]);
            out[1] = fmaf(w1[j], x[j], out[1]);
            out[2] = fmaf(w2[j], x[j], out[2]);
            out[3] = fmaf(w3[j], x[j], out[3]);
        }
#else
        float a0 = 0.0f, b0 = 0.0f, c0 = 0.0f, d0 = 0.0f;
        float a1 = 0.0f, b1 = 0.0f, c1 = 0.0f, d1 = 0.0f;
        float a2 = 0.0f, b2 = 0.0f, c2 = 0.0f, d2 = 0.0f;
        float a3 = 0.0f, b3 = 0.0f, c3 = 0.0f, d3 = 0.0f;
        uint32_t j = 0;
        for (; j + 4u <= n; j += 4u) {
            const float x0 = x[j], x1 = x[j + 1u], x2 = x[j + 2u], x3 = x[j + 3u];
            a0 = fmaf(w0[j], x0, a0); b0 = fmaf(w0[j + 1u], x1, b0); c0 = fmaf(w0[j + 2u], x2, c0); d0 = fmaf(w0[j + 3u], x3, d0);
            a1 = fmaf(w1[j], x0, a1); b1 = fmaf(w1[j + 1u], x1, b1); c1 = fmaf(w1[j + 2u], x2, c1); d1 = fmaf(w1[j + 3u], x3, d1);
            a2 = fmaf(w2[j], x0, a2); b2 = fmaf(w2[j + 1u], x1, b2); c2 = fmaf(w2[j + 2u], x2, c2); d2 = fmaf(w2[j + 3u], x3, d2);
            a3 = fmaf(w3[j], x0, a3); b3 = fmaf(w3[j + 1u], x1, b3); c3 = fmaf(w3[j + 2u], x2, c3); d3 = fmaf(w3[j + 3u], x3, d3);
        }
        out[0] = (a0 + b0) + (c0 + d0);
        out[1] = (a1 + b1) + (c1 + d1);
        out[2] = (a2 + b2) + (c2 + d2);
        out[3] = (a3 + b3) + (c3 + d3);
        for (; j < n; ++j) {
            out[0] = fmaf(w0[j], x[j], out[0]);
            out[1] = fmaf(w1[j], x[j], out[1]);
            out[2] = fmaf(w2[j], x[j], out[2]);
            out[3] = fmaf(w3[j], x[j], out[3]);
        }
#endif
    }

    void lstm_step(int l, const float* x, float* h, float* c, float* gates) const {
        const uint32_t H = pred_h, G = 4u * H;
        uint32_t g = 0;
        for (; g + 4u <= G; g += 4u) {
            const size_t base = static_cast<size_t>(g) * H;
            float dx[4], dh[4];
            dot4_f32(&wx[l][base], &wx[l][base + H], &wx[l][base + 2u * H], &wx[l][base + 3u * H], x, H, dx);
            dot4_f32(&wh[l][base], &wh[l][base + H], &wh[l][base + 2u * H], &wh[l][base + 3u * H], h, H, dh);
            gates[g + 0u] = bias[l][g + 0u] + dx[0] + dh[0];
            gates[g + 1u] = bias[l][g + 1u] + dx[1] + dh[1];
            gates[g + 2u] = bias[l][g + 2u] + dx[2] + dh[2];
            gates[g + 3u] = bias[l][g + 3u] + dx[3] + dh[3];
        }
        for (; g < G; ++g) {
            const float* wxr = &wx[l][static_cast<size_t>(g) * H];
            const float* whr = &wh[l][static_cast<size_t>(g) * H];
            gates[g] = bias[l][g] + dot_f32(wxr, x, H) + dot_f32(whr, h, H);
        }
        auto sig = [](float v) -> float { return 1.0f / (1.0f + expf(-v)); };
        for (uint32_t j = 0; j < H; ++j) {
            float gi = sig(gates[j]);
            float gf = sig(gates[H + j]);
            float gg = tanhf(gates[2u * H + j]);
            float go = sig(gates[3u * H + j]);
            c[j] = gf * c[j] + gi * gg;
            h[j] = go * tanhf(c[j]);
        }
    }

    /* Decode pre-projected encoder representations enc_proj [valid_rows, 640] */
    std::vector<uint32_t> decode(const float* enc_proj, uint32_t valid_rows) const {
        std::vector<float> h0(pred_h, 0.0f), c0(pred_h, 0.0f), h1(pred_h, 0.0f), c1(pred_h, 0.0f);
        std::vector<float> pred_proj(joint_h, 0.0f);
        std::vector<float> inp(pred_h, 0.0f);
        std::vector<float> gates(4u * pred_h, 0.0f);

        auto step_pred = [&](int32_t tok_id) {
            if (tok_id >= 0 && static_cast<uint32_t>(tok_id) < vocab_size) {
                memcpy(inp.data(), &embed[static_cast<size_t>(tok_id) * pred_h], pred_h * 4);
            } else {
                memset(inp.data(), 0, pred_h * 4);
            }
            lstm_step(0, inp.data(), h0.data(), c0.data(), gates.data());
            lstm_step(1, h0.data(), h1.data(), c1.data(), gates.data());
            uint32_t o = 0;
            for (; o + 4u <= joint_h; o += 4u) {
                const size_t base = static_cast<size_t>(o) * pred_h;
                float d4[4];
                dot4_f32(&pred_w[base], &pred_w[base + pred_h],
                         &pred_w[base + 2u * pred_h], &pred_w[base + 3u * pred_h],
                         h1.data(), pred_h, d4);
                pred_proj[o + 0u] = pred_b[o + 0u] + d4[0];
                pred_proj[o + 1u] = pred_b[o + 1u] + d4[1];
                pred_proj[o + 2u] = pred_b[o + 2u] + d4[2];
                pred_proj[o + 3u] = pred_b[o + 3u] + d4[3];
            }
            for (; o < joint_h; ++o) {
                const float* wr = &pred_w[static_cast<size_t>(o) * pred_h];
                pred_proj[o] = pred_b[o] + dot_f32(wr, h1.data(), pred_h);
            }
        };

        /* Initial SOS blank pass (zero vector when blank_as_pad == true) */
        step_pred(-1);

        std::vector<uint32_t> tokens;
        std::vector<float> jh(joint_h);
        const uint32_t n_tok_classes = vocab_size + 1u; /* 8193 */
        const uint32_t n_dur = joint_out - n_tok_classes; /* 5 */
        uint32_t t = 0, sym_on_t = 0;

        while (t < valid_rows) {
            const float* et = enc_proj + static_cast<size_t>(t) * joint_h;
            for (uint32_t j = 0; j < joint_h; ++j) {
                float s = et[j] + pred_proj[j];
                jh[j] = (s > 0.0f) ? s : 0.0f; /* ReLU */
            }
            uint32_t best_tok = blank_id;
            float best_tok_v = -1e30f;
            uint32_t k = 0;
            for (; k + 4u <= n_tok_classes; k += 4u) {
                const size_t base = static_cast<size_t>(k) * joint_h;
                float d4[4];
                dot4_f32(&jout_w[base], &jout_w[base + joint_h],
                         &jout_w[base + 2u * joint_h], &jout_w[base + 3u * joint_h],
                         jh.data(), joint_h, d4);
                for (uint32_t u = 0; u < 4u; ++u) {
                    float acc = jout_b[k + u] + d4[u];
                    if (acc > best_tok_v) { best_tok_v = acc; best_tok = k + u; }
                }
            }
            for (; k < n_tok_classes; ++k) {
                float acc = jout_b[k] + dot_f32(&jout_w[static_cast<size_t>(k) * joint_h], jh.data(), joint_h);
                if (acc > best_tok_v) { best_tok_v = acc; best_tok = k; }
            }
            uint32_t best_dur = 1u;
            float best_dur_v = -1e30f;
            for (uint32_t d = 0; d < n_dur; ++d) {
                const float* wr = &jout_w[static_cast<size_t>(n_tok_classes + d) * joint_h];
                float acc = jout_b[n_tok_classes + d] + dot_f32(wr, jh.data(), joint_h);
                if (acc > best_dur_v) { best_dur_v = acc; best_dur = d; }
            }

            if (best_tok == blank_id) {
                t += std::max(1u, best_dur);
                sym_on_t = 0;
            } else {
                tokens.push_back(best_tok);
                step_pred(static_cast<int32_t>(best_tok));
                if (best_dur > 0u) {
                    t += best_dur;
                    sym_on_t = 0;
                } else {
                    ++sym_on_t;
                    if (sym_on_t >= 10u) { ++t; sym_on_t = 0; }
                }
            }
        }
        return tokens;
    }
};

#endif /* BLOODENGINE_PARAKEET_COMMON_H */
