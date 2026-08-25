#include "token2wav-impl.h"
#include "token2wav-profile.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {


bool file_exists(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    return (bool) f;
}

// pcm转wav
bool write_wav_mono_i16(const std::string & path, const std::vector<float> & wave_bt, int sample_rate) {
    const int16_t num_channels    = 1;
    const int16_t bits_per_sample = 16;
    const int16_t block_align     = num_channels * (bits_per_sample / 8);
    const int32_t byte_rate       = sample_rate * block_align;

    std::vector<int16_t> pcm((size_t) wave_bt.size());
    for (size_t i = 0; i < wave_bt.size(); ++i) {
        float x = wave_bt[i];
        if (!std::isfinite(x)) {
            x = 0.0f;
        }
        x = std::max(-1.0f, std::min(1.0f, x));
        const float y = x * 32767.0f;
        if (y >= 32767.0f) {
            pcm[i] = (int16_t) 32767;
        } else if (y <= -32768.0f) {
            pcm[i] = (int16_t) -32768;
        } else {
            pcm[i] = (int16_t) (y);
        }
    }

    const uint32_t data_bytes = (uint32_t) (pcm.size() * sizeof(int16_t));
    const uint32_t riff_size  = 36u + data_bytes;

    std::ofstream out(path, std::ios::binary);
    if (!out) {
        return false;
    }

    out.write("RIFF", 4);
    out.write(reinterpret_cast<const char *>(&riff_size), 4);
    out.write("WAVE", 4);

    out.write("fmt ", 4);
    const uint32_t fmt_size     = 16;
    const uint16_t audio_format = 1;  // PCM 格式
    out.write(reinterpret_cast<const char *>(&fmt_size), 4);
    out.write(reinterpret_cast<const char *>(&audio_format), 2);
    out.write(reinterpret_cast<const char *>(&num_channels), 2);
    out.write(reinterpret_cast<const char *>(&sample_rate), 4);
    out.write(reinterpret_cast<const char *>(&byte_rate), 4);
    out.write(reinterpret_cast<const char *>(&block_align), 2);
    out.write(reinterpret_cast<const char *>(&bits_per_sample), 2);

    out.write("data", 4);
    out.write(reinterpret_cast<const char *>(&data_bytes), 4);
    out.write(reinterpret_cast<const char *>(pcm.data()), (std::streamsize) data_bytes);
    return true;
}

bool ensure_dir(const std::string & dir) {
    if (dir.empty()) {
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(dir), ec);
    return !ec;
}

std::string parent_dir_of(const std::string & path) {
    const auto p = std::filesystem::path(path).parent_path();
    return p.empty() ? std::string() : p.string();
}

std::string env_or(const char * name, const std::string & fallback) {
    const char * value = std::getenv(name);
    return value && *value ? std::string(value) : fallback;
}

int env_int(const char * name, int fallback, int minimum) {
    const std::string value = env_or(name, std::to_string(fallback));
    char *            end   = nullptr;
    const long        parsed = std::strtol(value.c_str(), &end, 10);
    return end && *end == '\0' && parsed >= minimum ? (int) parsed : fallback;
}

struct BenchmarkConfig {
    std::string model_dir;
    std::string device_token2mel;
    std::string device_vocoder;
    std::string scenario;
    std::string output;
    std::string output_path;
    std::string result_jsonl;
    std::string run_tag;
    int         n_timesteps = 5;
    int         warmup      = 10;
    int         measure     = 100;
    int         repeat      = 1;
    int         final_tokens = -1;
};

BenchmarkConfig load_config() {
    BenchmarkConfig config;
    config.model_dir       = env_or("OMNI_T2W_MODEL_DIR", "./tools/omni/convert/gguf/token2wav-gguf");
    config.device_token2mel = env_or("OMNI_T2W_DEVICE", "gpu");
#if defined(__APPLE__)
    config.device_vocoder = env_or("OMNI_VOC_DEVICE", "cpu");
#else
    config.device_vocoder = env_or("OMNI_VOC_DEVICE", config.device_token2mel);
#endif
    config.scenario      = env_or("OMNI_T2W_SCENARIO", "steady");
    config.output        = env_or("OMNI_T2W_OUTPUT", "none");
    config.output_path   = env_or("OMNI_T2W_OUT_PATH", env_or("OMNI_T2W_OUT_WAV", "/tmp/token2wav-example.wav"));
    config.result_jsonl  = env_or("OMNI_T2W_RESULT_JSONL", "");
    config.run_tag       = env_or("OMNI_T2W_RUN_TAG", "default");
    config.n_timesteps   = env_int("OMNI_T2W_N_TIMESTEPS", 5, 1);
    config.warmup        = env_int("OMNI_T2W_WARMUP", 10, 0);
    config.measure       = env_int("OMNI_T2W_MEASURE", 100, 1);
    config.repeat        = env_int("OMNI_T2W_REPEAT", 1, 1);
    config.final_tokens  = env_int("OMNI_T2W_FINAL_TOKENS", -1, 0);
    if (config.final_tokens > 27) {
        config.final_tokens = -1;
    }
    return config;
}

std::vector<int32_t> base_tokens() {
    return {
        1493, 4299, 4218, 2049, 528,  2752, 4850, 4569, 4575, 6372, 2127, 4068, 2312, 4993, 4769, 2300,
        226,  2175, 2160, 2152, 6311, 6065, 4859, 5102, 4615, 6534, 6426, 1763, 2249, 2209, 5938, 1725,
        6048, 3816, 6058, 958,  63,   4460, 5914, 2379, 735,  5319, 4593, 2328, 890,  35,   751,  1483,
        1484, 1483, 2112, 303,  4753, 2301, 5507, 5588, 5261, 5744, 5501, 2341, 2001, 2252, 2344, 1860,
        2031, 414,  4366, 4366, 6059, 5300, 4814, 5092, 5100, 1923, 3054, 4320, 4296, 2148, 4371, 5831,
        5084, 5027, 4946, 4946, 2678, 575,  575,  521,  518,  638,  1367, 2804, 3402, 4299,
    };
}

std::vector<int32_t> token_window(const std::vector<int32_t> & tokens, int64_t offset, int count) {
    std::vector<int32_t> window;
    window.reserve((size_t) count);
    for (int index = 0; index < count; ++index) {
        window.push_back(tokens[(size_t) ((offset + index) % (int64_t) tokens.size())]);
    }
    return window;
}

std::string hash_tokens(const std::vector<int32_t> & tokens) {
    uint64_t hash = 1469598103934665603ULL;
    for (int32_t token : tokens) {
        uint32_t value = (uint32_t) token;
        for (int byte = 0; byte < 4; ++byte) {
            hash ^= (value >> (byte * 8)) & 0xffU;
            hash *= 1099511628211ULL;
        }
    }
    std::ostringstream stream;
    stream << std::hex << std::setfill('0') << std::setw(16) << hash;
    return stream.str();
}

std::unique_ptr<omni::flow::Token2WavSession> create_session(const BenchmarkConfig & config) {
    auto session = std::make_unique<omni::flow::Token2WavSession>();
    const std::string prefix = config.model_dir + "/";
    if (!session->init_from_prompt_cache_gguf(prefix + "encoder.gguf", prefix + "flow_matching.gguf",
                                              prefix + "flow_extra.gguf", prefix + "prompt_cache.gguf",
                                              prefix + "hifigan2.gguf", config.device_token2mel,
                                              config.device_vocoder, config.n_timesteps, 1.0f, "")) {
        return nullptr;
    }
    return session;
}

struct OutputCollector {
    bool               keep = false;
    int64_t            samples = 0;
    uint64_t           checksum = 1469598103934665603ULL;
    std::vector<float> wave;

    void consume(const float * pcm, int64_t count) {
        samples += count;
        for (int64_t index = 0; index < count; ++index) {
            uint32_t bits = 0;
            std::memcpy(&bits, pcm + index, sizeof(bits));
            checksum ^= bits;
            checksum *= 1099511628211ULL;
        }
        if (keep) {
            wave.insert(wave.end(), pcm, pcm + count);
        }
    }
};

bool write_f32(const std::string & path, const std::vector<float> & wave) {
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char *>(wave.data()), (std::streamsize) (wave.size() * sizeof(float)));
    return output.good();
}

}  // namespace

int main() {
#if defined(_WIN32)
    if (!std::getenv("OMNI_T2W_PROFILE")) {
        _putenv_s("OMNI_T2W_PROFILE", "1");
    }
#else
    if (!std::getenv("OMNI_T2W_PROFILE")) {
        setenv("OMNI_T2W_PROFILE", "1", 0);
    }
#endif
    using clock = std::chrono::steady_clock;
    const auto      program_start = clock::now();
    BenchmarkConfig config        = load_config();
    const int       sample_rate   = omni::flow::Token2Wav::kSampleRate;

    if (config.scenario != "steady" && config.scenario != "first" &&
        config.scenario != "final" && config.scenario != "full") {
        std::fprintf(stderr, "invalid OMNI_T2W_SCENARIO: %s\n", config.scenario.c_str());
        return 2;
    }
    if (config.output != "none" && config.output != "f32" && config.output != "wav") {
        std::fprintf(stderr, "invalid OMNI_T2W_OUTPUT: %s\n", config.output.c_str());
        return 2;
    }
    if (!file_exists(config.model_dir + "/prompt_cache.gguf")) {
        std::fprintf(stderr, "prompt_cache.gguf not found under: %s\n", config.model_dir.c_str());
        return 2;
    }
    for (const std::string & path : { config.result_jsonl, config.output == "none" ? "" : config.output_path }) {
        const std::string parent = parent_dir_of(path);
        if (!parent.empty() && !ensure_dir(parent)) {
            std::fprintf(stderr, "failed to create output directory: %s\n", parent.c_str());
            return 2;
        }
    }
    if (!config.result_jsonl.empty()) {
        std::FILE * result = std::fopen(config.result_jsonl.c_str(), "wb");
        if (!result || std::fclose(result) != 0) {
            std::fprintf(stderr, "failed to initialize JSONL: %s\n", config.result_jsonl.c_str());
            return 2;
        }
    }

    std::vector<int32_t> tokens = base_tokens();
    OutputCollector      output;
    output.keep = config.output != "none";
    if (output.keep) {
        output.wave.reserve((size_t) config.measure * (size_t) sample_rate);
    }

    int64_t measured_call_id = 0;
    std::vector<omni::flow::profile::WindowResult> results;
    results.reserve((size_t) config.measure);
    auto invoke = [&](omni::flow::Token2WavSession & session, const std::vector<int32_t> & input,
                      bool is_final, const char * kind, bool measured) {
        const int64_t samples_before = output.samples;
        const auto    start          = clock::now();
        const bool ok = session.feed_window(input, is_final, [&](const float * pcm, int64_t count) {
            if (measured) {
                output.consume(pcm, count);
            }
        });
        const double elapsed_ms = std::chrono::duration<double, std::milli>(clock::now() - start).count();
        if (!ok) {
            return false;
        }
        if (!measured) {
            return true;
        }

        double compute_ms = elapsed_ms;
        (void) omni::flow::profile::last_stage_ms("total", compute_ms);
        omni::flow::profile::WindowResult result;
        result.run_tag       = config.run_tag;
        result.scenario      = config.scenario;
        result.kind          = kind;
        result.input_hash    = hash_tokens(input);
        result.seed          = 42;
        result.call_id       = measured_call_id++;
        result.token_count   = (int32_t) input.size();
        result.is_final      = is_final;
        result.compute_ms    = compute_ms;
        result.audio_samples = output.samples - samples_before;
        result.sample_rate   = sample_rate;
        results.push_back(std::move(result));
        return true;
    };

    omni::flow::profile::set_measurement_enabled(false);
    const int total_runs = config.warmup + config.measure;
    bool      ok         = true;

    if (config.scenario == "steady") {
        auto session = create_session(config);
        if (!session) {
            std::fprintf(stderr, "init_from_prompt_cache_gguf failed\n");
            return 3;
        }
        for (int index = 0; index < total_runs && ok; ++index) {
            if (index == config.warmup) {
                omni::flow::profile::reset_measurement();
                omni::flow::profile::set_measurement_enabled(true);
            }
            const auto window = token_window(tokens, (int64_t) index * 25, 28);
            ok = invoke(*session, window, false, index == 0 ? "first" : "steady", index >= config.warmup);
        }
    } else if (config.scenario == "first") {
        for (int index = 0; index < total_runs && ok; ++index) {
            if (index == config.warmup) {
                omni::flow::profile::reset_measurement();
            }
            omni::flow::profile::set_measurement_enabled(index >= config.warmup);
            auto session = create_session(config);
            if (!session) {
                ok = false;
                break;
            }
            ok = invoke(*session, token_window(tokens, 0, 28), false, "first", index >= config.warmup);
        }
    } else if (config.scenario == "final") {
        for (int index = 0; index < total_runs && ok; ++index) {
            if (index == config.warmup) {
                omni::flow::profile::reset_measurement();
            }
            const bool measured = index >= config.warmup;
            omni::flow::profile::set_measurement_enabled(measured);
            auto session = create_session(config);
            if (!session) {
                ok = false;
                break;
            }
            const int sequence_index = measured ? index - config.warmup : index;
            const int tail_count = config.final_tokens >= 0 ? config.final_tokens : sequence_index % 28;
            ok = invoke(*session, token_window(tokens, 0, tail_count), true, "final", measured);
        }
    } else {
        std::vector<int32_t> full_tokens;
        full_tokens.reserve(tokens.size() * (size_t) config.repeat);
        for (int repeat = 0; repeat < config.repeat; ++repeat) {
            full_tokens.insert(full_tokens.end(), tokens.begin(), tokens.end());
        }
        for (int run = 0; run < total_runs && ok; ++run) {
            if (run == config.warmup) {
                omni::flow::profile::reset_measurement();
            }
            const bool measured = run >= config.warmup;
            omni::flow::profile::set_measurement_enabled(measured);
            auto session = create_session(config);
            if (!session) {
                ok = false;
                break;
            }
            int64_t position = 0;
            while (position + 28 <= (int64_t) full_tokens.size() && ok) {
                std::vector<int32_t> window(full_tokens.begin() + position, full_tokens.begin() + position + 28);
                ok = invoke(*session, window, false, position == 0 ? "first" : "steady", measured);
                position += 25;
            }
            std::vector<int32_t> tail;
            if (position < (int64_t) full_tokens.size()) {
                tail.assign(full_tokens.begin() + position, full_tokens.end());
            }
            if (ok) {
                ok = invoke(*session, tail, true, "final", measured);
            }
        }
    }

    if (!ok) {
        std::fprintf(stderr, "token2wav benchmark inference failed\n");
        return 4;
    }
    const auto write_start = clock::now();
    for (const auto & result : results) {
        if (!omni::flow::profile::append_window_jsonl(config.result_jsonl, result)) {
            std::fprintf(stderr, "failed to append JSONL: %s\n", config.result_jsonl.c_str());
            return 5;
        }
    }
    if (config.output == "f32" && !write_f32(config.output_path, output.wave)) {
        std::fprintf(stderr, "failed to write F32 output: %s\n", config.output_path.c_str());
        return 5;
    }
    if (config.output == "wav" && !write_wav_mono_i16(config.output_path, output.wave, sample_rate)) {
        std::fprintf(stderr, "failed to write WAV output: %s\n", config.output_path.c_str());
        return 5;
    }
    const double write_ms = std::chrono::duration<double, std::milli>(clock::now() - write_start).count();
    const double total_ms = std::chrono::duration<double, std::milli>(clock::now() - program_start).count();
    std::fprintf(stderr,
                 "[benchmark] scenario=%s warmup=%d measure=%d calls=%lld samples=%lld checksum=%016llx write=%.3fms total=%.3fms\n",
                 config.scenario.c_str(), config.warmup, config.measure, (long long) measured_call_id,
                 (long long) output.samples, (unsigned long long) output.checksum, write_ms, total_ms);
    return 0;
}
