#include "dots_tts_debug.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void usage() {
    std::cerr
        << "usage: dots-tts-fm-assembly-fixture --model PATH --hidden-projected IN.f32 "
        << "--null-hidden-projected IN.f32 --history-projected IN.f32 --history-frames N "
        << "--max-audio-patches N --out-prefix PREFIX [--optimized] [options]\n"
        << "\n"
        << "options:\n"
        << "  --backend NAME          backend name, default cpu\n"
        << "  --threads N             CPU thread count, default 4\n"
        << "  --device N              backend device index, default 0\n";
}

std::string require_value(int & i, const int argc, char ** argv, const std::string & flag) {
    if (i + 1 >= argc) {
        throw std::runtime_error("missing value for " + flag);
    }
    return argv[++i];
}

template <typename T>
std::vector<T> read_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open input file: " + path);
    }
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size < 0 || size % static_cast<std::streamoff>(sizeof(T)) != 0) {
        throw std::runtime_error("input file element size mismatch: " + path);
    }
    in.seekg(0, std::ios::beg);
    std::vector<T> values(static_cast<size_t>(size) / sizeof(T));
    if (!values.empty()) {
        in.read(reinterpret_cast<char *>(values.data()), static_cast<std::streamsize>(size));
        if (!in) {
            throw std::runtime_error("failed to read input file: " + path);
        }
    }
    return values;
}

template <typename T>
void write_file(const std::string & path, const std::vector<T> & values) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("failed to open output file: " + path);
    }
    if (!values.empty()) {
        out.write(reinterpret_cast<const char *>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(T)));
        if (!out) {
            throw std::runtime_error("failed to write output file: " + path);
        }
    }
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string hidden_projected_path;
    std::string null_hidden_projected_path;
    std::string history_projected_path;
    std::string out_prefix;
    int64_t history_frames = -1;
    int64_t max_audio_patches = 0;
    dots_tts::RuntimeOptions options;
    dots_tts::FmAssemblyDebugInput input;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                usage();
                return 0;
            } else if (arg == "--model") {
                model_path = require_value(i, argc, argv, arg);
            } else if (arg == "--hidden-projected") {
                hidden_projected_path = require_value(i, argc, argv, arg);
            } else if (arg == "--null-hidden-projected") {
                null_hidden_projected_path = require_value(i, argc, argv, arg);
            } else if (arg == "--history-projected") {
                history_projected_path = require_value(i, argc, argv, arg);
            } else if (arg == "--history-frames") {
                history_frames = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--max-audio-patches") {
                max_audio_patches = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--out-prefix") {
                out_prefix = require_value(i, argc, argv, arg);
            } else if (arg == "--optimized") {
                input.optimized = true;
            } else if (arg == "--backend") {
                options.backend = require_value(i, argc, argv, arg);
            } else if (arg == "--threads") {
                options.threads = std::stoi(require_value(i, argc, argv, arg));
            } else if (arg == "--device") {
                options.device = std::stoi(require_value(i, argc, argv, arg));
            } else {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }
        if (model_path.empty() || hidden_projected_path.empty() || null_hidden_projected_path.empty()
            || history_projected_path.empty() || out_prefix.empty() || history_frames < 0 || max_audio_patches <= 0) {
            usage();
            return 2;
        }

        input.hidden_projected = read_file<float>(hidden_projected_path);
        input.null_hidden_projected = read_file<float>(null_hidden_projected_path);
        input.history_projected = read_file<float>(history_projected_path);
        input.history_frames = history_frames;
        input.max_audio_patch_count = max_audio_patches;

        dots_tts::DotsTtsRuntime runtime(model_path, options);
        const dots_tts::FmAssemblyDebugOutput out = dots_tts::debug::fm_assemble_from_projected(runtime, input);
        write_file<float>(out_prefix + ".input_sequence.f32", out.input_sequence);
        write_file<float>(out_prefix + ".cfg_sequence.f32", out.cfg_sequence);
        write_file<uint8_t>(out_prefix + ".attention_mask.u8", out.attention_mask);
        write_file<int32_t>(out_prefix + ".positions.i32", out.positions);
        write_file<int64_t>(
            out_prefix + ".shape.i64",
            {out.seq_len, out.total_len, out.history_bucket_capacity});
        std::cerr << "wrote FM assembly fixture output\n"
                  << "  seq_len: " << out.seq_len << "\n"
                  << "  total_len: " << out.total_len << "\n"
                  << "  history_bucket_capacity: " << out.history_bucket_capacity << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "dots-tts-fm-assembly-fixture: " << ex.what() << "\n";
        return 1;
    }
}
