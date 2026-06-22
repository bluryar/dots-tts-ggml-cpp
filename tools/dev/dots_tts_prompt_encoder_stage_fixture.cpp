#include "dots_tts_debug.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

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

void usage() {
    std::cerr
        << "usage: dots-tts-prompt-encoder-stage-fixture --model PATH --input IN.f32 "
        << "--stage-index N --frames N --out OUT.f32 --meta OUT.i64 [options]\n";
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string input_path;
    std::string out_path;
    std::string meta_path;
    int stage_index = 0;
    int64_t frames = 0;
    dots_tts::RuntimeOptions options;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                usage();
                return 0;
            } else if (arg == "--model") {
                model_path = require_value(i, argc, argv, arg);
            } else if (arg == "--input") {
                input_path = require_value(i, argc, argv, arg);
            } else if (arg == "--stage-index") {
                stage_index = std::stoi(require_value(i, argc, argv, arg));
            } else if (arg == "--frames") {
                frames = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--out") {
                out_path = require_value(i, argc, argv, arg);
            } else if (arg == "--meta") {
                meta_path = require_value(i, argc, argv, arg);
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
        if (model_path.empty() || input_path.empty() || out_path.empty() || meta_path.empty() || frames <= 0) {
            usage();
            return 2;
        }
        dots_tts::DotsTtsRuntime runtime(model_path, options);
        const std::vector<float> values = read_file<float>(input_path);
        int64_t out_frames = 0;
        const std::vector<float> out = dots_tts::debug::prompt_encoder_stage(runtime, values, stage_index, frames, &out_frames);
        write_file<float>(out_path, out);
        write_file<int64_t>(meta_path, {out_frames});
        std::cerr << "wrote prompt encoder stage fixture output\n"
                  << "  stage_index: " << stage_index << "\n"
                  << "  frames: " << frames << "\n"
                  << "  out_frames: " << out_frames << "\n"
                  << "  output_values: " << out.size() << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "dots-tts-prompt-encoder-stage-fixture: " << ex.what() << "\n";
        return 1;
    }
}
