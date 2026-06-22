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
        << "usage: dots-tts-campplus-camdense-block-fixture --model PATH --input IN.f32 "
        << "--frames N --in-channels N --block NAME --layers N --out OUT.f32 [options]\n"
        << "\n"
        << "options:\n"
        << "  --dilation N            local Conv1d dilation, default 1\n"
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
    std::string input_path;
    std::string out_path;
    std::string block_name = "block1";
    int64_t frames = 0;
    int64_t in_channels = 0;
    int layers = 12;
    int dilation = 1;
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
            } else if (arg == "--frames") {
                frames = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--in-channels") {
                in_channels = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--block") {
                block_name = require_value(i, argc, argv, arg);
            } else if (arg == "--layers") {
                layers = std::stoi(require_value(i, argc, argv, arg));
            } else if (arg == "--dilation") {
                dilation = std::stoi(require_value(i, argc, argv, arg));
            } else if (arg == "--out") {
                out_path = require_value(i, argc, argv, arg);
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
        if (model_path.empty() || input_path.empty() || out_path.empty() || frames <= 0 || in_channels <= 0 || layers <= 0) {
            usage();
            return 2;
        }

        dots_tts::DotsTtsRuntime runtime(model_path, options);
        const std::vector<float> input = read_file<float>(input_path);
        const std::vector<float> output =
            dots_tts::debug::campplus_camdense_block_short(runtime, input, frames, in_channels, block_name, layers, dilation);
        write_file<float>(out_path, output);
        std::cerr << "wrote CAMPPlus CAMDense short block fixture output\n"
                  << "  block: " << block_name << "\n"
                  << "  frames: " << frames << "\n"
                  << "  in_channels: " << in_channels << "\n"
                  << "  layers: " << layers << "\n"
                  << "  output_values: " << output.size() << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "dots-tts-campplus-camdense-block-fixture: " << ex.what() << "\n";
        return 1;
    }
}
