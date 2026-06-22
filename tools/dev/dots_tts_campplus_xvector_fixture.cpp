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
    in.seekg(0, std::ios::beg);
    std::vector<T> values(static_cast<size_t>(size) / sizeof(T));
    if (!values.empty()) {
        in.read(reinterpret_cast<char *>(values.data()), static_cast<std::streamsize>(size));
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
    }
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string input_path;
    std::string out_path;
    int64_t frames = 0;
    dots_tts::RuntimeOptions options;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--model") {
                model_path = require_value(i, argc, argv, arg);
            } else if (arg == "--input") {
                input_path = require_value(i, argc, argv, arg);
            } else if (arg == "--frames") {
                frames = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--out") {
                out_path = require_value(i, argc, argv, arg);
            } else if (arg == "--backend") {
                options.backend = require_value(i, argc, argv, arg);
            } else if (arg == "--threads") {
                options.threads = std::stoi(require_value(i, argc, argv, arg));
            } else if (arg == "--device") {
                options.device = std::stoi(require_value(i, argc, argv, arg));
            } else if (arg == "--help" || arg == "-h") {
                std::cerr << "usage: dots-tts-campplus-xvector-fixture --model PATH --input IN.f32 --frames N --out OUT.f32 [options]\n";
                return 0;
            } else {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }
        if (model_path.empty() || input_path.empty() || out_path.empty() || frames <= 0) {
            throw std::runtime_error("missing required arguments");
        }
        dots_tts::DotsTtsRuntime runtime(model_path, options);
        const std::vector<float> fbank = read_file<float>(input_path);
        const std::vector<float> xvector = dots_tts::debug::campplus_xvector_from_fbank(runtime, fbank, frames);
        write_file<float>(out_path, xvector);
        std::cerr << "wrote CAMPPlus xvector fixture output\n"
                  << "  frames: " << frames << "\n"
                  << "  output_values: " << xvector.size() << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "dots-tts-campplus-xvector-fixture: " << ex.what() << "\n";
        return 1;
    }
}
