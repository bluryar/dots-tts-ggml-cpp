#include "dots_tts_debug.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

std::string require_arg(int argc, char ** argv, const std::string & name) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == name) {
            return argv[i + 1];
        }
    }
    throw std::runtime_error("missing required argument: " + name);
}

std::string optional_arg(int argc, char ** argv, const std::string & name, const std::string & fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == name) {
            return argv[i + 1];
        }
    }
    return fallback;
}

int optional_int(int argc, char ** argv, const std::string & name, const int fallback) {
    return std::stoi(optional_arg(argc, argv, name, std::to_string(fallback)));
}

bool all_finite(const std::vector<float> & values) {
    return std::all_of(values.begin(), values.end(), [](float value) {
        return std::isfinite(value);
    });
}

} // namespace

int main(int argc, char ** argv) {
    try {
        const std::string model_path = require_arg(argc, argv, "--model");
        const std::string text = optional_arg(argc, argv, "--text", "测试。");
        dots_tts::RuntimeOptions runtime_options;
        runtime_options.backend = optional_arg(argc, argv, "--backend", "cpu");
        runtime_options.threads = optional_int(argc, argv, "--threads", 4);

        dots_tts::DotsTtsRuntime runtime(model_path, runtime_options);
        dots_tts::DotsTtsTokenizer tokenizer =
            dots_tts::DotsTtsTokenizer::from_json(runtime.info().tokenizer_json);
        dots_tts::TokenizedText tokenized = tokenizer.encode(text, false);
        if (tokenized.ids.empty()) {
            throw std::runtime_error("streaming session fixture text encoded to no tokens");
        }

        dots_tts::StreamingSessionOptions session_options;
        session_options.max_audio_tokens = optional_int(argc, argv, "--max-audio-tokens", 4);
        session_options.steps = optional_int(argc, argv, "--steps", 1);
        session_options.seed = static_cast<uint64_t>(optional_int(argc, argv, "--seed", 123));
        std::unique_ptr<dots_tts::DotsTtsStreamingSession> session =
            runtime.start_streaming_session(session_options);

        int64_t chunks = 0;
        int64_t samples = 0;
        int64_t non_empty_chunks = 0;
        for (const int32_t token_id : tokenized.ids) {
            dots_tts::AudioChunk chunk = session->push_text_token(token_id);
            chunks += 1;
            if (!chunk.samples.empty()) {
                if (!all_finite(chunk.samples)) {
                    throw std::runtime_error("push_text_token produced non-finite samples");
                }
                non_empty_chunks += 1;
                samples += static_cast<int64_t>(chunk.samples.size());
            }
        }
        session->finish_text([&](const dots_tts::AudioChunk & chunk) {
            chunks += 1;
            if (!chunk.samples.empty()) {
                if (!all_finite(chunk.samples)) {
                    throw std::runtime_error("finish_text produced non-finite samples");
                }
                non_empty_chunks += 1;
                samples += static_cast<int64_t>(chunk.samples.size());
            }
            return true;
        });
        if (!session->is_finished()) {
            throw std::runtime_error("streaming session did not close after finish_text");
        }
        std::cout << "streaming_session_ok"
                  << " tokens=" << tokenized.ids.size()
                  << " chunks=" << chunks
                  << " non_empty_chunks=" << non_empty_chunks
                  << " samples=" << samples
                  << "\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "streaming_session_error: " << e.what() << "\n";
        return 1;
    }
}
