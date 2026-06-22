#include "dots_tts.h"

#include "httplib.h"
#include "json.hpp"

#include <atomic>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;

struct ServerConfig {
    std::string model_path;
    std::string tokenizer_path;
    std::string host = "0.0.0.0";
    int port = 8000;
    dots_tts::RuntimeOptions runtime;
};

struct ServerMetrics {
    std::atomic<uint64_t> requests{0};
    std::atomic<uint64_t> errors{0};
    std::atomic<uint64_t> schedules{0};
};

void usage() {
    std::cerr
        << "usage: dots-tts-server --model PATH [options]\n"
        << "\n"
        << "options:\n"
        << "  --tokenizer PATH   HuggingFace tokenizer JSON path\n"
        << "  --host HOST        listen host, default 0.0.0.0\n"
        << "  --port PORT        listen port, default 8000\n"
        << "  --backend NAME     backend name, default cpu\n"
        << "  --threads N        CPU thread count, default 4\n"
        << "  --device N         backend device index, default 0\n"
        << "  --trace            print runtime stage timing to stderr\n";
}

std::string require_value(int & i, const int argc, char ** argv, const std::string & flag) {
    if (i + 1 >= argc) {
        throw std::runtime_error("missing value for " + flag);
    }
    return argv[++i];
}

json model_json(const dots_tts::ModelInfo & info) {
    return {
        {"id", "dots_tts"},
        {"object", "model"},
        {"architecture", info.architecture},
        {"tensor_count", info.tensor_count},
        {"metadata_kv_count", info.kv_count},
        {"sample_rate", info.sample_rate},
        {"patch_size", info.patch_size},
        {"latent_dim", info.latent_dim},
        {"qwen2_layers", info.qwen2_layer_count},
        {"dit_layers", info.dit_layer_count},
        {"patch_encoder_layers", info.patch_encoder_layer_count},
        {"has_tokenizer_json", !info.tokenizer_json.empty()},
    };
}

json error_json(const std::string & message, const std::string & type = "invalid_request_error") {
    return {{"error", {{"message", message}, {"type", type}}}};
}

void set_json(httplib::Response & res, const json & value, const int status = 200) {
    res.status = status;
    res.set_content(value.dump(), "application/json");
}

std::string get_string(const json & body, const char * a, const char * b = nullptr, const std::string & fallback = {}) {
    if (body.contains(a) && body.at(a).is_string()) return body.at(a).get<std::string>();
    if (b != nullptr && body.contains(b) && body.at(b).is_string()) return body.at(b).get<std::string>();
    return fallback;
}

template <typename T>
void get_number_into(const json & body, const char * key, T & value) {
    if (body.contains(key) && body.at(key).is_number()) {
        value = static_cast<T>(body.at(key).get<double>());
    }
}

bool get_bool(const json & body, const char * key, const bool fallback = false) {
    if (body.contains(key) && body.at(key).is_boolean()) {
        return body.at(key).get<bool>();
    }
    return fallback;
}

bool is_supported_response_format(const std::string & format) {
    return format == "wav" || format == "mp3" || format == "pcm";
}

bool is_supported_stream_response_format(const std::string & format) {
    return format == "mp3" || format == "pcm";
}

void websocket_send_json(httplib::ws::WebSocket & ws, const json & value) {
    (void) ws.send(value.dump());
}

bool websocket_send_audio(
    httplib::ws::WebSocket & ws,
    dots_tts::Mp3StreamEncoder * encoder,
    const dots_tts::AudioChunk & chunk,
    const std::string & response_format) {
    if (chunk.samples.empty()) {
        return true;
    }
    std::string bytes;
    if (response_format == "mp3") {
        if (encoder == nullptr) {
            throw std::runtime_error("MP3 websocket stream encoder is not initialized");
        }
        bytes = encoder->encode(chunk.samples);
    } else if (response_format == "pcm") {
        bytes = dots_tts::encode_pcm_mono_i16(chunk.samples);
    } else {
        throw std::runtime_error("unsupported websocket stream response_format=" + response_format);
    }
    if (bytes.empty()) {
        return true;
    }
    return ws.send(bytes.data(), bytes.size());
}

std::vector<int32_t> token_ids_from_request(
    const json & body,
    const dots_tts::DotsTtsRuntime & runtime,
    const std::string & tokenizer_path,
    const std::string & text) {
    std::vector<int32_t> token_ids;
    if (body.contains("token_ids") && body.at("token_ids").is_array()) {
        for (const json & value : body.at("token_ids")) {
            if (!value.is_number_integer()) {
                throw std::runtime_error("token_ids must contain only integers");
            }
            token_ids.push_back(value.get<int32_t>());
        }
        if (token_ids.empty()) {
            throw std::runtime_error("token_ids must not be empty");
        }
        return token_ids;
    }
    if (text.empty()) {
        throw std::runtime_error("'input', 'text', or token_ids is required");
    }
    dots_tts::DotsTtsTokenizer tokenizer = !tokenizer_path.empty()
        ? dots_tts::DotsTtsTokenizer(tokenizer_path)
        : dots_tts::DotsTtsTokenizer::from_json(runtime.info().tokenizer_json);
    token_ids = tokenizer.encode(text, false).ids;
    if (token_ids.empty()) {
        throw std::runtime_error("input text encoded to no tokens");
    }
    return token_ids;
}

} // namespace

int main(int argc, char ** argv) {
    ServerConfig cfg;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                usage();
                return 0;
            } else if (arg == "--model") {
                cfg.model_path = require_value(i, argc, argv, arg);
            } else if (arg == "--tokenizer") {
                cfg.tokenizer_path = require_value(i, argc, argv, arg);
            } else if (arg == "--host") {
                cfg.host = require_value(i, argc, argv, arg);
            } else if (arg == "--port") {
                cfg.port = std::stoi(require_value(i, argc, argv, arg));
            } else if (arg == "--backend") {
                cfg.runtime.backend = require_value(i, argc, argv, arg);
            } else if (arg == "--threads") {
                cfg.runtime.threads = std::stoi(require_value(i, argc, argv, arg));
            } else if (arg == "--device") {
                cfg.runtime.device = std::stoi(require_value(i, argc, argv, arg));
            } else if (arg == "--trace") {
                cfg.runtime.trace = [](const dots_tts::TraceEvent & event) {
                    if (event.kind == dots_tts::TraceEventKind::StageEnd) {
                        std::cerr << "trace " << event.phase << "." << event.name
                                  << " " << event.seconds << "s\n";
                    }
                };
            } else {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }
        if (cfg.model_path.empty()) {
            usage();
            return 2;
        }

        dots_tts::DotsTtsRuntime runtime(cfg.model_path, cfg.runtime);
        ServerMetrics metrics;
        httplib::Server server;

        server.Get("/health", [&](const httplib::Request &, httplib::Response & res) {
            set_json(res, {{"status", "ok"}, {"model", model_json(runtime.info())}});
        });

        server.Get("/v1/models", [&](const httplib::Request &, httplib::Response & res) {
            set_json(res, {{"object", "list"}, {"data", json::array({model_json(runtime.info())})}});
        });

        server.Get("/v1/metrics", [&](const httplib::Request &, httplib::Response & res) {
            set_json(res, {
                {"requests", metrics.requests.load()},
                {"errors", metrics.errors.load()},
                {"schedules", metrics.schedules.load()},
            });
        });

        server.Post("/v1/audio/speech", [&](const httplib::Request & req, httplib::Response & res) {
            metrics.requests.fetch_add(1);
            std::string response_format = "wav";
            try {
                const json body = json::parse(req.body);
                dots_tts::GenerationParams params;
                params.text = get_string(body, "input", "text");
                if (params.text.empty()) {
                    set_json(res, error_json("'input' or 'text' is required"), 400);
                    metrics.errors.fetch_add(1);
                    return;
                }
                params.tokenizer_path = get_string(body, "tokenizer", "tokenizer_path", cfg.tokenizer_path);
                params.prompt_audio_path = get_string(body, "prompt_audio", "prompt_audio_path");
                params.prompt_text = get_string(body, "prompt_text");
                const std::string voice = get_string(body, "voice");
                if (params.prompt_audio_path.empty() && !voice.empty() && voice != "default") {
                    params.prompt_audio_path = voice;
                }
                params.config.template_name = get_string(body, "template_name", nullptr, params.config.template_name);
                params.config.response_format = get_string(body, "response_format", nullptr, params.config.response_format);
                response_format = params.config.response_format;
                const bool stream = get_bool(body, "stream", false);
                get_number_into(body, "max_audio_tokens", params.config.max_audio_tokens);
                get_number_into(body, "steps", params.config.steps);
                get_number_into(body, "cfg_strength", params.config.cfg_strength);
                get_number_into(body, "eos_threshold", params.config.eos_threshold);
                get_number_into(body, "speaker_scale", params.config.speaker_scale);
                if (body.contains("seed") && body.at("seed").is_number_unsigned()) {
                    params.config.seed = body.at("seed").get<uint64_t>();
                } else if (body.contains("seed") && body.at("seed").is_number_integer()) {
                    const int64_t seed = body.at("seed").get<int64_t>();
                    if (seed >= 0) params.config.seed = static_cast<uint64_t>(seed);
                }
                if (!is_supported_response_format(params.config.response_format)) {
                    set_json(res, error_json("only response_format=wav, mp3, and pcm are implemented in dots.tts.cpp v0", "unsupported_response_format"), 400);
                    metrics.errors.fetch_add(1);
                    return;
                }
                res.status = 200;
                const std::string content_type = dots_tts::audio_content_type(params.config.response_format);
                if (stream && is_supported_stream_response_format(params.config.response_format)) {
                    auto stream_params = std::make_shared<dots_tts::GenerationParams>(params);
                    res.set_chunked_content_provider(
                        content_type,
                        [stream_params, &runtime](size_t, httplib::DataSink & sink) {
                            bool ok = true;
                            try {
                                std::unique_ptr<dots_tts::Mp3StreamEncoder> encoder;
                                if (stream_params->config.response_format == "mp3") {
                                    encoder.reset(new dots_tts::Mp3StreamEncoder(runtime.info().sample_rate, 128));
                                }
                                runtime.generate_stream(*stream_params, [&](const dots_tts::AudioChunk & chunk) {
                                    if (!ok || chunk.samples.empty()) {
                                        return ok;
                                    }
                                    const std::string bytes = stream_params->config.response_format == "mp3"
                                        ? encoder->encode(chunk.samples)
                                        : dots_tts::encode_pcm_mono_i16(chunk.samples);
                                    if (!bytes.empty()) {
                                        ok = sink.write(bytes.data(), bytes.size());
                                    }
                                    return ok;
                                });
                                if (ok && encoder) {
                                    const std::string tail = encoder->finish();
                                    if (!tail.empty()) {
                                        ok = sink.write(tail.data(), tail.size());
                                    }
                                }
                            } catch (...) {
                                ok = false;
                            }
                            sink.done();
                            return ok;
                        });
                } else {
                    const dots_tts::Audio audio = runtime.generate(params);
                    const std::string bytes = dots_tts::encode_audio_response(audio.samples, audio.sample_rate, params.config.response_format);
                    res.set_content(bytes, content_type);
                }
                metrics.schedules.fetch_add(1);
            } catch (const dots_tts::PendingVocoderError & ex) {
                metrics.schedules.fetch_add(1);
                const dots_tts::LatentGenerationInfo & latent = ex.latent_info();
                set_json(res, json{
                    {"error", {
                        {"message", ex.what()},
                        {"type", "vocoder_not_implemented_error"},
                    }},
                    {"latent_generation", {
                        {"schedule", {
                            {"length", latent.schedule.schedule_ids.size()},
                            {"interleave", latent.schedule.interleave},
                        }},
                        {"audio_patches", latent.emitted_audio_patch_count},
                        {"latent_patch_size", latent.patch_size},
                        {"latent_dim", latent.latent_dim},
                        {"latent_values", latent.audio_patches_denormalized.size()},
                        {"events", latent.event_count},
                        {"stopped_by_eos", latent.stopped_by_eos},
                        {"stop_position", latent.stop_position},
                        {"final_llm_position", latent.final_llm_position},
                        {"final_patch_seq_len", latent.final_patch_seq_len},
                    }},
                    {"response_format", response_format},
                }, 501);
            } catch (const std::exception & ex) {
                metrics.errors.fetch_add(1);
                set_json(res, error_json(ex.what()), 400);
            }
        });

        server.Post("/v1/audio/stream-session", [&](const httplib::Request & req, httplib::Response & res) {
            metrics.requests.fetch_add(1);
            try {
                const json body = json::parse(req.body);
                const std::string response_format = get_string(body, "response_format", nullptr, "mp3");
                if (!is_supported_stream_response_format(response_format)) {
                    set_json(res, error_json("stream-session currently supports response_format=mp3 and pcm", "unsupported_response_format"), 400);
                    metrics.errors.fetch_add(1);
                    return;
                }
                const std::string text = get_string(body, "input", "text");
                const std::string tokenizer_path = get_string(body, "tokenizer", "tokenizer_path", cfg.tokenizer_path);
                const std::vector<int32_t> token_ids = token_ids_from_request(body, runtime, tokenizer_path, text);

                dots_tts::StreamingSessionOptions options;
                options.tokenizer_path = tokenizer_path;
                options.prompt_audio_path = get_string(body, "prompt_audio", "prompt_audio_path");
                const std::string voice = get_string(body, "voice");
                if (options.prompt_audio_path.empty() && !voice.empty() && voice != "default") {
                    options.prompt_audio_path = voice;
                }
                get_number_into(body, "max_audio_tokens", options.max_audio_tokens);
                get_number_into(body, "steps", options.steps);
                get_number_into(body, "cfg_strength", options.cfg_strength);
                get_number_into(body, "eos_threshold", options.eos_threshold);
                get_number_into(body, "speaker_scale", options.speaker_scale);
                get_number_into(body, "initial_silence_audio_tokens", options.initial_silence_audio_tokens);
                if (body.contains("seed") && body.at("seed").is_number_unsigned()) {
                    options.seed = body.at("seed").get<uint64_t>();
                } else if (body.contains("seed") && body.at("seed").is_number_integer()) {
                    const int64_t seed = body.at("seed").get<int64_t>();
                    if (seed >= 0) options.seed = static_cast<uint64_t>(seed);
                }

                auto session_options = std::make_shared<dots_tts::StreamingSessionOptions>(options);
                auto ids = std::make_shared<std::vector<int32_t>>(token_ids);
                res.status = 200;
                res.set_chunked_content_provider(
                    dots_tts::audio_content_type(response_format),
                    [session_options, ids, &runtime, response_format](size_t, httplib::DataSink & sink) {
                        bool ok = true;
                        try {
                            std::unique_ptr<dots_tts::Mp3StreamEncoder> encoder;
                            if (response_format == "mp3") {
                                encoder.reset(new dots_tts::Mp3StreamEncoder(runtime.info().sample_rate, 128));
                            }
                            std::unique_ptr<dots_tts::DotsTtsStreamingSession> session =
                                runtime.start_streaming_session(*session_options);
                            auto write_chunk = [&](const dots_tts::AudioChunk & chunk) {
                                if (!ok || chunk.samples.empty()) {
                                    return ok;
                                }
                                const std::string bytes = response_format == "mp3"
                                    ? encoder->encode(chunk.samples)
                                    : dots_tts::encode_pcm_mono_i16(chunk.samples);
                                if (!bytes.empty()) {
                                    ok = sink.write(bytes.data(), bytes.size());
                                }
                                return ok;
                            };
                            for (const int32_t token_id : *ids) {
                                const dots_tts::AudioChunk chunk = session->push_text_token(token_id);
                                if (!write_chunk(chunk)) {
                                    break;
                                }
                            }
                            if (ok) {
                                session->finish_text(write_chunk);
                            }
                            if (ok && encoder) {
                                const std::string tail = encoder->finish();
                                if (!tail.empty()) {
                                    ok = sink.write(tail.data(), tail.size());
                                }
                            }
                        } catch (...) {
                            ok = false;
                        }
                        sink.done();
                        return ok;
                    });
                metrics.schedules.fetch_add(1);
            } catch (const std::exception & ex) {
                metrics.errors.fetch_add(1);
                set_json(res, error_json(ex.what()), 400);
            }
        });

        server.WebSocket("/v1/audio/stream-session/ws", [&](const httplib::Request &, httplib::ws::WebSocket & ws) {
            metrics.requests.fetch_add(1);
            std::unique_ptr<dots_tts::DotsTtsStreamingSession> session;
            std::unique_ptr<dots_tts::Mp3StreamEncoder> encoder;
            dots_tts::StreamingSessionOptions options;
            std::string response_format = "mp3";
            try {
                websocket_send_json(ws, {
                    {"type", "ready"},
                    {"message", "send JSON start/options, token_id/token_ids/input, or finish=true"},
                });
                std::string msg;
                while (ws.is_open()) {
                    const httplib::ws::ReadResult read_result = ws.read(msg);
                    if (read_result == httplib::ws::ReadResult::Fail) {
                        break;
                    }
                    if (read_result != httplib::ws::ReadResult::Text) {
                        websocket_send_json(ws, error_json("websocket protocol accepts JSON text frames only"));
                        continue;
                    }
                    json body = json::parse(msg);
                    if (!session) {
                        response_format = get_string(body, "response_format", nullptr, "mp3");
                        if (!is_supported_stream_response_format(response_format)) {
                            websocket_send_json(ws, error_json("websocket stream-session currently supports response_format=mp3 and pcm", "unsupported_response_format"));
                            ws.close(httplib::ws::CloseStatus::UnsupportedData, "unsupported response_format");
                            break;
                        }
                        options.tokenizer_path = get_string(body, "tokenizer", "tokenizer_path", cfg.tokenizer_path);
                        options.prompt_audio_path = get_string(body, "prompt_audio", "prompt_audio_path");
                        const std::string voice = get_string(body, "voice");
                        if (options.prompt_audio_path.empty() && !voice.empty() && voice != "default") {
                            options.prompt_audio_path = voice;
                        }
                        get_number_into(body, "max_audio_tokens", options.max_audio_tokens);
                        get_number_into(body, "steps", options.steps);
                        get_number_into(body, "cfg_strength", options.cfg_strength);
                        get_number_into(body, "eos_threshold", options.eos_threshold);
                        get_number_into(body, "speaker_scale", options.speaker_scale);
                        get_number_into(body, "initial_silence_audio_tokens", options.initial_silence_audio_tokens);
                        if (body.contains("seed") && body.at("seed").is_number_unsigned()) {
                            options.seed = body.at("seed").get<uint64_t>();
                        } else if (body.contains("seed") && body.at("seed").is_number_integer()) {
                            const int64_t seed = body.at("seed").get<int64_t>();
                            if (seed >= 0) options.seed = static_cast<uint64_t>(seed);
                        }
                        session = runtime.start_streaming_session(options);
                        if (response_format == "mp3") {
                            encoder.reset(new dots_tts::Mp3StreamEncoder(runtime.info().sample_rate, 128));
                        }
                        websocket_send_json(ws, {
                            {"type", "started"},
                            {"response_format", response_format},
                            {"sample_rate", runtime.info().sample_rate},
                        });
                    }

                    const bool finish = get_bool(body, "finish", false);
                    if (finish) {
                        int64_t finish_chunks = 0;
                        session->finish_text([&](const dots_tts::AudioChunk & chunk) {
                            if (!chunk.samples.empty()) {
                                if (!websocket_send_audio(ws, encoder.get(), chunk, response_format)) {
                                    return false;
                                }
                                finish_chunks += 1;
                            }
                            return ws.is_open();
                        });
                        if (encoder) {
                            const std::string tail = encoder->finish();
                            if (!tail.empty()) {
                                (void) ws.send(tail.data(), tail.size());
                            }
                        }
                        websocket_send_json(ws, {
                            {"type", "finished"},
                            {"audio_chunks", finish_chunks},
                        });
                        ws.close();
                        break;
                    }

                    std::vector<int32_t> ids;
                    if (body.contains("token_id") && body.at("token_id").is_number_integer()) {
                        ids.push_back(body.at("token_id").get<int32_t>());
                    }
                    const std::string text = get_string(body, "input", "text");
                    if (body.contains("token_ids") || !text.empty()) {
                        std::vector<int32_t> more = token_ids_from_request(body, runtime, options.tokenizer_path, text);
                        ids.insert(ids.end(), more.begin(), more.end());
                    }
                    if (ids.empty()) {
                        websocket_send_json(ws, {
                            {"type", "ack"},
                            {"message", "no token payload in frame"},
                        });
                        continue;
                    }
                    int64_t audio_chunks = 0;
                    for (const int32_t token_id : ids) {
                        dots_tts::AudioChunk chunk = session->push_text_token(token_id);
                        if (!chunk.samples.empty()) {
                            if (!websocket_send_audio(ws, encoder.get(), chunk, response_format)) {
                                break;
                            }
                            audio_chunks += 1;
                        }
                    }
                    websocket_send_json(ws, {
                        {"type", "tokens_consumed"},
                        {"tokens", ids.size()},
                        {"audio_chunks", audio_chunks},
                    });
                }
                metrics.schedules.fetch_add(1);
            } catch (const std::exception & ex) {
                metrics.errors.fetch_add(1);
                if (ws.is_open()) {
                    websocket_send_json(ws, error_json(ex.what()));
                    ws.close(httplib::ws::CloseStatus::InternalError, "stream-session error");
                }
            }
        });

        std::cerr << "dots-tts-server listening on http://" << cfg.host << ":" << cfg.port << "\n";
        if (!server.listen(cfg.host, cfg.port)) {
            throw std::runtime_error("failed to listen on " + cfg.host + ":" + std::to_string(cfg.port));
        }
    } catch (const std::exception & ex) {
        std::cerr << "dots-tts-server: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
