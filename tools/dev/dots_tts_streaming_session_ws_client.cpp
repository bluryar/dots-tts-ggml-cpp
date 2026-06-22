#include "httplib.h"
#include "json.hpp"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using json = nlohmann::json;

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

} // namespace

int main(int argc, char ** argv) {
    try {
        const std::string url = require_arg(argc, argv, "--url");
        const std::string out_path = require_arg(argc, argv, "--out");
        const std::string text = optional_arg(argc, argv, "--text", "测");
        const std::string response_format = optional_arg(argc, argv, "--response-format", "mp3");
        const int max_audio_tokens = optional_int(argc, argv, "--max-audio-tokens", 2);
        const int steps = optional_int(argc, argv, "--steps", 1);
        const int seed = optional_int(argc, argv, "--seed", 123);

        httplib::ws::WebSocketClient ws(url);
        if (!ws.is_valid() || !ws.connect()) {
            throw std::runtime_error("failed to connect websocket: " + url);
        }
        std::string msg;
        (void) ws.read(msg);
        json start = {
            {"input", text},
            {"response_format", response_format},
            {"max_audio_tokens", max_audio_tokens},
            {"steps", steps},
            {"seed", seed},
        };
        if (!ws.send(start.dump())) {
            throw std::runtime_error("failed to send websocket start frame");
        }
        json finish = {{"finish", true}};
        bool sent_finish = false;
        int64_t text_frames = 0;
        int64_t binary_frames = 0;
        std::string audio;
        while (ws.is_open()) {
            const httplib::ws::ReadResult result = ws.read(msg);
            if (result == httplib::ws::ReadResult::Fail) {
                break;
            }
            if (result == httplib::ws::ReadResult::Binary) {
                binary_frames += 1;
                audio += msg;
                continue;
            }
            text_frames += 1;
            json event = json::parse(msg);
            const std::string type = event.value("type", "");
            if (type == "tokens_consumed" && !sent_finish) {
                if (!ws.send(finish.dump())) {
                    throw std::runtime_error("failed to send websocket finish frame");
                }
                sent_finish = true;
            } else if (type == "finished") {
                break;
            } else if (event.contains("error")) {
                throw std::runtime_error(event.at("error").at("message").get<std::string>());
            }
        }
        ws.close();
        if (audio.empty()) {
            throw std::runtime_error("websocket stream produced no binary audio frames");
        }
        std::ofstream out(out_path, std::ios::binary);
        out.write(audio.data(), static_cast<std::streamsize>(audio.size()));
        out.close();
        std::cout << "streaming_session_ws_ok"
                  << " text_frames=" << text_frames
                  << " binary_frames=" << binary_frames
                  << " bytes=" << audio.size()
                  << "\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "streaming_session_ws_error: " << e.what() << "\n";
        return 1;
    }
}
