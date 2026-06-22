#include "dots_tts.h"

#include <map>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

namespace dots_tts {
namespace {

constexpr const char * AUDIO_COMP_SPAN_TOKEN = "<|audio_comp_span|>";
constexpr const char * AUDIO_GEN_START_TOKEN = "<|audio_gen_start|>";
constexpr const char * AUDIO_GEN_SPAN_TOKEN = "<|audio_gen_span|>";
constexpr const char * TEXT_COND_END_TOKEN = "<|text_cond_end|>";

constexpr const char * TTS_TEXT_PREFIX = "[文本]";
constexpr const char * TTS_AUDIO_PREFIX = "[文本对应语音]";
constexpr const char * TTS_INSTRUCTION_TEXT_PREFIX = "[带指令文本]";
constexpr const char * TTA_TEXT_PREFIX = "[声音描述]";
constexpr const char * TTA_AUDIO_PREFIX = "[描述对应声音]";
constexpr const char * TTS_INTERLEAVE_PREFIX = "[流式语音合成]";

std::string template_by_name(const std::string & name) {
    const std::string normalized = name.empty() ? "tts" : name;
    static const std::map<std::string, std::string> templates = {
        {"tts", std::string(TTS_TEXT_PREFIX) + "{text}" + TTS_AUDIO_PREFIX + "{audio}"},
        {"instruction_tts", std::string(TTS_INSTRUCTION_TEXT_PREFIX) + "{text}" + TTS_AUDIO_PREFIX + "{audio}"},
        {"text_to_audio", std::string(TTA_TEXT_PREFIX) + "{text}" + TTA_AUDIO_PREFIX + "{audio}"},
        {"tts_interleave", std::string(TTS_INTERLEAVE_PREFIX) + "{interleave}"},
    };
    const auto it = templates.find(normalized);
    if (it == templates.end()) {
        throw std::invalid_argument("unknown dots.tts template_name: " + normalized);
    }
    return it->second;
}

int32_t require_token_id(const DotsTtsTokenizer & tokenizer, const std::string & token) {
    const std::optional<int32_t> id = tokenizer.token_to_id(token);
    if (!id || *id < 0) {
        throw std::invalid_argument("dots.tts tokenizer is missing required special token: " + token);
    }
    return *id;
}

std::vector<int32_t> encode_no_special(const DotsTtsTokenizer & tokenizer, const std::string & text) {
    return tokenizer.encode(text, false).ids;
}

std::vector<std::string> parse_template_parts(const std::string & templ) {
    static const std::regex pattern(R"(\{text\}|\{audio\}|\{interleave\}|[^\{]+)");
    std::vector<std::string> parts;
    for (std::sregex_iterator it(templ.begin(), templ.end(), pattern), end; it != end; ++it) {
        parts.push_back(it->str());
    }
    return parts;
}

} // namespace

std::vector<int32_t> audio_placeholder_token_ids(const DotsTtsTokenizer & tokenizer) {
    return {
        require_token_id(tokenizer, AUDIO_GEN_SPAN_TOKEN),
        require_token_id(tokenizer, AUDIO_COMP_SPAN_TOKEN),
    };
}

std::vector<int32_t> tts_interleave_prefix_token_ids(const DotsTtsTokenizer & tokenizer) {
    return encode_no_special(tokenizer, TTS_INTERLEAVE_PREFIX);
}

int32_t text_cond_end_token_id(const DotsTtsTokenizer & tokenizer) {
    return require_token_id(tokenizer, TEXT_COND_END_TOKEN);
}

GenerationSchedule build_generation_schedule(
    const std::string & text,
    const DotsTtsTokenizer & tokenizer,
    const std::string & template_name,
    const int max_audio_tokens) {
    if (max_audio_tokens <= 0) {
        throw std::invalid_argument("max_audio_tokens must be positive for generation");
    }

    const std::string templ = template_by_name(template_name);
    const std::vector<std::string> parts = parse_template_parts(templ);
    bool has_audio_placeholder = false;
    int interleave_count = 0;
    for (const std::string & part : parts) {
        if (part == "{audio}") has_audio_placeholder = true;
        if (part == "{interleave}") ++interleave_count;
    }
    if (has_audio_placeholder && interleave_count > 0) {
        throw std::invalid_argument("template cannot mix audio and interleave placeholders");
    }
    if (interleave_count > 1) {
        throw std::invalid_argument("interleave generation template must contain exactly one interleave placeholder");
    }

    const std::vector<int32_t> text_tokens = encode_no_special(tokenizer, text);
    std::vector<int32_t> schedule_ids;
    const int32_t audio_gen_start_id = require_token_id(tokenizer, AUDIO_GEN_START_TOKEN);
    const int32_t audio_gen_span_id = require_token_id(tokenizer, AUDIO_GEN_SPAN_TOKEN);

    if (has_audio_placeholder) {
        for (const std::string & part : parts) {
            if (part == "{text}") {
                schedule_ids.insert(schedule_ids.end(), text_tokens.begin(), text_tokens.end());
            } else if (part == "{audio}") {
                schedule_ids.push_back(audio_gen_start_id);
                schedule_ids.insert(schedule_ids.end(), max_audio_tokens, audio_gen_span_id);
            } else if (part == "{interleave}") {
                throw std::invalid_argument("generation schedule does not support {interleave} inside an audio template");
            } else {
                const std::vector<int32_t> literal = encode_no_special(tokenizer, part);
                schedule_ids.insert(schedule_ids.end(), literal.begin(), literal.end());
            }
        }
        return GenerationSchedule{schedule_ids, false};
    }

    if (interleave_count == 0) {
        throw std::invalid_argument("generation template must contain either {audio} or {interleave}");
    }
    if (max_audio_tokens < static_cast<int>(text_tokens.size())) {
        throw std::invalid_argument("interleave generation requires at least one audio span per text token");
    }

    const int32_t text_cond_end_id = require_token_id(tokenizer, TEXT_COND_END_TOKEN);
    bool interleave_started = false;
    for (const std::string & part : parts) {
        if (part == "{interleave}") {
            for (const int32_t token_id : text_tokens) {
                schedule_ids.push_back(token_id);
                schedule_ids.push_back(audio_gen_span_id);
            }
            schedule_ids.push_back(text_cond_end_id);
            const int remaining_audio_tokens = max_audio_tokens - static_cast<int>(text_tokens.size());
            if (remaining_audio_tokens > 0) {
                schedule_ids.insert(schedule_ids.end(), remaining_audio_tokens, audio_gen_span_id);
            }
            interleave_started = true;
        } else if (part == "{text}") {
            throw std::invalid_argument("generation schedule does not support {text} inside an interleave template");
        } else if (part == "{audio}") {
            throw std::invalid_argument("generation schedule does not support {audio} inside an interleave template");
        } else {
            if (interleave_started) {
                if (part.find_first_not_of(" \t\r\n") != std::string::npos) {
                    throw std::invalid_argument("generation schedule does not support non-empty suffix text after the interleave placeholder");
                }
                continue;
            }
            const std::vector<int32_t> literal = encode_no_special(tokenizer, part);
            schedule_ids.insert(schedule_ids.end(), literal.begin(), literal.end());
        }
    }
    return GenerationSchedule{schedule_ids, true};
}

} // namespace dots_tts
