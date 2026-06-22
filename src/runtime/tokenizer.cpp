#include "dots_tts_internal.h"

#include "tokenizers_cpp/tokenizer.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace dots_tts {

struct DotsTtsTokenizer::Impl {
    tokenizers_cpp::Tokenizer tokenizer;
};

DotsTtsTokenizer::DotsTtsTokenizer() = default;

DotsTtsTokenizer::DotsTtsTokenizer(const std::string & tokenizer_json_path)
    : impl_(new Impl{tokenizers_cpp::Tokenizer::from_file(tokenizer_json_path)}) {}

DotsTtsTokenizer::~DotsTtsTokenizer() = default;
DotsTtsTokenizer::DotsTtsTokenizer(DotsTtsTokenizer &&) noexcept = default;
DotsTtsTokenizer & DotsTtsTokenizer::operator=(DotsTtsTokenizer &&) noexcept = default;

DotsTtsTokenizer DotsTtsTokenizer::from_json(const std::string & tokenizer_json) {
    DotsTtsTokenizer out;
    out.impl_.reset(new Impl{tokenizers_cpp::Tokenizer::from_json(tokenizer_json)});
    return out;
}

TokenizedText DotsTtsTokenizer::encode(const std::string & text, const bool add_special_tokens) const {
    const tokenizers_cpp::Encoding encoding = impl_->tokenizer.encode(text, add_special_tokens);
    TokenizedText output;
    output.ids.reserve(encoding.ids.size());
    output.tokens = encoding.tokens;
    for (const uint32_t id : encoding.ids) {
        output.ids.push_back(static_cast<int32_t>(id));
    }
    return output;
}

std::string DotsTtsTokenizer::decode(const std::vector<int32_t> & ids, const bool skip_special_tokens) const {
    std::vector<uint32_t> hf_ids;
    hf_ids.reserve(ids.size());
    for (const int32_t id : ids) {
        if (id < 0) {
            throw Error("token id must be non-negative");
        }
        hf_ids.push_back(static_cast<uint32_t>(id));
    }
    return impl_->tokenizer.decode(hf_ids, skip_special_tokens);
}

std::optional<int32_t> DotsTtsTokenizer::token_to_id(const std::string & token) const {
    const std::optional<uint32_t> id = impl_->tokenizer.token_to_id(token);
    if (!id) {
        return std::nullopt;
    }
    return static_cast<int32_t>(*id);
}

size_t DotsTtsTokenizer::vocab_size() const {
    return impl_->tokenizer.get_vocab_size();
}

void touch_tokenizer_component() {}

} // namespace dots_tts
