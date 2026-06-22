#include "dots_tts_internal.h"

#include "ggml.h"

#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace dots_tts {

void validate_ne(const std::string & name, const std::vector<int64_t> & actual, const std::vector<int64_t> & expected) {
    if (actual == expected) {
        return;
    }
    auto format = [](const std::vector<int64_t> & values) {
        std::ostringstream out;
        out << "(";
        for (size_t i = 0; i < values.size(); ++i) {
            if (i != 0) out << ", ";
            out << values[i];
        }
        out << ")";
        return out.str();
    };
    throw Error(name + ": expected GGML ne " + format(expected) + ", got " + format(actual));
}

std::vector<int64_t> tensor_ne(const ggml_tensor * tensor) {
    if (tensor == nullptr) {
        throw Error("cannot read shape from null ggml_tensor");
    }
    return {tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3]};
}

} // namespace dots_tts
