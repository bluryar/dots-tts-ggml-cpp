#include "dots_tts_internal.h"

namespace dots_tts {

RuntimeTraceScope::RuntimeTraceScope(
    const std::function<void(const TraceEvent &)> * callback,
    std::string phase,
    std::string name)
    : callback_(callback),
      phase_(std::move(phase)),
      name_(std::move(name)),
      start_(std::chrono::steady_clock::now()) {}

RuntimeTraceScope::~RuntimeTraceScope() {
    if (callback_ == nullptr || !*callback_) {
        return;
    }
    TraceEvent event;
    event.kind = TraceEventKind::StageEnd;
    event.phase = phase_;
    event.name = name_;
    event.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
    (*callback_)(event);
}

} // namespace dots_tts
