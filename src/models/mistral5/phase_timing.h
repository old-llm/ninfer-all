#pragma once

// Per-call phase timing for Mistral 5 Nano's host/disk expert calls: NINFER_PHASE_TIMING turns it
// on (any value but empty, 0, off, false or no). The CLI summary then prints the prompt, decode,
// verify and draft calls' GPU time split into dense work, host-service wait, expert compute and
// copy-engine event time, plus host stream-sync time.
#include <string_view>

namespace ninfer::models::mistral5 {

[[nodiscard]] inline bool phase_timing_requested(std::string_view value) noexcept {
    return !value.empty() && value != "0" && value != "off" && value != "false" && value != "no";
}

} // namespace ninfer::models::mistral5
