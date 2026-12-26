#pragma once

#include "runtime/contract/execution.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ninfer::runtime {

struct PrefillPriority {
    std::size_t remaining;
    std::uint64_t tie; // admission ID or lane, as specified by the scheduler
    std::uint32_t skips = 0;
    bool owns_media = false;

    [[nodiscard]] static constexpr PrefillPriority prompt(
        std::size_t count, std::size_t processed, std::uint64_t id,
        std::uint32_t age = 0, bool media = false) noexcept {
        return {count - std::min(count, processed), id, age, media};
    }

    [[nodiscard]] constexpr bool operator<(const PrefillPriority& other) const noexcept {
        if (owns_media != other.owns_media) { return owns_media; }
        if (skips >= kPrefillMaxSkip || other.skips >= kPrefillMaxSkip) {
            if (skips != other.skips) { return skips > other.skips; }
        } else if (remaining != other.remaining) {
            return remaining < other.remaining;
        }
        return tie < other.tie;
    }
};

// Charge the actual work of a step. Only the single-chunk scheduler caps its unit.
[[nodiscard]] constexpr std::uint32_t prefill_delay(std::uint32_t rounds,
                                                    std::uint32_t chunk_tokens,
                                                    std::uint32_t unit_tokens) noexcept {
    const std::uint64_t chunk = std::max(chunk_tokens, 1U);
    return static_cast<std::uint32_t>(std::max<std::uint64_t>(
        1, (std::uint64_t(rounds) * unit_tokens + chunk - 1) / chunk));
}

// The bounded two-slot prompt-start turn: a plain prompt's next prefill step may run beside a
// decoder after one decode round, instead of the configured chunk/64 share. A prompt receives
// the turn at most once, a decoder lends it at most once, and only when exactly two requests are
// active. The scheduler moves one existing prefill unit; it never splits or merges a chunk, so
// arithmetic and prefix-cache frontiers stay unchanged and cancellation is checked as before.
inline constexpr std::uint32_t kTwoSlotPrefillDecodeTurn    = 1;
inline constexpr std::uint32_t kTwoSlotPrefillMaxBoostSteps = 1;

[[nodiscard]] constexpr bool two_slot_prefill_boost(
    bool enabled, bool plain_prompt, std::size_t active_requests,
    std::size_t decode_ready_requests, bool decoder_donated, std::uint32_t unit_tokens,
    std::uint32_t prompted_boosts) noexcept {
    return enabled && plain_prompt && active_requests == 2 && decode_ready_requests == 1 &&
           !decoder_donated && unit_tokens > 0 &&
           prompted_boosts < kTwoSlotPrefillMaxBoostSteps;
}

[[nodiscard]] constexpr std::uint32_t
two_slot_prefill_decode_rounds(std::uint32_t configured, bool boost) noexcept {
    return boost ? kTwoSlotPrefillDecodeTurn : configured;
}

} // namespace ninfer::runtime
