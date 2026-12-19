#pragma once

// Layout of a prompt run whose span exceeds the startup residual `streams` buffer: tokens
// 0 .. base_tokens-1 live in the original buffer and the rest in the lazy extra buffer
// (chunk-aligned, since base_tokens is a whole number of prefill chunks). Split out so a host
// test can exercise prompts longer than one span and the token-buffer capacity invariant.

#include <algorithm>
#include <cstdint>

namespace ninfer::models::mistral5 {

struct PromptSpan {
    std::uint32_t base_tokens = 0;

    [[nodiscard]] bool split(std::uint32_t tokens) const noexcept {
        return tokens > base_tokens;
    }
    [[nodiscard]] std::uint32_t extra_tokens(std::uint32_t tokens) const noexcept {
        return split(tokens) ? tokens - base_tokens : 0U;
    }
    struct Slot {
        bool extra = false;
        std::uint64_t row = 0;
    };
    [[nodiscard]] Slot locate(std::uint64_t row) const noexcept {
        if (row < base_tokens) { return {false, row}; }
        return {true, row - base_tokens};
    }

    // Most tokens one prompt step may carry, so the device token buffer must hold this many
    // positions regardless of the span chosen at request time.
    [[nodiscard]] static std::uint64_t max_token_capacity(std::uint64_t max_context,
                                                          std::uint64_t chunk,
                                                          std::uint64_t max_chunks) noexcept {
        return std::min<std::uint64_t>(max_context, chunk * max_chunks);
    }
};

} // namespace ninfer::models::mistral5
