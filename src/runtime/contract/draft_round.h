#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ninfer::runtime {

// Extra verification rows per decoding request. On Gemma 4 (RTX 3090), two requests gain
// with one draft each and lose with three. Four lose even with one. Both proposers use
// these limits. A copy after a model proposal counts against the same limit.
// `allow_wide_pair` (opt-in, Mistral 5 Nano only) keeps up to two drafts for exactly two
// decoding requests; a lone request already uses `widest`, and three or more keep the limit.
constexpr std::uint32_t round_drafts(std::size_t decoding, std::uint32_t widest,
                                     bool allow_wide_pair = false) noexcept {
    if (decoding == 1) { return widest; }
    if (decoding == 2 && allow_wide_pair && widest <= 2) { return widest; }
    return decoding <= 3 ? std::min(widest, 1U) : 0U;
}

// Peak across all rounds, including a single request on a many-slot engine. Each sequence
// keeps its final state in place, so only the extra rows need intermediate states.
constexpr std::uint32_t verification_rows(std::uint32_t slots, std::uint32_t widest,
                                          bool allow_wide_pair = false) noexcept {
    std::uint32_t peak = 0;
    for (std::uint32_t n = 1; n <= slots; ++n) {
        peak = std::max(peak, n * round_drafts(n, widest, allow_wide_pair));
    }
    return peak;
}

// The opt-in wide-pair scheduling policy: Mistral 5 Nano only, two MTP drafts, no context
// lookup drafts mixed in, and the explicit option on. Any other case is legacy width.
[[nodiscard]] constexpr bool mtp_wide_pairs_enabled(bool nano, bool option,
                                                    std::uint32_t mtp_drafts,
                                                    std::uint32_t lookup_drafts) noexcept {
    return nano && option && mtp_drafts == 2 && lookup_drafts == 0;
}

} // namespace ninfer::runtime
