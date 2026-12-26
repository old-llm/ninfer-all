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
// lookup drafts mixed in, at least two sequence slots, and the explicit option on. A
// one-slot configuration can never have two active decoders, so it bypasses the option at
// startup and keeps the legacy width path. Any other case is legacy width.
[[nodiscard]] constexpr bool mtp_wide_pairs_enabled(bool nano, bool option,
                                                    std::uint32_t mtp_drafts,
                                                    std::uint32_t lookup_drafts,
                                                    std::uint32_t slots) noexcept {
    return nano && option && slots >= 2 && mtp_drafts == 2 && lookup_drafts == 0;
}

// Per-round wide-pair eligibility. Checked before any option or executor probe and recomputed
// every round so active-count transitions 2->1->2 take the legacy fast bypass at one active
// decoder and resume the wide pair at two without carrying stale state. The wide pair is a
// two-slot path: a third active request, even while still prefilling, shares the device and
// keeps the legacy width so its prefill turns are not delayed by the pair's wider rounds.
[[nodiscard]] constexpr bool mtp_wide_pairs_round(std::size_t decoding, bool configured,
                                                  std::size_t active_requests = 2) noexcept {
    return configured && decoding == 2 && active_requests == 2;
}

// The pair graph selected for a two-sequence call in ordered peer slots. Wide pairs require the
// opt-in and two three-token verification rows; every ineligible round takes Decode, Verify or
// None (eager fallback) directly.
enum class PairGraphRoute : std::uint8_t { None, Decode, Verify, VerifyWide };

[[nodiscard]] constexpr PairGraphRoute pair_graph_route(
    bool verifies, bool wide_pairs, bool steered, std::uint32_t captured_slots,
    std::uint32_t first_slot, std::uint32_t second_slot, std::uint32_t first_width,
    std::uint32_t second_width) noexcept {
    if (steered || captured_slots < 2 || first_slot >= captured_slots ||
        second_slot >= captured_slots || second_slot != (first_slot ^ 1U)) {
        return PairGraphRoute::None;
    }
    if (!verifies) { return PairGraphRoute::Decode; }
    if (first_width == 2 && second_width == 2) { return PairGraphRoute::Verify; }
    if (wide_pairs && first_width == 3 && second_width == 3) {
        return PairGraphRoute::VerifyWide;
    }
    return PairGraphRoute::None;
}

// The two-slot MTP2 hot path: the wide-pair option is on for a pair of rows, both drafted at
// width two with no lookup drafts. Any other call keeps the legacy per-row draft loop.
[[nodiscard]] constexpr bool mtp_two_slot_hot_path(bool wide_pairs, std::uint32_t mtp_drafts,
                                                   std::uint32_t lookup_drafts,
                                                   std::size_t rows, std::uint32_t steps) noexcept {
    return wide_pairs && mtp_drafts == 2 && lookup_drafts == 0 && rows == 2 && steps == 2;
}

} // namespace ninfer::runtime
