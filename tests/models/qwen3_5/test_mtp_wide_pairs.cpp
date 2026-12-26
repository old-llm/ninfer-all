// Mistral 5 Nano's opt-in MTP wide-pair scheduling is a pure width contract: with the flag off
// every width, trail size and round is the legacy one, and with it on only exactly two active
// decoders keep MTP width 2. These CPU checks hold the width rule, the one-slot fast bypass,
// active-count transitions 2->1->2, the two-slot MTP2 hot-path gate and its legacy fallback, the
// verification-trail peak and rollback row layout, the sampling buffer capacities of a 3-slot
// engine, and the graph eligibility / eager fallback conditions independently of CUDA.

#include "runtime/contract/draft_round.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

using ninfer::runtime::mtp_two_slot_hot_path;
using ninfer::runtime::mtp_wide_pairs_enabled;
using ninfer::runtime::mtp_wide_pairs_round;
using ninfer::runtime::pair_graph_route;
using ninfer::runtime::PairGraphRoute;
using ninfer::runtime::round_drafts;
using ninfer::runtime::verification_rows;

// models/mistral5/kernels.h: projection_tokens, the widest packed call.
constexpr std::uint32_t kProjectionTokens = 8;
// The experimental 3-slot Mistral 5 Nano configuration.
constexpr std::uint32_t kSlots = 3;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

std::uint32_t legacy_round_drafts(std::size_t decoding, std::uint32_t widest) {
    return decoding == 1 ? widest : decoding <= 3 ? std::min(widest, 1U) : 0U;
}

void legacy_and_serial_paths_are_unchanged() {
    for (std::size_t decoding = 0; decoding <= 8; ++decoding) {
        for (std::uint32_t widest = 0; widest <= 15; ++widest) {
            const auto legacy = legacy_round_drafts(decoding, widest);
            require(round_drafts(decoding, widest) == legacy,
                    "default round_drafts changed");
            require(round_drafts(decoding, widest, false) == legacy,
                    "explicitly off round_drafts changed");
        }
    }
    // A lone decoder already uses the full width, with or without the opt-in.
    for (std::uint32_t widest = 0; widest <= 15; ++widest) {
        require(round_drafts(1, widest, true) == widest,
                "serial path changed by wide pairs");
    }
}

void only_two_active_decoders_keep_mtp2() {
    require(round_drafts(2, 2, true) == 2, "two active decoders lost MTP2");
    require(round_drafts(2, 1, true) == 1, "one-draft width changed for a pair");
    require(round_drafts(2, 0, true) == 0, "zero-draft width changed for a pair");
    for (std::uint32_t widest = 3; widest <= 15; ++widest) {
        require(round_drafts(2, widest, true) == legacy_round_drafts(2, widest),
                "wide pairs changed a width above MTP2");
    }
    require(round_drafts(2, 2, false) == 1, "disabled wide pairs changed two-active width");
    require(round_drafts(2, 2) == 1, "default two-active width changed");
}

void three_or_more_active_decoders_fall_back() {
    for (std::size_t decoding = 3; decoding <= 8; ++decoding) {
        for (std::uint32_t widest = 0; widest <= 15; ++widest) {
            require(round_drafts(decoding, widest, true) ==
                        legacy_round_drafts(decoding, widest),
                    "wide pairs changed three-or-more-active width");
        }
    }
    require(round_drafts(3, 2, true) == 1, "three active decoders did not fall back to one draft");
    require(round_drafts(4, 2, true) == 0, "four active decoders did not fall back to none");
}

void trait_and_fallback_gates() {
    require(mtp_wide_pairs_enabled(true, true, 2, 0, 2), "eligible gate rejected wide pairs");
    require(!mtp_wide_pairs_enabled(false, true, 2, 0, 2), "non-Nano geometry enabled wide pairs");
    require(!mtp_wide_pairs_enabled(true, false, 2, 0, 2), "flag-off gate enabled wide pairs");
    require(!mtp_wide_pairs_enabled(true, true, 0, 0, 2), "zero MTP drafts enabled wide pairs");
    require(!mtp_wide_pairs_enabled(true, true, 1, 0, 2), "MTP1 enabled wide pairs");
    require(!mtp_wide_pairs_enabled(true, true, 3, 0, 2), "MTP3 enabled wide pairs");
    require(!mtp_wide_pairs_enabled(true, true, 2, 1, 2), "lookup drafts enabled wide pairs");
    require(!mtp_wide_pairs_enabled(true, true, 2, 7, 2), "lookup drafts enabled wide pairs");
    require(!mtp_wide_pairs_enabled(true, true, 2, 0, 0), "zero slots enabled wide pairs");
    require(!mtp_wide_pairs_enabled(true, true, 2, 0, 1), "one slot enabled wide pairs");
    require(mtp_wide_pairs_enabled(true, true, 2, 0, 3), "three slots lost wide pairs");
    // A failed gate falls back to the legacy scheduler input, never to a wider round.
    require(round_drafts(2, 2, mtp_wide_pairs_enabled(true, false, 2, 0, 2)) == 1 &&
                round_drafts(2, 2, mtp_wide_pairs_enabled(true, true, 2, 4, 2)) == 1 &&
                round_drafts(2, 2, mtp_wide_pairs_enabled(false, true, 2, 0, 2)) == 1 &&
                round_drafts(2, 2, mtp_wide_pairs_enabled(true, true, 3, 0, 2)) == 1 &&
                round_drafts(2, 2, mtp_wide_pairs_enabled(true, true, 2, 0, 1)) == 1,
            "a failed wide-pair gate did not fall back to legacy width");
}

void two_slot_hot_path_is_opt_in_with_legacy_fallback() {
    require(mtp_two_slot_hot_path(true, 2, 0, 2, 2), "eligible two-slot MTP2 hot path rejected");
    // Any change in the flag, geometry, draft width, row count or step count keeps the legacy loop.
    require(!mtp_two_slot_hot_path(false, 2, 0, 2, 2), "flag-off enabled the hot path");
    require(!mtp_two_slot_hot_path(true, 1, 0, 2, 2), "MTP1 enabled the hot path");
    require(!mtp_two_slot_hot_path(true, 3, 0, 2, 3), "MTP3 enabled the hot path");
    require(!mtp_two_slot_hot_path(true, 2, 1, 2, 2), "lookup drafts enabled the hot path");
    require(!mtp_two_slot_hot_path(true, 2, 0, 1, 2), "single-slot call enabled the hot path");
    require(!mtp_two_slot_hot_path(true, 2, 0, 3, 2), "three-slot call enabled the hot path");
    require(!mtp_two_slot_hot_path(true, 2, 0, 2, 1), "one-step call enabled the hot path");
    // A single-slot MTP2 round keeps the same width with or without the wide-pair option.
    require(round_drafts(1, 2, true) == round_drafts(1, 2, false),
            "wide pairs changed the single-slot MTP2 width");
    // Three active decoders keep the legacy width and never enter the two-slot hot path.
    require(round_drafts(3, 2, true) == 1 && !mtp_two_slot_hot_path(true, 2, 0, 3, 1),
            "three-slot fallback changed");
}

void one_slot_and_ineligible_rounds_fast_bypass() {
    const bool configured = mtp_wide_pairs_enabled(true, true, 2, 0, kSlots);
    require(configured, "three-slot configured gate rejected wide pairs");
    require(!mtp_wide_pairs_round(1, configured), "lone decoder did not bypass wide pairs");
    require(!mtp_wide_pairs_round(0, configured), "idle round did not bypass wide pairs");
    require(!mtp_wide_pairs_round(3, configured), "three decoders did not bypass wide pairs");
    require(!mtp_wide_pairs_round(4, configured), "four decoders did not bypass wide pairs");
    require(mtp_wide_pairs_round(2, configured), "two decoders did not enable wide pairs");
    require(!mtp_wide_pairs_round(2, false), "disabled gate entered wide pairs");
    // One-slot engines resolve the option off at startup, never entering the wide path.
    const bool one_slot = mtp_wide_pairs_enabled(true, true, 2, 0, 1);
    require(!one_slot && !mtp_wide_pairs_round(1, one_slot),
            "one-slot engine kept wide pairs eligible");
}

void two_one_two_transitions_recompute_round_eligibility() {
    // Active decoder counts across 2 -> 1 -> 2 on a three-slot engine: only the two-active
    // rounds use wide pairs, and the lone round keeps the legacy full width (2 drafts) without
    // carrying wide-pair state into the next pair. Three active rounds take the legacy one-draft
    // limit, then two active resumes the wide pair.
    const bool configured = mtp_wide_pairs_enabled(true, true, 2, 0, kSlots);
    const std::array<std::size_t, 7> active{2, 1, 2, 1, 2, 3, 2};
    const std::array<std::uint32_t, 7> drafts{2, 2, 2, 2, 2, 1, 2};
    for (std::size_t i = 0; i < active.size(); ++i) {
        const bool wide = mtp_wide_pairs_round(active[i], configured);
        require(wide == (active[i] == 2), "transition round had stale wide-pair eligibility");
        require(round_drafts(active[i], 2, wide) == drafts[i],
                "transition round changed the scheduled draft width");
        require(active[i] * drafts[i] <= verification_rows(kSlots, 2, configured),
                "transition round exceeds reserved verification trail");
    }
    // Ordered peer pair 0&1 uses the wide graph before and after each 2->1->2 transition.
    const auto route = [&](std::uint32_t first, std::uint32_t second, bool steered) {
        return pair_graph_route(true, mtp_wide_pairs_round(2, configured), steered, 2, first,
                                second, 3, 3);
    };
    require(route(0, 1, false) == PairGraphRoute::VerifyWide, "0&1 pair lost wide graph");
    require(route(1, 0, false) == PairGraphRoute::VerifyWide, "1&0 pair lost wide graph");
    require(route(0, 1, true) == PairGraphRoute::None, "steered pair must bypass wide graph");
    // After 2->1->2 with another slot surviving, a non-peer pair bypasses the wide graph and
    // runs eager with the same three-token rows.
    const bool two_active = mtp_wide_pairs_round(2, configured);
    require(pair_graph_route(true, two_active, false, 2, 1, 2, 3, 3) ==
                PairGraphRoute::None,
            "non-peer pair 1&2 must bypass the wide graph");
    require(pair_graph_route(true, two_active, false, 2, 0, 2, 3, 3) ==
                PairGraphRoute::None,
            "non-peer pair 0&2 must bypass the wide graph");
    require(2 * 3 <= kProjectionTokens &&
                2 * (3 - 1) <= verification_rows(kSlots, 2, configured),
            "bypassed two-active round does not fit eager limits");
}

void verification_trail_peak_matches_slots() {
    // Legacy MTP2: 1..4 slots use 2,2,3,3 rows.
    const std::array<std::uint32_t, 4> legacy{2, 2, 3, 3};
    for (std::uint32_t slots = 1; slots <= 4; ++slots) {
        require(verification_rows(slots, 2) == legacy[slots - 1],
                "legacy verification_rows changed");
    }
    // Opt-in MTP2: peak is the two-active four-row round for every slot count >= 2.
    require(verification_rows(1, 2, true) == 2, "one-slot wide trail rows");
    require(verification_rows(2, 2, true) == 4, "two-slot wide trail rows");
    require(verification_rows(3, 2, true) == 4, "three-slot wide trail rows");
    require(verification_rows(4, 2, true) == 4, "four-slot wide trail rows");
    require(verification_rows(8, 2, true) == 4, "eight-slot wide trail rows");
    // MTP3 is outside the opt-in and keeps its legacy trail rows.
    for (std::uint32_t slots = 1; slots <= 4; ++slots) {
        require(verification_rows(slots, 3, true) == verification_rows(slots, 3, false),
                "MTP3 trail rows changed by wide pairs");
    }
    // Every possible active count fits the reserved peak, for both legacy and opt-in.
    for (std::uint32_t slots = 1; slots <= 8; ++slots) {
        for (std::uint32_t widest = 0; widest <= 15; ++widest) {
            for (const bool allow : {false, true}) {
                std::uint32_t peak = 0;
                const auto rows = verification_rows(slots, widest, allow);
                for (std::uint32_t n = 1; n <= slots; ++n) {
                    peak = std::max(peak, n * round_drafts(n, widest, allow));
                    require(n * round_drafts(n, widest, allow) <= rows,
                            "a possible verification round exceeds trail rows");
                }
                require(rows == peak, "verification_rows is not the round peak");
            }
        }
    }
}

struct RollbackCase {
    std::vector<std::uint32_t> widths;
    bool fits;
    const char* label;
};

void rollback_offsets_and_holds_stay_in_bounds() {
    constexpr std::uint64_t row_bytes = 0x1000; // symbolic recurrence row stride
    const std::uint32_t trail_rows = verification_rows(kSlots, 2, true); // 4 rows
    const std::array<RollbackCase, 7> cases{{
        {{3}, true, "one active MTP2"},
        {{3, 3}, true, "two active MTP2 wide pair"},
        {{3, 2}, true, "two active uneven draft extents"},
        {{2, 2}, true, "two active legacy MTP1"},
        {{2, 2, 2}, true, "three active fallback"},
        {{3, 3, 3}, false, "three MTP2 rows must not fit"},
        {{4, 4}, false, "two MTP3 rows must not fit"},
    }};
    for (const auto& test : cases) {
        std::uint32_t rows  = 0;
        bool fits           = true;
        std::vector<std::uint64_t> offsets;
        offsets.reserve(test.widths.size());
        for (const auto width : test.widths) {
            if (!width || width - 1 > trail_rows - rows) {
                fits = false;
                break;
            }
            offsets.push_back(std::uint64_t(rows) * row_bytes);
            rows += width - 1;
        }
        require(fits == test.fits, test.label);
        if (!fits) { continue; }
        require(rows <= trail_rows, "layout exceeds trail rows");
        const std::uint64_t trail_bytes = std::uint64_t(trail_rows) * row_bytes;
        for (std::size_t i = 0; i < test.widths.size(); ++i) {
            const auto width   = test.widths[i];
            const auto offset  = offsets[i];
            // Disjoint sequence row ranges.
            if (i) {
                require(offsets[i - 1] + std::uint64_t(test.widths[i - 1] - 1) * row_bytes <=
                            offset,
                        "verification trail ranges overlap");
            }
            // commit() reads row kept-1 for every kept token except the full-width run.
            for (std::uint32_t kept = 1; kept <= width; ++kept) {
                if (kept == width) { continue; }
                const auto start = offset + std::uint64_t(kept - 1) * row_bytes;
                require(start + row_bytes <= trail_bytes,
                        "commit rollback row is outside the verification trail");
            }
            // commit()'s mid-round hold reads row at - base - 1, which is at most width - 2.
            for (std::uint32_t hold = 0; hold + 1 < width; ++hold) {
                const auto start = offset + std::uint64_t(hold) * row_bytes;
                require(start + row_bytes <= trail_bytes,
                        "mid-round hold row is outside the verification trail");
            }
        }
    }
    // Scheduler widths per active count all fit the reserved trail.
    for (std::uint32_t active = 1; active <= kSlots; ++active) {
        const auto drafts = round_drafts(active, 2, true);
        require(active * drafts <= trail_rows,
                "scheduled active count does not fit reserved verification trail");
    }
}

void verification_buffers_fit_the_three_slot_configuration() {
    constexpr std::uint32_t drafts = 2;
    constexpr std::uint32_t width  = drafts + 1;
    // sequence_core.cpp sizes every plane from slots and the configured verify width.
    constexpr std::uint32_t sampled_columns = kSlots * width;
    constexpr std::uint32_t spec_drafts     = kSlots * drafts;
    constexpr std::uint32_t spec_rows       = kSlots * width;
    constexpr std::uint32_t host_spec_ints  = kSlots * (drafts + width + 5);
    constexpr std::uint32_t trail_rows      = verification_rows(kSlots, 2, true);
    require(trail_rows == 4, "three-slot wide trail rows are not four");
    for (std::uint32_t active = 1; active <= kSlots; ++active) {
        // Wide pairs change only the two-active case; one and three stay on their old width.
        const bool wide        = active == 2;
        const auto steps       = round_drafts(active, 2, wide);
        const auto k           = steps; // maximum draft extent in the round
        const auto w           = k + 1; // verification tokens per active row
        const auto columns     = active * w;
        require(columns <= sampled_columns, "sampled columns exceed rows * width");
        require(columns <= kProjectionTokens, "round tokens exceed projection_tokens");
        require(active * k <= spec_drafts, "spec_drafts plane overflows");
        require(active * w <= spec_rows, "spec_targets/spec_licensed planes overflow");
        require(active * k <= spec_drafts, "spec draft count exceeds allocated drafts");
        // host_spec: b*(k) drafts, b extents, b positions, b*w licensed, b starts.
        const std::uint32_t host_used = active * (k + 4 + w + 1);
        require(host_used <= host_spec_ints, "host_spec staging overflows");
        require(active * k <= kSlots * drafts, "draft plane exceeds its allocation");
        require(active * (w - 1) <= trail_rows, "verification needs more trail rows");
        require(active <= kSlots, "active count exceeds configured slots");
    }
    // Without wide pairs a three-active MTP2 round would need 9 tokens and 6 trail rows.
    require(3 * width > kProjectionTokens && 3 * (width - 1) > trail_rows,
            "three active wide rows should be rejected by capacity");
}

void graph_eligibility_and_eager_fallback() {
    // Model Executor::together(): a pair graph is selected only for a two-row group in slot
    // order 0&1 (the peer is slot^1), not steered, verifies, widths 3/3, wide pairs on and
    // captured/ready. Everything else runs the same widths eagerly.
    const auto pair_graph = [](const std::vector<int>& active_slots, bool steered, bool ready) {
        if (active_slots.size() != 2) { return false; }
        const auto route = pair_graph_route(
            true, true, steered, 2, std::uint32_t(active_slots[0]),
            std::uint32_t(active_slots[1]), 3, 3);
        return route == PairGraphRoute::VerifyWide && ready;
    };
    require(pair_graph({0, 1}, false, true), "eligible 0&1 pair must use pair_verify_wide");
    require(!pair_graph({0, 1}, true, true), "steered 0&1 pair must fall back eager");
    require(!pair_graph({0, 1}, false, false), "unready graph must fall back eager");
    require(!pair_graph({0, 2}, false, true), "slots 0&2 have no pair graph");
    require(!pair_graph({1, 2}, false, true), "slots 1&2 have no pair graph");
    require(!pair_graph({0, 1, 2}, false, true), "three active rows have no pair graph");
    require(pair_graph_route(false, true, false, 2, 0, 1, 1, 1) == PairGraphRoute::Decode,
            "two-row decode lost pair decode graph");
    require(pair_graph_route(true, true, false, 2, 0, 1, 2, 2) == PairGraphRoute::Verify,
            "two-row MTP1 verify lost pair verify graph");
    require(pair_graph_route(true, false, false, 2, 0, 1, 3, 3) == PairGraphRoute::None,
            "disabled wide pairs selected wide pair graph");
    require(pair_graph_route(true, true, false, 2, 0, 1, 3, 2) == PairGraphRoute::None,
            "mixed widths selected wide pair graph");
    require(pair_graph_route(true, true, false, 1, 0, 1, 3, 3) == PairGraphRoute::None,
            "uncaptured pair slots selected wide pair graph");
    // Eager fallback carries the same three-token rows and fits one packed projection call;
    // the trail layout offset for the second sequence is (width - 1) rows == 2 rows.
    for (const auto active : {1U, 2U, 3U}) {
        const bool wide  = active == 2;
        const auto steps = round_drafts(active, 2, wide);
        const auto width = steps + 1;
        require(active * width <= kProjectionTokens,
                "eager fallback round exceeds projection_tokens");
        require(active * (width - 1) <= verification_rows(kSlots, 2, true),
                "eager fallback trail rows exceed allocation");
    }
    // Pair graph capture binding: first sequence starts at trail row 0, second at width-1 = 2.
    const std::uint64_t row_bytes = 0x1000;
    const auto first_offset       = std::uint64_t(0) * row_bytes;
    const auto second_offset      = std::uint64_t(3 - 1) * row_bytes;
    require(first_offset == 0 && second_offset == 2 * row_bytes &&
                second_offset + row_bytes * 2 ==
                    std::uint64_t(verification_rows(kSlots, 2, true)) * row_bytes,
            "wide pair graph trail offsets do not match verify() layout");
}

} // namespace

int main() {
    try {
        legacy_and_serial_paths_are_unchanged();
        only_two_active_decoders_keep_mtp2();
        three_or_more_active_decoders_fall_back();
        trait_and_fallback_gates();
        two_slot_hot_path_is_opt_in_with_legacy_fallback();
        one_slot_and_ineligible_rounds_fast_bypass();
        two_one_two_transitions_recompute_round_eligibility();
        verification_trail_peak_matches_slots();
        rollback_offsets_and_holds_stay_in_bounds();
        verification_buffers_fit_the_three_slot_configuration();
        graph_eligibility_and_eager_fallback();
        std::printf("MTP wide-pair contract checks passed\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
