// The host side of every MoE family's host and disk experts: the expert tier must fill free slots
// first, swap a candidate in only when its count beats the victim's, times the gain ratio, by the
// gain, pair the hottest candidates with the coldest victims of their own pool, order a round by
// gain over every pool, cap it, decay the counts, admit a candidate over a held expert its count
// beats, never one its call routes, and seed a profile's and add a prompt's counts at the steady
// sum the decay settles to. The split must give the CPU more of the misses when copies turn out slow and
// fewer when its products do, and probe a side it left unused. The pinned pool must run every index
// of a job exactly once, run after run, rethrow a job's failure, run a side once on the calling
// thread, finish every job before a failing side's error and stamp its last job's end before it
// returns; row tasks must cover a phase's rows once in about three tasks per thread.
#include "core/cpu_spin_pool.h"
#include "core/expert_lookahead.h"
#include "core/expert_split.h"
#include "core/expert_tier.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <span>
#include <string>
#if defined(__linux__)
#    include <sched.h>
#endif
#include <thread>
#include <tuple>
#include <vector>

using namespace ninfer;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

bool near(float a, float b) { return std::fabs(a - b) < 1e-4F; }

// The rule's arithmetic with plain constants (decay 0.7, gain 1.5, no ratio): the defaults are a
// measured policy, which these checks do not restate.
ExpertTierOptions plain(std::uint32_t every, std::uint32_t swaps = 96) {
    return {.every = every, .swaps = swaps, .decay = 0.7F, .min_gain = 1.5F, .min_count = 2.0F,
            .gain_ratio = 1.0F};
}

void tier_rounds() {
    using State = ExpertTier::State;
    // Two layers of eight experts, each with its own pool; a round every second pass.
    ExpertTier tier({8, 8}, {0, 1}, plain(2));
    tier.set_free(0, 2);
    for (std::int32_t e = 0; e < 4; ++e) { tier.set(1, e, State::Held); }
    tier.route(0, std::vector<std::int32_t>{1, 1, 1, 2, 2, 3, -1, 8});
    tier.route(1, std::vector<std::int32_t>{5, 5, 5, 5, 6, 6, 6, 0});
    require(near(tier.count(0, 1), 3) && near(tier.count(0, 3), 1), "routes count once per pair");
    require(tier.end_pass().empty(), "no round before `every` passes");
    const auto swaps = tier.end_pass();
    // Layer 0 fills its free slots with experts 1 and 2 (3 is below min_count); layer 1 swaps 5
    // and 6 for its coldest held experts 1 and 2 (0 was routed once), best gain first.
    require(swaps.size() == 4, "a round's swaps: " + std::to_string(swaps.size()));
    require(swaps[0].layer == 1 && swaps[0].in == 5 && swaps[0].out_layer == 1 && swaps[0].out == 1 &&
                near(swaps[0].gain, 4),
            "the best gain comes first");
    require(swaps[1].layer == 0 && swaps[1].in == 1 && swaps[1].out == -1, "a free slot needs no victim");
    require(swaps[2].layer == 1 && swaps[2].in == 6 && swaps[2].out == 2, "the next coldest leaves next");
    require(swaps[3].layer == 0 && swaps[3].in == 2 && swaps[3].out == -1, "the second free slot");
    require(near(tier.count(1, 5), 4 * 0.7F), "a round decays every count");

    // A gain below min_gain swaps nothing; the cap keeps the best.
    ExpertTier close({4}, {0}, plain(1));
    close.set(0, 0, State::Held);
    close.route(0, std::vector<std::int32_t>{0, 0, 1, 1, 1});
    require(close.end_pass().empty(), "a candidate one route ahead does not swap");
    ExpertTier capped({4, 4}, {0, 1}, plain(1, 1));
    capped.set(0, 0, State::Held);
    capped.set(1, 0, State::Held);
    capped.route(0, std::vector<std::int32_t>{1, 1, 1});
    capped.route(1, std::vector<std::int32_t>{1, 1, 1, 1, 1});
    const auto best = capped.end_pass();
    require(best.size() == 1 && best[0].layer == 1 && best[0].in == 1, "the cap keeps the best swap");
    // Pending experts are neither candidates nor victims.
    ExpertTier pending({4}, {0}, plain(1));
    pending.set(0, 0, State::Pending);
    pending.set(0, 1, State::Held);
    pending.route(0, std::vector<std::int32_t>{0, 0, 0, 0, 0});
    require(pending.end_pass().empty(), "a pending expert is no candidate");
}

void tier_admission() {
    using State = ExpertTier::State;
    ExpertTier tier({8}, {0}, plain(0));
    for (std::int32_t e = 0; e < 4; ++e) { tier.set(0, e, State::Held); }
    tier.route(0, std::vector<std::int32_t>{0, 0, 0, 1, 2, 2});
    require(tier.end_pass().empty(), "every = 0 runs no rounds");
    std::vector<unsigned char> busy(8, 0);
    // Coldest first: 3 (0 routes), 1 (1), 2 (2), 0 (3).
    require(tier.admission_victim(0, 7, 1, busy).expert < 0, "one pair does not beat 0 + 1.5");
    busy[3] = 1;
    const auto first = tier.admission_victim(0, 7, 3, busy);
    require(first.expert == 1, "the coldest expert the call does not route leaves");
    tier.set(0, 1, State::Out);
    const auto second = tier.admission_victim(0, 6, 5, busy);
    require(second.expert == 2, "an expert that left is not offered again");
    tier.set(0, 2, State::Out);
    require(tier.admission_victim(0, 5, 2, busy).expert < 0, "a cold candidate beats no warmer expert");
    require(tier.end_pass().empty(), "a pass ends");
    std::fill(busy.begin(), busy.end(), 0);
    // Routed since the pass began, expert 3 is no longer the one to beat.
    tier.route(0, std::vector<std::int32_t>(6, 3));
    require(tier.admission_victim(0, 7, 4, busy).expert < 0, "no held expert is cold enough");
    require(tier.admission_victim(0, 7, 5, busy).expert == 0, "the scan passes the warmed expert");

    // One pool for two layers: the victim may be another layer's.
    ExpertTier shared({4, 4}, {0, 0}, plain(0));
    shared.set(1, 2, State::Held);
    shared.set(0, 1, State::Held);
    shared.route(0, std::vector<std::int32_t>{1, 1, 1});
    require(shared.end_pass().empty(), "a pass ends");
    const auto other = shared.admission_victim(0, 3, 2, std::vector<unsigned char>(4, 0));
    require(other.layer == 1 && other.expert == 2, "a shared pool's coldest expert may be another layer's");
}

// A layer's counts settle near every * routes / (1 - decay): a routing profile seeds them at that sum
// in its shares, a prompt's routes join them and scale down to it, and the coldest seeded expert is
// the one an admission takes first.
void tier_settle() {
    using State = ExpertTier::State;
    const auto close = [](float a, double b) { return std::fabs(double(a) - b) <= 1e-5 * (1 + std::fabs(b)); };
    ExpertTier tier({4}, {0}, {.every = 4, .decay = 0.75F, .min_gain = 1.5F, .gain_ratio = 1.5F});
    require(close(tier.steady(8), 128), "the steady sum is 4 passes of 8 routes over 1 - 0.75");
    ExpertTier none({4}, {0}, plain(0));
    require(none.steady(8) == 0, "without rounds no sum is steady");
    none.seed(0, std::vector<std::uint64_t>{5, 0, 0, 0}, 8);
    require(close(none.count(0, 0), 5), "without a steady sum a seed keeps its counts");

    tier.set(0, 0, State::Held);
    tier.set(0, 1, State::Held);
    tier.seed(0, std::vector<std::uint64_t>{300, 100, 0, 0}, 8);
    require(close(tier.count(0, 0), 96) && close(tier.count(0, 1), 32) && close(tier.count(0, 2), 0),
            "a seed takes the profile's shares of the steady sum");
    const std::vector<unsigned char> busy(4, 0);
    // 1.5 * 32 + 1.5 = 49.5: 49 pairs do not take expert 1's slot, 50 do; expert 0 stays.
    require(tier.admission_victim(0, 3, 49, busy).expert < 0, "a candidate below the ratio waits");
    require(tier.admission_victim(0, 3, 50, busy).expert == 1, "the coldest seeded expert leaves first");

    // A short prompt joins as is; a long one scales the layer down to the steady sum.
    tier.prompt(0, std::vector<std::uint32_t>{0, 0, 0, 0}, 8);
    require(close(tier.count(0, 0), 96), "an empty prompt changes nothing");
    tier.prompt(0, std::vector<std::uint32_t>{0, 0, 1000, 0}, 8);
    const double scale = 128.0 / 1128.0;
    require(close(tier.count(0, 0), 96 * scale) && close(tier.count(0, 1), 32 * scale) &&
                close(tier.count(0, 2), 1000 * scale),
            "a long prompt scales the layer down to the steady sum");
    require(tier.admission_victim(0, 3, 50, busy).expert == 1, "a prompt keeps the cold order current");

    // A settle swaps every candidate its rule admits, past the round's cap, and decays nothing.
    ExpertTier wide({8}, {0}, plain(4, 1));
    for (std::int32_t e = 0; e < 4; ++e) { wide.set(0, e, State::Held); }
    wide.prompt(0, std::vector<std::uint32_t>{0, 0, 0, 0, 9, 9, 9, 9}, 8);
    const auto settled = wide.settle();
    require(settled.size() == 4 && settled[0].in == 4 && settled[0].out == 0,
            "a settle takes every swap, hottest candidate for the coldest victim first");
    require(close(wide.count(0, 4), 9), "a settle decays nothing");

    bool refused = false;
    try {
        tier.prompt(0, std::vector<std::uint32_t>{1, 2, 3}, 8);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "a prompt of another layer's size is refused");
    refused = false;
    try {
        ExpertTier bad({4}, {0}, {.gain_ratio = 0.5F});
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "a gain ratio below 1 is refused");
}

// A prompt's routes accumulate over all its wide calls when prompt_accumulate is set: a long
// prompt's chunks add up instead of each rescaling the layer to the steady sum, and settle()
// scales the layer down once and swaps the prompt's most routed experts into the cache under the
// settle thresholds, even when the round's thresholds would admit none of them.
void tier_prompt_accumulates() {
    using State = ExpertTier::State;
    const auto close = [](float a, double b) {
        return std::fabs(double(a) - b) <= 1e-5 * (1 + std::fabs(b));
    };
    ExpertTierOptions options;
    options.every             = 4;
    options.swaps             = 64;
    options.decay             = 0.75F;
    options.min_gain          = 2.0F;
    options.min_count         = 2.0F;
    options.gain_ratio        = 1.5F;
    options.prompt_accumulate = true;
    options.settle_gain_ratio = 1.05F;
    options.settle_min_gain   = 0.1F;
    options.settle_min_count  = 0.1F;

    ExpertTier tier({8}, {0}, options);
    for (std::int32_t e = 0; e < 4; ++e) { tier.set(0, e, State::Held); }
    // Two chunks: experts 4..7 get 60, 50, 5 and 1 routes; the sum 116 stays below steady(8)=128.
    tier.prompt(0, std::vector<std::uint32_t>{0, 0, 0, 0, 30, 20, 3, 1}, 8);
    tier.prompt(0, std::vector<std::uint32_t>{0, 0, 0, 0, 30, 30, 2, 0}, 8);
    require(close(tier.count(0, 4), 60) && close(tier.count(0, 5), 50) &&
                close(tier.count(0, 6), 5) && close(tier.count(0, 7), 1),
            "prompt routes accumulate over chunks without rescaling");
    const auto settled = tier.settle();
    require(settled.size() == 4 && settled[0].in == 4 && settled[0].out == 0 &&
                settled[1].in == 5 && settled[1].out == 1 && settled[2].in == 6 &&
                settled[2].out == 2 && settled[3].in == 7 && settled[3].out == 3,
            "settle swaps the prompt's most routed experts into the cache");
    require(close(tier.count(0, 4), 60), "a settle decays nothing");

    // A long prompt's accumulated sum is scaled down to steady(8)=128 once, at settle.
    ExpertTier long_prompt({4}, {0}, options);
    long_prompt.set(0, 0, State::Held);
    long_prompt.prompt(0, std::vector<std::uint32_t>{0, 100, 0, 0}, 8);
    long_prompt.prompt(0, std::vector<std::uint32_t>{0, 100, 0, 0}, 8);
    require(close(long_prompt.count(0, 1), 200), "the accumulated sum stays above steady");
    const auto scaled = long_prompt.settle();
    require(scaled.size() == 1 && scaled[0].in == 1 && scaled[0].out == 0,
            "a long accumulated prompt swaps at settle");
    require(close(long_prompt.count(0, 1), 128),
            "settle scales the accumulated prompt down to the steady sum");

    // The settle thresholds are separate from the round's: with the round's defaults no swap happens.
    ExpertTierOptions strict = options;
    strict.settle_gain_ratio = strict.settle_min_gain = strict.settle_min_count = -1.0F;
    ExpertTier strict_tier({8}, {0}, strict);
    for (std::int32_t e = 0; e < 4; ++e) {
        strict_tier.set(0, e, State::Held);
        strict_tier.route(0, e, 0.4F);
    }
    strict_tier.prompt(0, std::vector<std::uint32_t>{0, 0, 0, 0, 1, 1, 0, 0}, 8);
    require(strict_tier.settle().empty(), "the round's thresholds admit no prompt expert");
    require(close(strict_tier.count(0, 4), 1), "an unsettled prompt keeps its counts");
    ExpertTier loose_tier({8}, {0}, options);
    for (std::int32_t e = 0; e < 4; ++e) {
        loose_tier.set(0, e, State::Held);
        loose_tier.route(0, e, 0.4F);
    }
    loose_tier.prompt(0, std::vector<std::uint32_t>{0, 0, 0, 0, 1, 1, 0, 0}, 8);
    require(loose_tier.settle().size() == 2, "the settle thresholds admit the prompt's experts");

    // Invalid settle options are refused.
    bool refused = false;
    try {
        ExpertTier bad({4}, {0}, {.settle_gain_ratio = 0.5F});
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "a settle gain ratio below 1 is refused");
    refused = false;
    try {
        ExpertTier bad({4}, {0}, {.settle_min_gain = std::numeric_limits<float>::quiet_NaN()});
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "a settle min gain below -1 is refused");
}

// The Mistral 5 long-prompt policy (src/models/mistral5/executor.cpp): 512 experts a layer,
// top-10 routes, a 2-chunk short prompt's profile-seeded slots (experts 100..139 of each layer)
// and a skewed long prompt whose hot experts (0..49 of each layer) route 20 times as often as the
// rest. With the prompt's routes accumulated over every chunk and the settle thresholds, the
// 80 shared slots end holding the prompt's hottest experts, not the stale profile's.
void tier_mistral5_long_prompt() {
    using State = ExpertTier::State;
    ExpertTierOptions options;
    options.every             = 4;
    options.swaps             = 64;
    options.decay             = 0.95F;
    options.min_gain          = 0.5F;
    options.min_count         = 0.25F;
    options.gain_ratio        = 1.2F;
    options.prompt_accumulate = true;
    options.settle_gain_ratio = 1.05F;
    options.settle_min_gain   = 0.1F;
    options.settle_min_count  = 0.1F;

    ExpertTier tier({512, 512}, {0, 0}, options);
    tier.set_free(0, 0);
    std::vector<ExpertTier::State> states(1024, State::Out);
    for (std::size_t l = 0; l < 2; ++l) {
        for (std::int32_t e = 100; e < 140; ++e) {
            tier.set(l, e, State::Held);
            states[l * 512 + std::size_t(e)] = State::Held;
        }
        std::vector<std::uint64_t> seed(512, 0);
        for (std::int32_t e = 100; e < 140; ++e) { seed[std::size_t(e)] = 1; }
        tier.seed(l, seed, 10);
    }
    std::vector<std::uint32_t> chunk(512, 0);
    const std::uint64_t weights = 50 * 20 + 462;
    for (std::size_t l = 0; l < 2; ++l) {
        for (std::int32_t e = 0; e < 50; ++e) {
            chunk[std::size_t(e)] = std::uint32_t(20480ULL * 20 / weights);
        }
        for (std::int32_t e = 50; e < 512; ++e) {
            chunk[std::size_t(e)] = std::uint32_t(20480ULL / weights);
        }
        for (int c = 0; c < 32; ++c) { tier.prompt(l, chunk, 10); }
    }
    const auto swaps = tier.settle();
    require(swaps.size() == 80, "every stale slot is traded for a hot prompt expert: " +
                                    std::to_string(swaps.size()));
    for (const auto& swap : swaps) {
        require(swap.in >= 0 && swap.in < 50, "a settle candidate is one of the prompt's hot experts");
        require(swap.out >= 100 && swap.out < 140, "a settle victim is one of the profile's cold experts");
        states[std::size_t(swap.out_layer) * 512 + std::size_t(swap.out)] = State::Out;
        states[std::size_t(swap.layer) * 512 + std::size_t(swap.in)] = State::Held;
    }
    std::size_t hot = 0;
    for (std::size_t i = 0; i < states.size(); ++i) {
        if (states[i] == State::Held) {
            ++hot;
            require(i % 512 < 50, "the cache holds the prompt's hottest experts only");
        }
    }
    require(hot == 80, "the cache keeps its 80 slots");
}

// prompt_weight blends the counts held before the prompt (the profile seed or earlier counts)
// with the prompt's own route shares, each side scaled to the steady sum; prompt_settle=false
// refreshes the counts without returning swaps.
void tier_prompt_blend() {
    const auto close = [](float a, double b) {
        return std::fabs(double(a) - b) <= 1e-4 * (1 + std::fabs(b));
    };
    ExpertTierOptions options;
    options.every             = 4;
    options.decay             = 0.75F;
    options.prompt_accumulate = true;
    options.prompt_weight     = 0.5F;
    options.settle_gain_ratio = 1.05F;
    options.settle_min_gain   = 0.1F;
    options.settle_min_count  = 0.1F;
    ExpertTier tier({4}, {0}, options);
    tier.seed(0, std::vector<std::uint64_t>{100, 100, 0, 0}, 8); // steady(8)=128 -> 64,64,0,0
    tier.set(0, 0, ExpertTier::State::Held);
    tier.set(0, 1, ExpertTier::State::Held);
    tier.prompt(0, std::vector<std::uint32_t>{0, 200, 0, 0}, 8);
    (void)tier.settle();
    require(close(tier.count(0, 0), 32) && close(tier.count(0, 1), 96),
            "half prior / half prompt shares sum to the steady sum");

    // prompt_weight is the prompt's share: 0.25 keeps 75% of the prior and 25% of the prompt.
    ExpertTierOptions blended = options;
    blended.prompt_weight     = 0.25F;
    ExpertTier prior_heavy({4}, {0}, blended);
    prior_heavy.seed(0, std::vector<std::uint64_t>{100, 0, 0, 0}, 8); // steady 128 -> expert 0 = 128
    prior_heavy.prompt(0, std::vector<std::uint32_t>{0, 100, 0, 0}, 8);
    (void)prior_heavy.settle();
    require(close(prior_heavy.count(0, 0), 96) && close(prior_heavy.count(0, 1), 32),
            "prompt_weight=0.25 is 75% prior / 25% prompt");

    // With no prior, the prompt takes the whole weight; prompt_settle=false returns no swaps.
    ExpertTierOptions off = options;
    off.prompt_settle = false;
    ExpertTier prompt_only({4}, {0}, off);
    prompt_only.prompt(0, std::vector<std::uint32_t>{0, 100, 0, 0}, 8);
    require(prompt_only.settle().empty(), "prompt_settle=false returns no swaps");
    require(close(prompt_only.count(0, 1), 128), "a prompt without a prior scales to steady alone");
    require(prompt_only.count(0, 0) == 0.0F, "an unrouted expert stays at zero");

    // swap_free_slots=false leaves free slots alone; rounds still swap held slots.
    ExpertTier free_tier({4}, {0}, {.every = 1, .swaps = 4, .decay = 1.0F, .min_gain = 0.5F,
                                  .min_count = 0.5F, .gain_ratio = 1.0F, .swap_free_slots = false});
    free_tier.set_free(0, 2);
    free_tier.route(0, std::vector<std::int32_t>{1, 1, 1});
    require(free_tier.end_pass().empty(), "no round uses a free slot when swap_free_slots is off");

    // A prompt_weight outside 0..1 is refused.
    bool refused = false;
    try {
        ExpertTier bad({4}, {0}, {.prompt_weight = 1.5F});
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "a prompt weight above 1 is refused");
}

// The tier as a plain whole sort states it: held experts coldest first as the pass ended (lower
// entry first among equals), candidates hottest first, every pool's swaps until the first one that
// does not gain, the best `swaps` of them over all pools.
struct WholeSortTier {
    std::vector<std::uint32_t> pool_of; // by entry
    std::vector<float> counts;
    std::vector<ExpertTier::State> states;
    std::vector<std::uint32_t> free;
    std::vector<std::vector<std::size_t>> cold;
    std::vector<std::size_t> next;
    ExpertTierOptions options;
    std::uint32_t passes = 0;

    void refresh() {
        for (auto& list : cold) { list.clear(); }
        for (std::size_t i = 0; i < counts.size(); ++i) {
            if (states[i] == ExpertTier::State::Held) { cold[pool_of[i]].push_back(i); }
        }
        for (auto& list : cold) {
            std::stable_sort(list.begin(), list.end(),
                             [&](std::size_t a, std::size_t b) { return counts[a] < counts[b]; });
        }
        std::fill(next.begin(), next.end(), 0);
    }

    std::int64_t victim(std::size_t entry, float pairs, const std::vector<unsigned char>& busy) {
        const float candidate = counts[entry] + pairs;
        auto& list            = cold[pool_of[entry]];
        auto& first           = next[pool_of[entry]];
        while (first < list.size() && states[list[first]] != ExpertTier::State::Held) { ++first; }
        std::size_t held = 0;
        for (std::size_t at = first; at < list.size() && held < 32; ++at) {
            const std::size_t i = list[at];
            if (states[i] != ExpertTier::State::Held) { continue; }
            ++held;
            if (busy[i] != 0) { continue; }
            if (candidate >= options.gain_ratio * counts[i] + options.min_gain) {
                return std::int64_t(i);
            }
        }
        return -1;
    }

    std::vector<std::tuple<std::size_t, std::int64_t, float>> end_pass() {
        std::vector<std::tuple<std::size_t, std::int64_t, float>> swaps;
        if (++passes >= options.every) {
            passes = 0;
            for (std::uint32_t pool = 0; pool < cold.size(); ++pool) {
                std::vector<std::size_t> in, out;
                for (std::size_t i = 0; i < counts.size(); ++i) {
                    if (pool_of[i] != pool) { continue; }
                    if (states[i] == ExpertTier::State::Held) {
                        out.push_back(i);
                    } else if (states[i] == ExpertTier::State::Out &&
                               counts[i] >= options.min_count) {
                        in.push_back(i);
                    }
                }
                std::stable_sort(in.begin(), in.end(), [&](std::size_t a, std::size_t b) {
                    return counts[a] > counts[b];
                });
                std::stable_sort(out.begin(), out.end(), [&](std::size_t a, std::size_t b) {
                    return counts[a] < counts[b];
                });
                std::size_t n = 0;
                for (std::size_t c = 0; c < in.size(); ++c) {
                    if (c < free[pool]) {
                        swaps.emplace_back(in[c], -1, counts[in[c]]);
                        continue;
                    }
                    if (n == out.size()) { break; }
                    const float gain = counts[in[c]] - options.gain_ratio * counts[out[n]];
                    if (gain < options.min_gain) { break; }
                    swaps.emplace_back(in[c], std::int64_t(out[n++]), gain);
                }
            }
            std::stable_sort(swaps.begin(), swaps.end(), [](const auto& a, const auto& b) {
                return std::get<2>(a) > std::get<2>(b);
            });
            if (swaps.size() > options.swaps) { swaps.resize(options.swaps); }
            for (auto& count : counts) { count *= options.decay; }
        }
        refresh();
        return swaps;
    }
};

// Thousands of held experts: a pass orders only the coldest few hundred, the scans of a pass may
// pass all of them, and a round pairs a few hundred candidates with victims. Every victim and
// every round must be those of the whole sort, many passes in a row, with counts that tie, with
// and without a gain ratio.
void tier_matches_whole_sort(float gain_ratio) {
    using State                     = ExpertTier::State;
    constexpr std::uint32_t kLayers = 3, kExperts = 700;
    // Layers 0 and 1 share pool 0 (1,400 entries), layer 2 owns pool 1.
    const ExpertTierOptions options{.every = 2, .swaps = 96, .decay = 0.7F, .min_gain = 1.5F, .gain_ratio = gain_ratio};
    ExpertTier tier(std::vector<std::uint32_t>(kLayers, kExperts), {0, 0, 1}, options);
    WholeSortTier whole;
    whole.options = options;
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        for (std::uint32_t e = 0; e < kExperts; ++e) { whole.pool_of.push_back(l < 2 ? 0 : 1); }
    }
    const std::size_t entries = whole.pool_of.size();
    whole.counts.assign(entries, 0);
    whole.states.assign(entries, State::Out);
    whole.free.assign(2, 0);
    whole.cold.resize(2);
    whole.next.assign(2, 0);
    const auto at = [](std::size_t i) {
        return std::pair{std::uint32_t(i / kExperts), std::int32_t(i % kExperts)};
    };
    const auto set = [&](std::size_t i, State state) {
        const auto [l, e] = at(i);
        tier.set(l, e, state);
        whole.states[i] = state;
    };
    std::uint64_t seed = 12345;
    const auto random  = [&](std::uint64_t n) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return (seed >> 33) % n;
    };
    for (std::size_t i = 0; i < entries; ++i) {
        if (random(10) < 8) { set(i, State::Held); }
    }
    std::size_t victims = 0, swapped = 0;
    for (int pass = 0; pass < 40; ++pass) {
        // Routes: small integer counts, so many experts tie.
        for (int r = 0; r < 3000; ++r) {
            const std::size_t i = random(4) == 0 ? random(60) : random(entries);
            const auto [l, e]   = at(i);
            const float pairs   = float(1 + random(3));
            tier.route(l, e, pairs);
            whole.counts[i] += pairs;
        }
        // Misses: admissions take victims; on some passes the 600 coldest of pool 0 leave first,
        // so its scans reach past the experts a pass orders.
        if (pass % 3 == 1) {
            const auto coldest = whole.cold[0];
            for (std::size_t c = 0; c < coldest.size() && c < 600; ++c) {
                set(coldest[c], State::Out);
            }
        }
        for (int m = 0; m < 40; ++m) {
            const std::size_t miss = random(entries);
            if (whole.states[miss] != State::Out) { continue; }
            const auto [l, e] = at(miss);
            std::vector<unsigned char> busy(entries, 0), layer_busy(kExperts, 0);
            for (int b = 0; b < 6; ++b) {
                const std::size_t routed      = l * kExperts + random(kExperts);
                busy[routed]                  = 1;
                layer_busy[routed % kExperts] = 1;
            }
            const float pairs   = float(random(40));
            const auto expected = whole.victim(miss, pairs, busy);
            const auto got      = tier.admission_victim(l, e, pairs, layer_busy);
            const std::int64_t got_entry =
                got.expert < 0 ? -1 : std::int64_t(got.layer) * kExperts + got.expert;
            require(got_entry == expected, "pass " + std::to_string(pass) + ": admission victim " +
                                               std::to_string(got_entry) + " instead of " +
                                               std::to_string(expected));
            if (expected >= 0) {
                set(std::size_t(expected), State::Out);
                set(miss, State::Held);
                ++victims;
            }
        }
        const std::uint32_t free0 = std::uint32_t(random(150)), free1 = std::uint32_t(random(3));
        tier.set_free(0, free0);
        tier.set_free(1, free1);
        whole.free          = {free0, free1};
        const auto swaps    = tier.end_pass();
        const auto expected = whole.end_pass();
        require(swaps.size() == expected.size(),
                "pass " + std::to_string(pass) + ": " + std::to_string(swaps.size()) +
                    " swaps instead of " + std::to_string(expected.size()));
        for (std::size_t s = 0; s < swaps.size(); ++s) {
            const auto& [in, out, gain] = expected[s];
            const bool same =
                std::size_t(swaps[s].layer) * kExperts + std::size_t(swaps[s].in) == in &&
                (out < 0 ? swaps[s].out < 0
                         : std::size_t(swaps[s].out_layer) * kExperts + std::size_t(swaps[s].out) ==
                               std::size_t(out)) &&
                swaps[s].gain == gain;
            require(same,
                    "pass " + std::to_string(pass) + ": swap " + std::to_string(s) + " differs");
        }
        for (const auto& [in, out, gain] : expected) {
            if (out >= 0) { set(std::size_t(out), State::Out); }
            set(in, State::Held);
            ++swapped;
        }
        require(std::fabs(tier.count(0, 0) - whole.counts[0]) <= 1e-6F * (1 + whole.counts[0]),
                "counts decay alike");
    }
    require(victims > 50 && swapped > 100,
            "the scenario admits and swaps: " + std::to_string(victims) + " victims, " +
                std::to_string(swapped) + " swaps");
}

void split() {
    // Ten missing experts of 2 MB, one pair each.
    const std::vector<int> pairs(10, 1);
    ExpertSplit slow_copies;
    for (int i = 0; i < 400; ++i) {
        slow_copies.copied(10.0, 10000.0);    // 1 GB/s
        slow_copies.computed(10.0, 500.0);    // 20 GB/s of work
    }
    ExpertSplit slow_cpu;
    for (int i = 0; i < 400; ++i) {
        slow_cpu.copied(10.0, 400.0);         // 25 GB/s
        slow_cpu.computed(10.0, 20000.0);     // 0.5 GB/s of work
    }
    const auto fast_cpu_share = slow_copies.cpu_count(pairs, 2.0);
    const auto slow_cpu_share = slow_cpu.cpu_count(pairs, 2.0);
    require(fast_cpu_share > slow_cpu_share,
            "slow copies give the CPU more: " + std::to_string(fast_cpu_share) + " vs " +
                std::to_string(slow_cpu_share));
    require(fast_cpu_share >= 8 && slow_cpu_share == 0, "the faster side takes nearly all");
    // A side left out for eight calls takes one expert.
    std::size_t probes = 0;
    for (int call = 0; call < 9; ++call) { probes += slow_cpu.cpu_count(pairs, 2.0); }
    require(probes == 1, "the CPU is probed once in nine calls: " + std::to_string(probes));
    require(ExpertSplit::cpu_work(2.0, 5) > ExpertSplit::cpu_work(2.0, 1), "more pairs, more work");
    // A wide call's first experts (more pairs than the CPU takes) stay on the GPU whatever the
    // times; the CPU's share comes from the rest.
    for (const std::size_t least : {std::size_t(4), std::size_t(10), std::size_t(12)}) {
        const auto share = slow_copies.cpu_count(pairs, 2.0, least);
        require(share <= (least < pairs.size() ? pairs.size() - least : 0),
                "the first " + std::to_string(least) + " stay on the GPU: " +
                    std::to_string(share));
    }
    require(slow_copies.cpu_count(pairs, 2.0, 4) >= 5, "the faster CPU takes nearly all the rest");
    // A family's CPU prior starts the split near its kernel's speed: with the AVX2 rows' prior
    // (33 us/MB against copies' 50 us/MB) the CPU takes more of the same misses from the start,
    // and a fast CPU under the generic prior reaches that share within a few measurements.
    ExpertSplit avx2_prior;
    avx2_prior.set_cpu_prior(20.0, 33.0);
    const auto tuned_share = avx2_prior.cpu_count(pairs, 2.0);
    require(tuned_share >= 5 && tuned_share < 10,
            "the AVX2 CPU prior starts with most, not all, misses: " + std::to_string(tuned_share));
    ExpertSplit adaptive;
    std::size_t adapted_share = 0;
    for (int call = 0; call < 4; ++call) {
        adapted_share = adaptive.cpu_count(pairs, 2.0);
        // 10 experts of 2 MB: copies 500 us, fast CPU products 250 us, as measured when both ran.
        adaptive.copied(20.0, 500.0);
        adaptive.computed(20.0, 250.0);
    }
    require(adapted_share >= 5, "auto reaches the faster CPU's share within four calls: " +
                                    std::to_string(adapted_share));
}

void pool() {
    std::vector<CpuCore> hybrid{{1, 3, 0}};
    for (int i = 16; i < 32; ++i) { hybrid.push_back({0, 1ULL << i, 0}); }
    for (int i = 0; i < 16; i += 2) { hybrid.push_back({0, 3ULL << i, 1}); }
    const auto full = select_core_cpus(hybrid, 0, 0xffffffff);
    require(full.size() == 24 && full[0] == 0 && full[8] == 16, "performance cores first");
    require(select_core_cpus(hybrid, 0, 0xffff) == std::vector<int>{0, 2, 4, 6, 8, 10, 12, 14} &&
                select_core_cpus(hybrid, 0, 0xaaaa) == std::vector<int>{1, 3, 5, 7, 9, 11, 13, 15},
            "choose an allowed sibling on each core");
    require(select_core_cpus(hybrid, 1, 2) == std::vector<int>{65} &&
                select_core_cpus({}, 0, 0x40) == std::vector<int>{6} &&
                select_core_cpus(hybrid, 0, 0).empty(),
            "group and topology fallback");
    for (const bool pin : {false, true}) {
        CpuSpinPool workers(4, pin);
        unsigned expected = 4;
#ifdef _WIN32
        if (pin) { expected = std::clamp(unsigned(physical_core_cpus().size()), 1U, 4U); }
#endif
        require(workers.threads() == expected && !workers.pinned(), "caller has yet to pin");
        for (int run = 0; run < 200; ++run) {
            const std::size_t count = std::size_t(1 + run * 7 % 97);
            std::vector<std::atomic<int>> hits(count);
            if (run == 50) { workers.spin(true); }
            if (run == 150) { workers.spin(false); }
            workers.run(count, [&](std::size_t i) { hits[i].fetch_add(1); });
            for (std::size_t i = 0; i < count; ++i) {
                require(hits[i].load() == 1, "every index runs once");
            }
        }
        bool thrown = false;
        try {
            workers.run(16, [](std::size_t i) {
                if (i == 5) { throw std::runtime_error("job failure"); }
            });
        } catch (const std::runtime_error&) { thrown = true; }
        require(thrown, "a job's failure reaches the caller");
        std::atomic<int> after{0};
        workers.run(8, [&](std::size_t) { after.fetch_add(1); });
        require(after.load() == 8, "the pool runs after a failure");
        // A side runs once on the calling thread beside the jobs; a failing side still waits
        // for every job before its failure reaches the caller.
        std::vector<std::atomic<int>> hits(64);
        int sides         = 0;
        const auto caller = std::this_thread::get_id();
        workers.run(
            hits.size(), [&](std::size_t i) { hits[i].fetch_add(1); },
            [&] { sides += std::this_thread::get_id() == caller ? 1 : 100; });
        require(sides == 1, "the side runs once on the caller");
        for (const auto& hit : hits) {
            require(hit.load() == 1, "every index runs once beside a side");
        }
        require(workers.finished().time_since_epoch().count() > 0, "the last job's end is stamped");
        // finished() is the end of this run's last job once run() returns, never an earlier
        // run's: the CPU-time fits of the expert split read it.
        workers.spin(true);
        for (int run = 0; run < 20000; ++run) {
            std::atomic<std::chrono::steady_clock::rep> last{0};
            workers.run(std::size_t(1 + run % 6), [&](std::size_t) {
                const auto end = std::chrono::steady_clock::now().time_since_epoch().count();
                auto seen      = last.load();
                while (seen < end && !last.compare_exchange_weak(seen, end)) {}
            });
            require(workers.finished().time_since_epoch().count() >= last.load(),
                    "finished() is this run's last job's end");
        }
        workers.spin(false);
        std::atomic<int> late{0};
        thrown = false;
        try {
            workers.run(
                32,
                [&](std::size_t) {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                    late.fetch_add(1);
                },
                [] { throw std::runtime_error("side failure"); });
        } catch (const std::runtime_error&) { thrown = true; }
        require(thrown && late.load() == 32, "a failing side waits for every job");
    }
    require(pool_cpu_count() >= 1 && pool_cpu_count() <= std::max(1U, usable_cpus() - 1),
            "the default pool leaves a CPU to the rest of the process");
    require(pool_cpu_count(16, 32, 32) == 16 && pool_cpu_count(128, 256, 61) == 30 &&
                pool_cpu_count(64, 128, 30) == 15,
            "cores with siblings get a thread each, as many as a quota's share of them");
    require(pool_cpu_count(24, 24, 23) == 20 && pool_cpu_count(8, 8, 8) == 7 &&
                pool_cpu_count(24, 32, 32) == 24,
            "cores without siblings leave one CPU in eight");
    require(pool_cpu_count(1, 1, 1) == 1 && pool_cpu_count(1, 2, 2) == 1 &&
                pool_cpu_count(2, 2, 2) == 1,
            "the smallest machines keep one thread");
    require(!physical_core_cpus().empty(), "every machine has a core");
    require(parse_cpu_list("0-3,8,10-11") == std::vector<int>{0, 1, 2, 3, 8, 10, 11} &&
                parse_cpu_list("5") == std::vector<int>{5} && parse_cpu_list("").empty(),
            "a kernel CPU list names each of its CPUs");
    // Explicit core selection stays inside the affinity mask, one CPU per physical core, and a
    // pinned pool never runs more threads than selected cores.
    const auto cores = physical_core_cpus();
    require(core_cpus_for(std::span<const int>{}).empty(), "an empty request selects no cores");
    const auto chosen = core_cpus_for(std::span<const int>(&cores.front(), 1));
    require(chosen.size() == 1, "one requested core selects one CPU");
    {
        CpuSpinPool single(8, true, std::span<const int>(&cores.front(), 1));
        require(single.threads() == 1, "a pinned pool clamps its threads to selected cores");
    }
    // Service/aux CPU layout: on the test host cpuset (physical cores 0,1,2,6-22) 17 workers take
    // 1,2,6-20, the service and handshake threads get 21 and 22, and core 0 is left spare; the
    // unpinned-service arm keeps the same worker placement; explicit pool or service lists agree.
    std::vector<int> ct = {0, 1, 2};
    for (int cpu = 6; cpu <= 22; ++cpu) { ct.push_back(cpu); }
    std::vector<int> expected_17 = {1, 2};
    for (int cpu = 6; cpu <= 20; ++cpu) { expected_17.push_back(cpu); }
    const auto layout17 = plan_cpu_layout(ct, {}, {}, 17, true);
    require(layout17.worker_threads == 17 && layout17.worker_cores == expected_17 &&
                layout17.aux_cpus == std::vector<int>{21, 22} && layout17.pin_aux &&
                layout17.pin_workers,
            "17 workers take 1,2,6-20 and aux takes 21,22");
    const auto layout_auto = plan_cpu_layout(ct, {}, {}, 0, true);
    require(layout_auto.worker_threads == 18 &&
                layout_auto.worker_cores == std::vector<int>(ct.begin(), ct.end() - 2) &&
                layout_auto.aux_cpus == std::vector<int>{21, 22},
            "automatic workers take every core but the two aux cores");
    const auto layout_off = plan_cpu_layout(ct, {}, {}, 17, false);
    require(layout_off.worker_cores == expected_17 && layout_off.aux_cpus == std::vector<int>{21, 22} &&
                !layout_off.pin_aux,
            "service pinning off keeps the worker layout and leaves aux unpinned");
    const auto layout_pool = plan_cpu_layout(ct, expected_17, {}, 0, true);
    require(layout_pool.worker_threads == 17 && layout_pool.worker_cores == expected_17 &&
                layout_pool.aux_cpus == std::vector<int>{21, 22},
            "explicit pool cores leave 21,22 for automatic aux");
    const std::vector<int> aux_21_22 = {21, 22};
    const auto layout_aux = plan_cpu_layout(ct, {}, aux_21_22, 17, true);
    require(layout_aux.worker_cores == expected_17 && layout_aux.aux_cpus == std::vector<int>{21, 22},
            "explicit aux cores keep workers off their cores");
    // Automatic workers with one aux core: the other 19 cores go to the pool (the shared-core
    // aux layout used when one core has both allowed logical CPUs for service and handshake).
    const std::vector<int> aux_22 = {22};
    const auto layout_shared = plan_cpu_layout(ct, {}, aux_22, 0, true);
    require(layout_shared.worker_threads == 19 &&
                layout_shared.worker_cores ==
                    std::vector<int>(ct.begin(), ct.end() - 1) &&
                layout_shared.aux_cpus == std::vector<int>{22},
            "one aux core leaves the other 19 cores to automatic workers");
    require(parse_service_cpus("").automatic && parse_service_cpus("").pin &&
                parse_service_cpus("auto").automatic && !parse_service_cpus("off").pin &&
                !parse_service_cpus("none").pin,
            "service CPU keyword parsing");
    require(parse_service_cpus("21,22").cpus == std::vector<int>{21, 22} &&
                !parse_service_cpus("21,22").automatic,
            "explicit service CPU list parsing");
    // The service-aware pool constructor takes worker count separately from the calling thread.
    const std::vector<int> one_core(cores.end() - 1, cores.end());
    {
        CpuSpinPool shaped(1, true, one_core, -1);
        require(shaped.worker_threads() == 1 && shaped.threads() == 2 && !shaped.pinned(),
                "a service-unpinned shaped pool has one worker and an unpinned caller");
        std::atomic<int> ran{0};
        shaped.run(3, [&](std::size_t) { ran.fetch_add(1); });
        require(ran.load() == 3, "a shaped pool runs every job");
    }
#if defined(__linux__)
    {
        std::atomic<int> pinned{-1};
        const int target = cores.front();
        std::thread probe([&] {
#ifdef __linux__
            cpu_set_t set;
            CPU_ZERO(&set);
            const bool ok = pin_thread_to_cpu(target) &&
                            sched_getaffinity(0, sizeof(set), &set) == 0;
            int found = -1;
            if (ok) {
                for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
                    if (CPU_ISSET(cpu, &set)) {
                        found = found < 0 ? cpu : -2;
                    }
                }
            }
            pinned.store(found);
#endif
        });
        probe.join();
        require(pinned.load() == target, "pin_thread_to_cpu pins the thread to one CPU");
    }
#endif
}

// Row tasks cover every row of every part once, stay in their part, start at a multiple of the
// quantum and give a phase of one or two experts about three tasks per thread.
void rows() {
    for (const std::uint32_t threads : {1U, 4U, 15U, 29U}) {
        for (const int experts : {1, 2, 5, 12}) {
            std::vector<RowPart> parts;
            for (int e = 0; e < experts; ++e) {
                parts.push_back({640, 1.0 + 0.25 * double(e % 3)});
                parts.push_back({640, 1.0 + 0.25 * double(e % 3)});
            }
            parts.push_back({0, 1.0});
            parts.push_back({40, 1.0});
            const auto tasks = row_tasks(parts, threads, 16);
            std::vector<std::vector<int>> covered(parts.size());
            for (std::size_t p = 0; p < parts.size(); ++p) {
                covered[p].assign(std::size_t(parts[p].rows), 0);
            }
            for (const auto& task : tasks) {
                require(task.part < parts.size() && task.begin < task.end &&
                            task.end <= parts[task.part].rows && task.begin % 16 == 0,
                        "a task stays in its part on a quantum boundary");
                for (int r = task.begin; r < task.end; ++r) {
                    ++covered[task.part][std::size_t(r)];
                }
            }
            for (const auto& part : covered) {
                for (const int count : part) { require(count == 1, "every row once"); }
            }
            const double per_thread = double(tasks.size()) / double(threads);
            require(experts > 2 || threads == 1 || (per_thread >= 2.0 && per_thread <= 4.5),
                    "about three tasks per thread: " + std::to_string(tasks.size()) + " for " +
                        std::to_string(threads));
        }
    }
    require(row_tasks({}, 8, 16).empty(), "no rows, no tasks");
    // A larger tasks-per-thread target (Mistral 5 passes 16) still covers each row once and lands
    // near its target; a non-positive or NaN target falls back to the default of three.
    for (const std::uint32_t threads : {1U, 4U, 15U}) {
        std::vector<RowPart> parts(10, {768, 1.0});
        for (const double target : {16.0, 3.0, 0.0}) {
            const auto tasks = row_tasks(parts, threads, 16, target);
            std::vector<std::vector<int>> covered(parts.size());
            for (std::size_t p = 0; p < parts.size(); ++p) {
                covered[p].assign(std::size_t(parts[p].rows), 0);
            }
            for (const auto& task : tasks) {
                require(task.part < parts.size() && task.begin % 16 == 0 &&
                            task.begin < task.end && task.end <= parts[task.part].rows,
                        "custom target task bounds");
                for (int r = task.begin; r < task.end; ++r) {
                    ++covered[task.part][std::size_t(r)];
                }
            }
            for (const auto& part : covered) {
                for (const int count : part) {
                    require(count == 1, "custom target every row once");
                }
            }
            if (threads >= 4) {
                const double per_thread = double(tasks.size()) / double(threads);
                const double want       = target > 0.0 ? target : 3.0;
                require(per_thread >= want * 0.5 && per_thread <= want * 1.5 + 2.0,
                        "custom target task count near its target: " + std::to_string(tasks.size()));
            }
        }
    }
}

void lookahead_history() {
    ExpertLookaheadHistory h;
    require(h.next(4) == -1, "empty history predicts nothing");
    for (int l = 0; l < 4; ++l) { h.push(l); }
    require(h.next(4) == -1, "first pass has no follower for its last layer");
    h.push(0);
    require(h.next(4) == 1, "the layer that followed 0 last time is predicted");
    h.push(1);
    require(h.next(4) == 2, "the layer that followed 1 last time is predicted");
    h.push(2);
    require(h.next(4) == 3, "the layer that followed 2 last time is predicted");
    h.push(3);
    require(h.next(4) == 0, "the pair (2, 3) predicts the next pass's first layer");

    ExpertLookaheadHistory mtp;
    for (int round = 0; round < 2; ++round) {
        for (int l = 0; l < 28; ++l) { mtp.push(l); }
        mtp.push(28);
        if (round == 1) { require(mtp.next(29) == 28, "first draft step predicts the second"); }
        mtp.push(28);
        if (round == 1) {
            require(mtp.next(29) == 0, "second draft step predicts the next pass's first layer");
        }
    }

    ExpertLookaheadHistory out;
    out.push(0);
    out.push(1);
    out.push(0);
    require(out.next(1) == -1, "a predicted layer outside the layer count is ignored");
    require(out.next(2) == 1, "the same history predicts a layer that exists");

    ExpertLookaheadHistory cap;
    for (std::size_t i = 0; i < ExpertLookaheadHistory::kMost + 50; ++i) {
        cap.push(std::int32_t(i % 3));
    }
    require(cap.entries().size() == ExpertLookaheadHistory::kMost, "history keeps its bound");
}

void lookahead_budget() {
    ExpertLookaheadBudget b;
    b.configure(16, true);
    require(b.limit() == 4, "a new adaptive budget starts at min(slots, 4)");
    b.observe(4, 4);
    require(b.limit() == 6, "all used on a full cap grows by half");
    b.observe(6, 6);
    require(b.limit() == 9, "growth rounds up by half the cap");
    b.observe(9, 9);
    require(b.limit() == 13, "growth continues toward slots");
    b.observe(13, 13);
    require(b.limit() == 16, "growth stops at the ring's slots");
    b.observe(16, 8);
    require(b.limit() == 8, "half used holds at copied/2");
    b.observe(8, 4);
    require(b.limit() == 4, "half used halves again");
    b.observe(4, 2);
    require(b.limit() == 2, "half used on four copies holds two");
    b.observe(2, 1);
    require(b.limit() == 1, "half used on two copies holds one");
    b.observe(1, 1);
    require(b.limit() == 2, "a used copy grows again");

    ExpertLookaheadBudget low;
    low.configure(16, true);
    require(low.limit() == 4, "low starts at four");
    low.observe(4, 0);
    require(low.limit() == 1, "four copied, none used shrinks to one, never closes");
    low.observe(1, 0);
    require(low.limit() == 1, "the cap stays at one while predictions miss");
    low.observe(1, 1);
    require(low.limit() == 2, "a used single-expert batch grows again");

    ExpertLookaheadBudget shrink;
    shrink.configure(16, true);
    shrink.observe(4, 4);
    shrink.observe(6, 6);
    require(shrink.limit() == 9, "shrink grows to nine");
    shrink.observe(9, 3);
    require(shrink.limit() == 2, "under half used on nine copies shrinks to a quarter");
    shrink.observe(2, 0);
    require(shrink.limit() == 1, "two copied, none used stays at one");

    ExpertLookaheadBudget fixed;
    fixed.configure(16, false);
    require(fixed.limit() == 16, "adaptation off keeps the fixed cap");
    for (int i = 0; i < 5; ++i) { fixed.observe(8, 0); }
    require(fixed.limit() == 16, "adaptation off ignores poor batches");
    fixed.configure(4, false);
    require(fixed.limit() == 4, "adaptation off follows the configured slots");
}

void smt_layout() {
#ifdef __linux__
    const char* const old = std::getenv("NINFER_EXPERT_CPU_SMT");
    const bool had        = old != nullptr;
    const std::string saved = had ? old : "";
    const auto restore = [&] {
        if (had) { setenv("NINFER_EXPERT_CPU_SMT", saved.c_str(), 1); }
        else { unsetenv("NINFER_EXPERT_CPU_SMT"); }
    };
    setenv("NINFER_EXPERT_CPU_SMT", "1", 1);
    try {
        const auto cpus = configured_worker_cpus();
        require(!cpus.empty(), "SMT worker CPUs are listed");
        for (std::size_t i = 1; i < cpus.size(); ++i) {
            require(cpus[i - 1] < cpus[i], "SMT worker CPUs are sorted and unique");
        }
        const auto layout = configured_cpu_layout({});
        require(layout.worker_threads > 0 &&
                    layout.worker_threads == layout.worker_cores.size(),
                "SMT layout worker count matches its cores");
        for (std::size_t i = 0; i < layout.worker_cores.size(); ++i) {
            require(std::find(layout.worker_cores.begin(), layout.worker_cores.end(),
                              layout.worker_cores[i]) ==
                        layout.worker_cores.begin() + std::ptrdiff_t(i),
                    "SMT layout worker CPUs are unique");
        }
        const auto one = configured_cpu_layout({std::to_string(cpus.front()), 0, ""});
        require(!one.worker_cores.empty() && one.worker_threads == one.worker_cores.size(),
                "SMT explicit pool core expands to its allowed logical CPUs");
        const auto off = configured_cpu_layout({"", 0, "off"});
        require(off.pin_aux == false && !off.worker_cores.empty(),
                "SMT layout keeps aux pinning off when asked");
    } catch (...) {
        restore();
        throw;
    }
    restore();
    setenv("NINFER_EXPERT_CPU_SMT", "0", 1);
    const auto cpus_off = configured_worker_cpus();
    require(cpus_off == configured_core_cpus(), "SMT off returns the one-per-core CPUs");
    restore();
#endif
}

} // namespace

int main() {
    try {
        tier_rounds();
        tier_admission();
        tier_matches_whole_sort(1.0F);
        tier_matches_whole_sort(1.5F);
        tier_settle();
        tier_prompt_accumulates();
        tier_mistral5_long_prompt();
        tier_prompt_blend();
        split();
        pool();
        lookahead_history();
        lookahead_budget();
        rows();
        smt_layout();
        std::cout << "PASS expert tier, split and pool\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
