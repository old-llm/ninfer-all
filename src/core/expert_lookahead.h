#pragma once

// Router lookahead for narrow (decode, verification, draft) expert calls: predicts the layer the
// call sequence visits next from the transitions it has already shown, and bounds how many experts
// one prefetch batch copies. Pure host state, independent of any device.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer {

// The sequence of call tags is kept oldest first; the last is the call just served. An earlier
// occurrence of the last two calls (previous, current) names what followed it; failing that, an
// earlier occurrence of the current call alone does. A repeated sequence (a decode round,
// verification pass and draft steps) is thus predicted exactly from its first repetition, with no
// model-specific layer order.
class ExpertLookaheadHistory {
public:
    static constexpr std::size_t kMost = 512;

    void push(std::int32_t layer) {
        calls_.push_back(layer);
        if (calls_.size() > kMost) {
            calls_.erase(calls_.begin(), calls_.begin() + std::ptrdiff_t(calls_.size() - kMost));
        }
    }
    void clear() noexcept { calls_.clear(); }

    [[nodiscard]] const std::vector<std::int32_t>& entries() const noexcept { return calls_; }

    // The layer predicted after the last call pushed, or -1 when the sequence has not shown it yet
    // or the predicted tag is not a layer of `layers`.
    [[nodiscard]] std::int32_t next(std::size_t layers) const noexcept {
        if (calls_.empty()) { return -1; }
        const auto last = calls_.size() - 1;
        const auto current = calls_[last];
        const auto previous = last >= 1 ? calls_[last - 1] : std::int32_t(-1);
        // An earlier (previous, current) pair with a known follower, most recent first: its
        // indices are k - 1 and k, and its follower calls_[k + 1] is strictly before the current
        // call, so k + 1 <= last - 1.
        if (calls_.size() >= 3) {
            for (std::size_t k = calls_.size() - 2; k-- > 1;) {
                if (calls_[k] == current && calls_[k - 1] == previous) {
                    const auto answer = valid(calls_[k + 1], layers);
                    if (answer >= 0) { return answer; }
                }
            }
            for (std::size_t k = calls_.size() - 2; k-- > 0;) {
                if (calls_[k] == current) {
                    const auto answer = valid(calls_[k + 1], layers);
                    if (answer >= 0) { return answer; }
                }
            }
        }
        return -1;
    }

private:
    [[nodiscard]] static std::int32_t valid(std::int32_t layer, std::size_t layers) noexcept {
        return layer >= 0 && std::size_t(layer) < layers ? layer : -1;
    }

    std::vector<std::int32_t> calls_;
};

// Adaptive batch size for the lookahead prefetch: how many experts one prefetch batch may copy.
// Wasted prefetch copies compete with the call's own copies on the bus, so the cap stays small
// unless the prediction earns it. Adaptation is deterministic in the routing sequence and never
// closes prefetching: the old close-at-zero/probe state could be reopened or missed depending on
// whether the previous batch had landed, making a 4K reply alternate between fast (lookahead on)
// and slow (almost off) with the same routes and hits. With adaptation on it starts at
// min(slots, 4):
//   used < 1/2 of copied   -> shrink to max(1, copied/4), never below one expert per batch;
//   1/2 <= used < 3/4      -> hold at most copied/2 (bounded waste);
//   used >= 3/4 and full   -> grow by half the cap, up to slots.
// With adaptation off the cap stays `slots`.
class ExpertLookaheadBudget {
public:
    static constexpr std::uint32_t kInitial = 4;

    void configure(std::uint32_t slots, bool adaptive) noexcept {
        slots_    = slots;
        adaptive_ = adaptive;
        cap_      = adaptive ? std::min(slots, kInitial) : slots;
    }
    [[nodiscard]] std::uint32_t slots() const noexcept { return slots_; }
    [[nodiscard]] std::uint32_t cap() const noexcept { return cap_; }
    // The count this batch may copy: the adaptive cap (at least one while slots > 0), or the
    // configured fixed cap when adaptation is off.
    [[nodiscard]] std::uint32_t limit() const noexcept { return std::min(cap_, slots_); }
    // A completed batch: `copied` experts went into staging, `used` were served from it.
    void observe(std::uint32_t copied, std::uint32_t used) noexcept {
        if (!adaptive_) { return; }
        if (slots_ == 0 || copied == 0) { return; }
        if (cap_ == 0) { cap_ = std::min(slots_, kInitial); }
        if (used * 2 < copied) {
            cap_ = std::min(slots_, std::max<std::uint32_t>(1, copied / 4));
        } else if (used * 4 >= copied * 3) {
            if (copied >= cap_) {
                cap_ = std::min(slots_, cap_ + std::max<std::uint32_t>(1, cap_ / 2));
            }
        } else {
            cap_ = std::min(cap_, std::min(slots_, std::max<std::uint32_t>(1, copied / 2)));
        }
    }

private:
    std::uint32_t slots_ = 0, cap_ = 0;
    bool adaptive_ = true;
};

} // namespace ninfer
