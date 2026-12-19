#pragma once

// Growable streamed KV backing: the compact index arrays and the wide-call staging copy reserve
// their whole max-context address range at startup (captured CUDA Graphs keep their pointers), but
// back only the positions the context has actually reached. The memory they do not back stays in
// the expert cache until a request reaches it, and is given back only as the reach grows.
// Split out so a host test can check the target positions without CUDA or VMM.

#include <algorithm>
#include <cstdint>

namespace ninfer::models::mistral5 {

// Positions a backing target rounds up to (a whole number of chunks at the production 2048 chunk,
// and small enough that a short prompt maps only a few granules).
inline constexpr std::uint32_t kKvBackingQuantum = 8192;

// The positions of streamed index/staging memory to back for a call whose context reaches `reach`
// (bounded by `max_context`): zero for an empty reach, reach itself once the whole context is
// reached, otherwise reach rounded up to kKvBackingQuantum and capped at max_context.
[[nodiscard]] inline std::uint32_t kv_backing_target(std::uint32_t reach,
                                                     std::uint32_t max_context) noexcept {
    if (reach == 0 || max_context == 0) { return 0; }
    if (reach >= max_context) { return max_context; }
    const std::uint64_t quantum = kKvBackingQuantum;
    const std::uint64_t rounded =
        (static_cast<std::uint64_t>(reach) + quantum - 1) / quantum * quantum;
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(rounded, max_context));
}

} // namespace ninfer::models::mistral5
