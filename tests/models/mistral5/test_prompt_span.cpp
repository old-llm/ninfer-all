// Host-only test for PromptSpan (prompt_span.h) with a prompt longer than one extended span:
// token-buffer capacity covers every advertised span, residual rows split at the chunk-aligned
// base boundary into the startup and lazy buffers without overlap or loss, and a prompt longer
// than a span is consumed in multiple steps that all fit the capacity.
#include "models/mistral5/prompt_span.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using ninfer::models::mistral5::PromptSpan;

void check(bool ok, const std::string& message) {
    if (!ok) { throw std::runtime_error(message); }
}

} // namespace

int main() {
    try {
        constexpr std::uint64_t kMaxContext = 1048576;
        constexpr std::uint32_t kChunk      = 2048;
        constexpr std::uint32_t kMaxChunks  = 16;
        constexpr std::uint32_t kBaseTokens = 8 * kChunk;  // 16,384 (production span)
        constexpr std::uint32_t kExtraChunks = 4;
        constexpr std::uint32_t kSpan =
            kBaseTokens + kExtraChunks * kChunk;            // 24,576 (advertised extended span)

        const auto capacity =
            PromptSpan::max_token_capacity(kMaxContext, kChunk, kMaxChunks);
        check(capacity == 16ULL * kChunk, "max token capacity should be 16 chunks");
        check(capacity >= kSpan, "token buffer capacity must cover the extended span");
        // The old fixed-to-base token buffer (16,384) was too small for the extended span; this
        // assertion guards the crash the GPU run saw when copying a span-sized token step.
        check(kBaseTokens < kSpan, "test span must exceed the base span length");

        const PromptSpan span{kBaseTokens};
        check(!span.split(kBaseTokens), "base-sized call is not split");
        check(span.split(kSpan), "extended span is split");
        check(span.extra_tokens(kSpan) == kExtraChunks * kChunk, "extra row count");
        check((kBaseTokens % kChunk) == 0, "split boundary must be chunk aligned");

        // A prompt longer than one span: step through it at the extended span size, carrying the
        // vector of token ids that the device `tokens` buffer would hold (capacity tokens).
        constexpr std::uint32_t kPrompt = 64000;
        std::vector<std::uint32_t> base_rows(kBaseTokens, ~0u),
            extra_rows(capacity - kBaseTokens, ~0u);
        std::uint32_t step_start = 0;
        std::uint32_t steps = 0;
        while (step_start < kPrompt) {
            const std::uint32_t n = std::min<std::uint32_t>(kSpan, kPrompt - step_start);
            check(n <= capacity, "prompt step exceeds the token-buffer capacity");
            check(span.split(n) == (n > kBaseTokens), "split decision");
            const PromptSpan::Slot last = span.locate(n - 1);
            check(!last.extra || last.row < capacity - kBaseTokens,
                  "last residual row exceeds the extra buffer");
            for (std::uint32_t row = 0; row < n; ++row) {
                const auto slot = span.locate(row);
                check(slot.row < (slot.extra ? capacity - kBaseTokens : kBaseTokens),
                      "residual row out of buffer bounds");
                const std::uint32_t value = step_start + row;
                if (slot.extra) {
                    extra_rows[slot.row] = value;
                } else {
                    base_rows[slot.row] = value;
                }
            }
            // Every row of this step reads back from its own buffer slot before the next step
            // reuses the base buffer.
            for (std::uint32_t row = 0; row < n; ++row) {
                const auto slot = span.locate(row);
                const auto got = slot.extra ? extra_rows[slot.row] : base_rows[slot.row];
                check(got == step_start + row, "residual row read back mismatch");
            }
            ++steps;
            step_start += n;
        }
        check(steps == 3, "64,000 tokens at 24,576 a span should take three steps");
        check(span.locate(kSpan - 1).extra &&
                  span.locate(kSpan - 1).row == kExtraChunks * kChunk - 1,
              "last row of a full extended span should be the last extra row");

        // A single call smaller than base must never touch the extra buffer.
        base_rows.assign(kBaseTokens, ~0u);
        for (std::uint32_t row = 0; row < kBaseTokens / 2; ++row) {
            const auto slot = span.locate(row);
            check(!slot.extra && slot.row == row, "base-only call mapped to extra buffer");
            base_rows[slot.row] = row;
        }
        std::cout << "Mistral 5 prompt span layout passed: capacity " << capacity
                  << " tokens, span " << kSpan << ", prompt " << kPrompt << " in " << steps
                  << " steps\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
