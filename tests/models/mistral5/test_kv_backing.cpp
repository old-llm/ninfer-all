// Host-only: growable streamed KV backing target positions (kv_backing.h).
#include "models/mistral5/kv_backing.h"

#include <cassert>
#include <cstdio>

using ninfer::models::mistral5::kKvBackingQuantum;
using ninfer::models::mistral5::kv_backing_target;

int main() {
    assert(kv_backing_target(0, 1048576) == 0);
    assert(kv_backing_target(1, 1048576) == kKvBackingQuantum);
    assert(kv_backing_target(4096, 1048576) == kKvBackingQuantum);
    assert(kv_backing_target(8192, 1048576) == 8192);
    assert(kv_backing_target(64000, 1048576) == 65536);
    assert(kv_backing_target(785000, 1048576) == 786432);
    assert(kv_backing_target(1048576, 1048576) == 1048576);
    assert(kv_backing_target(2000000, 1048576) == 1048576);

    // Capped by a context that is not a quantum multiple.
    assert(kv_backing_target(9000, 10000) == 10000);
    assert(kv_backing_target(1, 8192) == 8192);
    assert(kv_backing_target(8193, 16384) == 16384);
    assert(kv_backing_target(65536, 65536) == 65536);

    // Monotonic across a full context, never past it, and equal to reach once whole.
    std::uint32_t previous = 0;
    for (std::uint32_t reach = 0; reach <= 1048576; reach += 127) {
        const std::uint32_t target = kv_backing_target(reach, 1048576);
        assert(target >= previous);
        assert(target <= 1048576);
        assert(target >= reach);
        assert(target % kKvBackingQuantum == 0 || target == 1048576);
        previous = target;
    }
    std::printf("Mistral 5 growable KV backing target test passed: quantum %u, 785K->%u\n",
                kKvBackingQuantum, kv_backing_target(785000, 1048576));
    return 0;
}
