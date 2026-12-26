# Mixed GPU prefill workspace

Ninfer-Roid changes two allocation decisions in [the Mistral 5 executor](../src/models/mistral5/executor.cpp). A workspace that fits the primary GPU can be too small for another GPU executing a different kernel.

## What failed

Two V3 requests ended in `cudaErrorIllegalAddress`. The wait in `cuda_host_handshake.cu` reported the error after CUDA work had been submitted asynchronously. The reporting location alone cannot identify the failing kernel.

Source review found a concrete sizing mismatch. The service used an Ada primary and a Turing peer. The Turing grouped-expert path requires an extra four-byte factor for each input row and each routed pair. With 8,192 rows and ten routes per row, the extra storage is **360,448 bytes (352 KiB)**. A separate free-memory reserve does not increase the size of an individual allocation.

## What changed

| Path | How the candidate calculates memory |
|---|---|
| `plan_ranges` | Binds the rank before estimating its workspace for automatic placement. Explicit split fractions bypass this estimate. |
| `lend_peers` | Binds the elastic peer before computing `peer_bytes(chunk)`, the reserve check and the loan. Larger chunks use this path above the retained 2,048 rows. |

The change leaves model weights, sampling, cache policy and the draft count untouched. Review the grouped expert implementation in [experts.cu](../src/models/mistral5/experts.cu) together with the executor.

## Evidence and limits

A control rebuild reproduced the prior server executable byte for byte. The candidate changes one C++ translation unit. Its compiled device code and linked dependencies match the control. The corrected sizing is established by source review. Its role in the two crashes remains unconfirmed. No faulting allocation trace was available.

## Qualify the candidate

1. Keep a known working binary and launch configuration available for rollback. Record the original restart count and GPU error counters.
2. Use the normal client with actual long, multi-turn tool work. Check both a fresh conversation and a warm session growing through roughly 138K and 203K input tokens. These are nearby observations. The actual failure lengths remain unknown.
3. Confirm that the primary and peer are the intended cards. Record the chunks the engine actually processes and whether the elastic peer path runs. A short successful reply cannot establish coverage of that path.
4. Check answer quality, tool arguments, time to first visible answer, prefill and decode rates. Retain failed and truncated turns. Track service exits and CUDA or PCIe errors alongside successful responses.
5. Verify automatic placement separately on a workload that normally uses it. A 50/50 explicit split exercises only the runtime part of this correction.

## Incident response

Drain new work, save the first error and recent request counters, then identify the executable, model and device order. Keep prompt text, credentials and tool output out of shared logs. If the failure repeats, stop the candidate and check GPU health before returning to the prior configuration. Record the failure even when automatic recovery restores service.

[Performance data](live-performance.md) · [Operator guide](README.md) · [Apache 2.0](../LICENSE)
