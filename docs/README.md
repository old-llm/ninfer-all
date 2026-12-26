# Ninfer-Roid operator guide

Choose the task you need to complete. The commands here use the `ninfer-serve` executable built from this checkout.

| Task | Start here |
|---|---|
| Build, select the GPUs and start a local stream | [Run Nano 95B](run-nano.md) |
| Compare fresh prompts with warm conversations | [Read the performance data](live-performance.md) |
| Understand the CUDA correction and qualify a build | [Check peer workspace sizing](peer-workspace.md) |
| Return to the project overview | [Ninfer-Roid](../README.md) |

## Before taking traffic

1. Check the GPU identities, compiled architectures, available host memory and model file.
2. Confirm the server reports ready and `/v1/models` lists the configured model.
3. Send real work through the same streaming path your client uses. Confirm the answer or requested tool call is correct.
4. Check `/props` for the slot count. Record the executable hash, model revision, device order, cache settings and restart count before measuring throughput.

## If a request behaves unexpectedly

| Symptom | What to inspect |
|---|---|
| Port opens but requests fail | Wait for [startup readiness](server-endpoints.md#startup-readiness) and check the loading log. |
| Long delay before the first token | Separate queue time from reading new input. Check the cache count and whether earlier messages or tools changed. |
| First token arrives quickly but the answer takes minutes | Measure first reasoning, first visible answer and completion separately. Inspect tool calls and output length. |
| Illegal CUDA address or a process restart | Save the first error and the preceding request counters. Follow the [incident procedure](peer-workspace.md#incident-response). |
| Two users take turns on the server | Check `--max-concurrency`. One active sequence intentionally queues later requests. |

## Model artifacts

Use [Nano MXFP4 v4](run-nano.md#select-the-model) for this setup. Match the tokenizer and chat template to the model. Check the [artifact catalog](models.md) before switching families or quantization.

## Technical reference

[Linux toolchain](build-linux.md) · [Server options](server-options.md) · [Endpoints](server-endpoints.md) · [Chat Completions](chat-completions.md) · [Context reuse](context-cache.md) · [Model format and placement](mistral5.md) · [Contributors](../CONTRIBUTORS.md) · [Apache 2.0](../LICENSE)
