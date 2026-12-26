# Ninfer-Roid

Run **NemoChonk Nano 95B-A7B** on two NVIDIA cards with different CUDA architectures. Ninfer-Roid is a C++/CUDA inference engine that can keep routed experts in host memory and stream responses through an OpenAI-compatible API.

[Build and serve](docs/run-nano.md) · [Measured performance](docs/live-performance.md) · [Peer memory fix](docs/peer-workspace.md) · [Operator guide](docs/README.md)

## What's new

- **One active stream** gives a single conversation the full decode slot. Multi-token prediction (MTP) proposes two tokens per step for the verifier.
- **Two active streams** can use the V3 paired verification and prefill scheduling options. These options do no work in the single-stream configuration.
- **Mixed GPU memory sizing** now uses each peer's CUDA device when calculating temporary expert buffers. The correction builds successfully. Live validation on the mixed GPU pair is pending.

## Quick start

Use a Linux host with the CUDA toolkit, CMake 3.28 or later, Ninja and a compatible C++ compiler. This example builds for a Turing card and an Ada card. The [setup guide](docs/run-nano.md) covers the model file, memory requirements and a two-card launch.

### Building

```bash
cmake -S . -B build-roid -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DNINFER_BUILD_APPS=ON '-DCMAKE_CUDA_ARCHITECTURES=75;89'
cmake --build build-roid --target ninfer-serve --parallel 2
```

The executable is `build-roid/apps/ninfer-serve`. Existing launch scripts and `.ninfer` model artifacts keep their original names.

## Supported models

This guide covers the NemoChonk Nano 95B-A7B Preview MXFP4 v4 model. See the [model catalog](docs/models.md) for other loaders and formats. The measurements below apply to Nano only.

## Observed single-stream speed

**171 tok/s median decode** across 118 completed High-thinking streams on an RTX 4090 and a Quadro RTX 6000. The median time to the first token was 3.0 seconds. Most requests reused context and returned tool calls. Two additional requests ended in CUDA failures.

These observations come from **V3 before the workspace correction**. The [measurement notes](docs/live-performance.md) separate fresh input, reused context, output length and time to first token. A tool call can finish a stream while the user's task continues.

## License and credits

Ninfer-Roid retains the original [Apache License 2.0](LICENSE). It builds on [NInfer](https://github.com/Neroued/ninfer), the NInfer-3090 line and [NInfer-all](https://github.com/iamwavecut/ninfer-all). See the [contributors](CONTRIBUTORS.md) and the license and notice files shipped with third-party components. Model weights and tokenizer artifacts carry their own terms.
