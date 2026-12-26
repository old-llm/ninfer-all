# Run Nano 95B with Ninfer-Roid

The example assumes a Linux machine with an RTX 4090 and a Quadro RTX 6000, both available to this process. Nano uses `--tensor-parallel` to divide the routed experts across the devices. The first device in the list is the primary.

## Inspect the host

```bash
nvidia-smi --query-gpu=index,name,pci.bus_id,memory.free --format=csv
nvcc --version
cmake --version
ninja --version
free -h
ulimit -l
```

Check the GPU order in the same environment that starts the service. `CUDA_VISIBLE_DEVICES` can change the visible indices. Stop here if another service owns either GPU. The host placement for the preview artifact can pin about 44.6 GiB of text experts. Leave space for the rest of the model, caches, transfer buffers and the OS. Review [expert placement](mistral5.md#expert-parallelism) if memory is tight.

## Build both CUDA targets

From the repository root, use a toolkit that supports **both** SM75 and SM89. The [Linux build guide](build-linux.md) covers compiler and toolkit compatibility.

```bash
cmake -S . -B build-roid -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DNINFER_BUILD_APPS=ON '-DCMAKE_CUDA_ARCHITECTURES=75;89'
cmake --build build-roid --target ninfer-serve --parallel 2
sha256sum build-roid/apps/ninfer-serve
```

Keep the quotes around the architecture list. Use a separate build directory if you change the toolkit or target list. Record the source commit with `git rev-parse HEAD`.

## Select the model

Use a compatible [NemoChonk Nano 95B-A7B Preview MXFP4 v4 artifact](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all). Check the model card and its terms before downloading. If the file is already present, skip the download.

```bash
hf download WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all \
  NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer --local-dir models
```

## Start a single stream

The example places the RTX 4090 at device 1 and the Quadro at device 0. Change `--devices` to match your machine. This starting configuration uses a 32,768-token context. It leaves out machine-specific expert profiles and additional host cache reservations.

```bash
model=models/NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer
test -r "$model" && ./build-roid/apps/ninfer-serve "$model" \
  --host 127.0.0.1 --port 8080 --model-id nano95b \
  --devices 1,0 --tensor-parallel --tensor-split 0.5,0.5 \
  --expert-residency host --max-context 32768 --max-concurrency 1 \
  --spec mtp --draft-tokens 2
```

This local example listens on loopback without an API key. Configure [authentication](serving.md#authentication-and-cors) before sharing the service. A 503 response during warmup means the model is still loading. Wait for `/health` to return 200.

## Check the client path

From another terminal, confirm that the model ID is `nano95b` and `total_slots` is 1.

```bash
base=http://127.0.0.1:8080
curl -fsS "$base/health"
curl -fsS "$base/v1/models"
curl -fsS "$base/props"
```

Send a real question with the OpenAI Python client (install the `openai` package in your Python environment). Use the server's actual API key for an authenticated deployment. The local example uses a placeholder required by the client library.

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key=os.environ.get("NINFER_CLIENT_KEY", "local-only"),
)
question = input("Ask Nano about your work > ").strip()
if not question:
    raise SystemExit("Enter a question to send.")
stream = client.chat.completions.create(
    model="nano95b",
    messages=[{"role": "user", "content": question}],
    stream=True,
)
for event in stream:
    for choice in event.choices:
        if choice.delta.content:
            print(choice.delta.content, end="", flush=True)
print()
```

The example prints answer text only. Reasoning can arrive first. For tool use, keep your normal client, tools and conversation history. See [Chat Completions](chat-completions.md) for streaming fields.

## Move to longer conversations

The [observed V3 configuration](live-performance.md) allowed a much longer context, a host cache and a profiled expert placement. Increase the context only after checking memory under real load. A cache profile depends on the model and workload. Reusing a profile from a different artifact can change placement.

For concurrent work, set `--max-concurrency 2` and inspect the [server options](server-options.md) for `--mtp-wide-pairs` and `--two-slot-prefill-fairness`. Measure latency per user as well as total throughput. Stop accepting new work and drain active requests before switching profiles or replacing a binary.
