# Ninfer-Roid performance in live use

These measurements describe the **V3 baseline before the peer workspace fix**. They cover one service window on 26 December 2026. The new build still needs live validation.

## Workload and hardware

NemoChonk Nano 95B-A7B Preview MXFP4 v4 ran with a primary RTX 4090 and a Quadro RTX 6000 peer. The service split experts 50/50, used profiled host experts, allowed one active sequence, proposed two MTP drafts, reserved a 24 GiB host cache and allowed up to 1,048,576 context tokens. The configured limit exceeds the lengths observed here.

The server logged 120 High-thinking streaming requests with 18 tools available. **118 completed** and two were interrupted by CUDA illegal-address errors. Of the completions, 113 reported tool calls. A separate non-streaming startup check and a cancellation during shutdown preparation fall outside this sample.

## What users received

Each value is the median of its column. The rows overlap. Rates are tokens per second, and times are seconds measured by the server. New input excludes reused context.

| Completed streams | Count | New input | Output | First token | Total | Prefill | Decode |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 118 | 18,510.5 | 476.5 | 3.0 | 6.9 | 6,385 | 171.05 |
| At least 512 output tokens | 54 | 20,420 | 1,010.5 | 3.3 | 9.9 | 6,430 | 166.95 |
| Uncached input | 9 | 139,342 | 269 | 20.8 | 21.0 | 6,740 | 187.1 |
| Reused input | 109 | 18,225 | 503 | 3.0 | 6.5 | 6,360 | 170.6 |
| 70K to under 110K context | 6 | 13,190.5 | 529.5 | 2.1 | 6.5 | 6,285 | 177.2 |

Across completed streams the median total input was 190,442.5 tokens. The middle 80% of decode rates spanned 160.0–207.8 tok/s. For the 54 longer responses the interval was 160.1–182.2 tok/s. Short outputs, different tasks and different context sizes all affect these figures.

## One 81K conversation

The closest request to 80K carried 80,996 tokens. It reused 65,536 and read 15,460 at 6,540 tok/s. The first token arrived after 2.4 seconds. Generating 503 tokens took the request to 5.3 seconds overall, at 172.6 tok/s decode. All six nearby requests reused context. They provide no cold 80K measurement.

## How to repeat the comparison

1. Record the binary and model digests, device order, context limit, concurrency, sampling settings, tools and reasoning level.
2. Use actual work through the normal authenticated streaming client. Keep the same task, defaults and history policy for each build. Alternate the build order across repeated pairs.
3. Separate uncached conversations from follow-ups. Record input length, cache reuse, newly read tokens, generated tokens, finish reason, errors and answer quality. Let each request stop naturally.
4. Measure send to first token, send to first visible answer and send to completion independently. A reasoning token can arrive long before the answer. Include tool execution and later requests when measuring the whole task.
5. Report sample counts and spread, including failures and interruptions. Keep service restarts in the record. The [workspace validation guide](peer-workspace.md) lists the checks for mixed devices.
