#!/usr/bin/env python3
"""Quality comparison of a Mistral 5 Nano INT8 artifact against its original v4 artifact.

Two checks on the GPU host, both running the two artifacts with identical flags:

* ``perplexity``: scores the same text set with ``ninfer-perplexity`` for both artifacts and
  reports each perplexity, their ratio, and the empirical next-token logit KL
  ``mean_nll(int8) - mean_nll(original)`` nats per token on the same scored tokens (the corpus
  estimate of KL between the two next-token distributions).
* ``agreement``: runs greedy ``ninfer`` completions (``--max-new 128``, no drafts and optional
  MTP drafts) on a fixed prompt set for both artifacts and reports exact and whitespace-normalized
  answer agreement, first divergence, and per-run decode/prefill rates.

Usage:
    python3 tools/eval/mistral5_int8_quality.py all \\
        --base-model models/NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer \\
        --int8-model models/NemoChonk-Nano-95B-A7B-Preview-MXFP4-int8.ninfer \\
        --ninfer build/apps/ninfer --perplexity build/apps/ninfer-perplexity \\
        --text eval/corpora/perplexity-1m/data/wikitext/00.txt \\
        --out-dir profiles/ninfer_int8_quality
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_PROMPTS = [
    ("fact", "What is the capital of France? Reply with only the city name."),
    ("sum", "Compute 17 * 23 + 5. Reply with only the number."),
    ("code", "Write a Python function named add(a, b) that returns the sum of two integers. "
             "Reply with only the code block."),
    ("explain", "Explain in three short sentences why the sky appears blue."),
    ("list", "List the first five prime numbers separated by commas."),
]

# apps/cli/main.cpp print_metric() prefixes every summary row with "summary"; rates carry an
# optional k/M/G/T prefix from format_pretty_rate().
SPEED = re.compile(r"(?m)^summary\s+(prefill speed|decode speed)\s+([\d.,]+)\s*([kMGT]?)\s+tok/s\s*$")
GENERATED = re.compile(r"(?m)^summary\s+generated tokens\s+([\d,]+)\s*$")
_RATE_SCALE = {"": 1.0, "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}


def run(cmd: list[str], timeout: float | None = None) -> subprocess.CompletedProcess:
    print("+ " + " ".join(cmd), file=sys.stderr, flush=True)
    return subprocess.run(cmd, text=True, capture_output=True, timeout=timeout, check=False)


def parse_rates(stderr: str) -> dict:
    rates = {}
    for label, value, prefix in SPEED.findall(stderr):
        rates[label.replace(" ", "_")] = float(value.replace(",", "")) * _RATE_SCALE[prefix]
    generated = GENERATED.search(stderr)
    if generated:
        rates["generated_tokens"] = int(generated.group(1).replace(",", ""))
    return rates


def freshness_dir(root: Path, name: str) -> Path:
    path = root / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{name}"
    suffix = 1
    while path.exists():
        path = root / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{name}-{suffix}"
        suffix += 1
    path.mkdir(parents=True)
    return path


def run_perplexity(args) -> dict:
    out = args.out_dir / "perplexity"
    out.mkdir(parents=True, exist_ok=True)
    reports = {}
    commands = {}
    results = {}
    for label, model in (("base", args.base_model), ("int8", args.int8_model)):
        directory = freshness_dir(out, label)
        command = [
            str(args.perplexity),
            str(model),
            "--output", str(directory),
            "--expert-residency", "host",
            "--context", str(args.context),
            "--stride", str(args.stride),
            "--kv-dtype", args.kv_dtype,
        ]
        if args.text:
            command += ["--text", str(args.text)]
        else:
            command += ["--corpus", str(args.corpus)]
            if args.quick:
                command += ["--quick"]
        commands[label] = command
        done = run(command)
        (directory / "stdout.txt").write_text(done.stdout)
        (directory / "stderr.txt").write_text(done.stderr)
        if done.returncode != 0:
            raise RuntimeError(
                f"ninfer-perplexity failed for {label} (exit {done.returncode}); "
                f"see {directory / 'stderr.txt'}"
            )
        report_path = directory / "report.json"
        if not report_path.exists():
            raise RuntimeError(f"missing perplexity report {report_path}")
        report = json.loads(report_path.read_text())
        reports[label] = report
        results[label] = {
            "report": str(report_path),
            "mean_nll": report["overall"]["mean_nll"],
            "perplexity": report["overall"]["perplexity"],
            "scored_tokens": report["overall"]["scored_tokens"],
        }
    base, int8 = results["base"], results["int8"]
    if base["scored_tokens"] != int8["scored_tokens"]:
        raise RuntimeError(
            "artifacts scored different token counts: "
            f"{base['scored_tokens']} vs {int8['scored_tokens']}"
        )
    result = {
        "mode": "text" if args.text else "corpus",
        "text": str(args.text) if args.text else str(args.corpus),
        "quick": bool(args.quick) if not args.text else False,
        "context": args.context,
        "stride": args.stride,
        "kv_dtype": args.kv_dtype,
        "base": base,
        "int8": int8,
        "perplexity_ratio_int8_over_base": int8["perplexity"] / base["perplexity"],
        "perplexity_delta_pct": (int8["perplexity"] / base["perplexity"] - 1.0) * 100.0,
        "kl_nats_per_token": int8["mean_nll"] - base["mean_nll"],
        "commands": commands,
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def normalized(text: str) -> str:
    return " ".join(text.split())


def load_prompts(args) -> list[tuple[str, str]]:
    if args.prompts_file:
        data = json.loads(Path(args.prompts_file).read_text())
        if not isinstance(data, list) or not data:
            raise ValueError("--prompts-file must be a nonempty JSON list of {name, prompt}")
        return [(str(item["name"]), str(item["prompt"])) for item in data]
    return list(DEFAULT_PROMPTS)


def agreement_command(args, model, prompt: str, spec: str) -> list[str]:
    command = [
        str(args.ninfer),
        str(model),
        "--expert-residency", "host",
        "--max-context", str(args.max_context),
        "--max-new", str(args.max_new),
        "--greedy",
        "--reasoning-effort", "low",
        "--kv-dtype", args.kv_dtype,
        "--spec", spec,
    ]
    if spec == "mtp":
        command += ["--draft-tokens", str(args.draft_tokens)]
    command += ["--prompt", prompt]
    return command


def run_agreement(args) -> dict:
    out = args.out_dir / "agreement"
    out.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts(args)
    cases = []
    for name, prompt in prompts:
        for spec in args.specs:
            answers = {}
            rates = {}
            commands = {}
            for label, model in (("base", args.base_model), ("int8", args.int8_model)):
                command = agreement_command(args, model, prompt, spec)
                commands[label] = command
                done = run(command)
                (out / f"{name}-{spec}-{label}.out").write_text(done.stdout)
                (out / f"{name}-{spec}-{label}.log").write_text(done.stderr)
                if done.returncode != 0:
                    raise RuntimeError(
                        f"ninfer failed for {label} on {name}/{spec} (exit {done.returncode}); "
                        f"see {out / f'{name}-{spec}-{label}.log'}"
                    )
                answers[label] = done.stdout
                rates[label] = parse_rates(done.stderr)
            base, int8 = answers["base"], answers["int8"]
            exact = base == int8
            same_normalized = normalized(base) == normalized(int8)
            first_diff = next(
                (i for i, (a, b) in enumerate(zip(base, int8)) if a != b),
                min(len(base), len(int8)),
            )
            cases.append({
                "name": name,
                "spec": spec,
                "exact_text_match": exact,
                "normalized_match": same_normalized,
                "first_divergence_char": None if exact else first_diff,
                "answer_chars_base": len(base),
                "answer_chars_int8": len(int8),
                "similarity": difflib.SequenceMatcher(None, base, int8).ratio(),
                "sha256_base": hashlib.sha256(base.encode()).hexdigest(),
                "sha256_int8": hashlib.sha256(int8.encode()).hexdigest(),
                "rates_base": rates["base"],
                "rates_int8": rates["int8"],
                "commands": commands,
            })
    result = {
        "max_context": args.max_context,
        "max_new": args.max_new,
        "kv_dtype": args.kv_dtype,
        "specs": args.specs,
        "draft_tokens": args.draft_tokens,
        "cases": cases,
        "exact_agreement_pct": 100.0 * sum(c["exact_text_match"] for c in cases) / len(cases),
        "normalized_agreement_pct": 100.0 * sum(c["normalized_match"] for c in cases) / len(cases),
        "mean_similarity": sum(c["similarity"] for c in cases) / len(cases),
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("mode", choices=("perplexity", "agreement", "all"))
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--int8-model", type=Path, required=True)
    parser.add_argument("--ninfer", type=Path, default=Path("build/apps/ninfer"))
    parser.add_argument("--perplexity", type=Path,
                        default=Path("build/apps/ninfer-perplexity"))
    parser.add_argument("--out-dir", type=Path,
                        default=Path("profiles/ninfer_int8_quality"))
    parser.add_argument("--text", type=Path, help="UTF-8 text file to score")
    parser.add_argument("--corpus", type=Path, help="perplexity corpus manifest.json")
    parser.add_argument("--quick", action="store_true", help="score one stream per domain")
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--stride", type=int, default=2048)
    parser.add_argument("--kv-dtype", default="fp8")
    parser.add_argument("--prompts-file", type=Path,
                        help="JSON list of {name, prompt}; defaults to built-in prompts")
    parser.add_argument("--specs", nargs="+", choices=("none", "mtp"), default=["none", "mtp"])
    parser.add_argument("--max-context", type=int, default=65536)
    parser.add_argument("--max-new", type=int, default=128)
    parser.add_argument("--draft-tokens", type=int, default=2)
    args = parser.parse_args()
    if args.mode in ("perplexity", "all") and not args.text and not args.corpus:
        parser.error("perplexity mode needs --text FILE or --corpus manifest.json")
    if args.quick and not args.corpus:
        parser.error("--quick requires --corpus")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    if args.mode in ("perplexity", "all"):
        summary["perplexity"] = run_perplexity(args)
    if args.mode in ("agreement", "all"):
        summary["agreement"] = run_agreement(args)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
