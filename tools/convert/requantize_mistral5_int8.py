#!/usr/bin/env python3
"""Rewrite a Mistral 5 Nano v4 artifact with its dense matrices and head in INT8.

Every object that v4 stores as the lossless 12-bit `bf16_c12_g256` (the output head, the mixers'
projections, the shared experts, the MLPs and the MTP block's dense matrices) is decoded to its
exact BF16 words and stored as `q8_g128_fp16`: symmetric two's-complement INT8 codes in
[-127, 127] with one binary16 scale per 128 columns, in the existing `row_split_k128_v1` layout.
The router, the expert latent projections (`compress`/`expand`), the eleven down projections
that already stay BF16, the embeddings, norms, the Q4_0 proposal head, the vision tower and the
MXFP4 expert banks are copied byte for byte. The container stays v4; the provenance names the
new recipe and format revision.

usage: python3 -m tools.convert.requantize_mistral5_int8 INPUT.ninfer OUTPUT.ninfer \
    [--device cpu|cuda] [--rows-per-chunk N] [--method absmax|search] [--no-verify]
The default quantizer device is CPU (--device cpu), leaving the GPU to serving.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import time
from math import prod
from pathlib import Path

import numpy as np
import torch

from tools.artifact.codecs.row_split import encode_row_split, split_row_planes
from tools.artifact.formats import BF16_C12_G256, get_format
from tools.artifact.layouts import row_split_geometry
from tools.artifact.reader import Artifact
from tools.artifact.schema import ResourceSpec, TensorObject, TensorSpec, binding_parts

from .coded_bf16 import decode
from .mistral5 import CODED
from .quantization.groupwise import quantize_matrix, search_quantize_matrix

INT8_FORMAT = "q8_g128_fp16"
INT8_LAYOUT = "row_split_k128_v1"


def plan(base: Artifact) -> tuple[dict[str, str], list[str]]:
    """Object id -> parameter name for the matrices to convert, and the kept-BF16 names."""
    targets: dict[str, str] = {}
    kept: list[str] = []
    for name, binding in base.directory.bindings.items():
        if not CODED.fullmatch(name):
            continue
        parts = binding_parts(binding, base.by_id, name)
        if len(parts) != 1 or parts[0][1:] != (0, prod(base.by_id[parts[0][0]].shape)):
            raise ValueError(f"{name}: expected a binding of one whole object")
        oid = parts[0][0]
        obj = base.by_id[oid]
        if not isinstance(obj, TensorObject):
            raise ValueError(f"{name}: expected a tensor object, got {oid}")
        if obj.format == "bf16":
            kept.append(name)
            continue
        if obj.format != BF16_C12_G256.name or obj.layout != "row_blocks_v1":
            raise ValueError(
                f"{name}: expected {BF16_C12_G256.name}/row_blocks_v1 or bf16, "
                f"got {obj.format}/{obj.layout}"
            )
        if len(obj.shape) != 2 or obj.shape[1] % 128:
            raise ValueError(f"{name}: shape {obj.shape} is not a matrix of 128-column groups")
        if oid in targets:
            raise ValueError(f"{name} and {targets[oid]} bind the same object {oid}")
        targets[oid] = name
    if not targets:
        raise ValueError("no 12-bit dense matrix to requantize")
    return targets, sorted(kept)


def quantized_payload(
    base: Artifact,
    obj: TensorObject,
    spec,
    device: str,
    rows_per_chunk: int,
    stats: dict,
    method: str,
):
    """Yield one encoded INT8 object: the code plane row chunks, then the scale plane."""
    n, k = obj.shape
    geometry = row_split_geometry(spec, obj.shape)
    if geometry.k_pad != k:
        raise ValueError(f"{obj.id}: K={k} is not a whole number of 128-column groups")
    coded = BF16_C12_G256
    row_bytes = k // coded.block_elements * coded.block_bytes
    if obj.bytes != n * row_bytes:
        raise ValueError(f"{obj.id}: 12-bit object size differs from its shape")
    produced = 0
    scales: list[bytes] = []
    for begin in range(0, n, rows_per_chunk):
        count = min(rows_per_chunk, n - begin)
        raw = base.read_range(obj.offset + begin * row_bytes, count * row_bytes)
        if len(raw) != count * row_bytes:
            raise ValueError(f"{obj.id}: short read of rows {begin}..{begin + count}")
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(count, row_bytes)
        words = decode(blocks, coded)
        values = torch.from_numpy(np.ascontiguousarray(words).view(np.int16)).view(
            torch.bfloat16
        )
        if method == "search":
            encoded = search_quantize_matrix(values, spec, device=device)
        else:
            encoded = quantize_matrix(values, spec, device=device)
        codes = encoded.codes.detach().cpu()
        scale = encoded.scales.detach().cpu()
        if codes.dtype != torch.int8 or scale.dtype != torch.float16:
            raise ValueError(f"{obj.id}: quantizer returned unexpected dtypes")
        if bool(((codes < spec.qmin) | (codes > spec.qmax)).any()):
            raise ValueError(f"{obj.id}: codes outside [{spec.qmin}, {spec.qmax}]")
        if bool(((scale == 0).unsqueeze(-1) & (codes != 0)).any()):
            raise ValueError(f"{obj.id}: a zero-scale group has nonzero codes")
        if not bool(torch.isfinite(scale.float()).all()):
            raise ValueError(f"{obj.id}: non-finite scale")
        payload = encode_row_split(codes, scale, spec, (count, k))
        planes = split_row_planes(payload, row_split_geometry(spec, (count, k)))
        base_bytes = bytes(planes.base)
        scale_bytes = bytes(planes.scale)
        if len(base_bytes) != count * k:
            raise ValueError(f"{obj.id}: unexpected code plane size for {count} rows")
        if len(scale_bytes) != count * geometry.groups_per_row * 2:
            raise ValueError(f"{obj.id}: unexpected scale plane size for {count} rows")
        # Error of the stored INT8 values against the exact BF16 source words.
        approx = (
            codes.to(torch.float32) * scale.to(torch.float32).unsqueeze(-1)
        ).reshape(count, k)
        source = values.to(torch.float32)
        difference = approx - source
        stats["squared_error"] += float(difference.to(torch.float64).square().sum())
        stats["energy"] += float(source.to(torch.float64).square().sum())
        stats["max_abs"] = max(stats["max_abs"], float(difference.abs().max()))
        stats["codes"] += count * k
        scales.append(scale_bytes)
        produced += len(base_bytes)
        yield base_bytes
    if produced != geometry.scale_offset:
        if produced > geometry.scale_offset:
            raise ValueError(f"{obj.id}: code plane exceeds its scale offset")
        padding = bytes(geometry.scale_offset - produced)
        produced += len(padding)
        yield padding
    for chunk in scales:
        produced += len(chunk)
        yield chunk
    if produced != geometry.payload_bytes:
        raise ValueError(f"{obj.id}: encoded payload size differs from its geometry")


def requantize(
    source: Path,
    output: Path,
    *,
    device: str = "cpu",
    rows_per_chunk: int = 2048,
    verify: bool = True,
    method: str = "absmax",
) -> dict:
    from tools.artifact.writer import ArtifactWriter

    if rows_per_chunk <= 0:
        raise ValueError("rows_per_chunk must be positive")
    if method not in ("absmax", "search"):
        raise ValueError("method must be absmax or search")
    spec = get_format(INT8_FORMAT)
    report_path = Path(str(output) + ".conversion.json")
    if output.exists() or report_path.exists():
        raise FileExistsError(output)
    started = time.monotonic()
    with contextlib.ExitStack() as stack:
        base = stack.enter_context(Artifact(source))
        targets, kept = plan(base)
        directory = base.directory
        specs = []
        for obj in base.objects:
            if isinstance(obj, TensorObject):
                if obj.id in targets:
                    specs.append(
                        TensorSpec(obj.id, obj.shape, INT8_FORMAT, INT8_LAYOUT)
                    )
                else:
                    specs.append(
                        TensorSpec(
                            obj.id, obj.shape, obj.format, obj.layout, obj.divisors
                        )
                    )
            else:
                specs.append(ResourceSpec(obj.id, obj.bytes, obj.encoding))
        stats = {"squared_error": 0.0, "energy": 0.0, "max_abs": 0.0, "codes": 0}
        transformation = {
            "type": "mistral5_dense_int8_g128",
            "parent_artifact_id": base.artifact_id.hex(),
            "format": INT8_FORMAT,
            "layout": INT8_LAYOUT,
            "artifact_format_revision": 5,
            "matrices": len(targets),
            "algorithm": (
                "decode bf16_c12_g256 rows to exact BF16, then symmetric group-128 "
                "int8, fp16 scale, codes clamped [-127,127] "
                + (
                    "importance-weighted scale search without importance "
                    "(tools.convert.quantization.groupwise.search_quantize_matrix)"
                    if method == "search"
                    else "canonical absmax amax/127, round(x/scale) "
                    "(tools.convert.quantization.groupwise.quantize_matrix)"
                )
            ),
            "method": method,
            "kept_bf16": kept,
        }
        written: dict[str, str] = {}
        output.parent.mkdir(parents=True, exist_ok=True)
        with ArtifactWriter(
            output,
            specs,
            components=directory.components,
            bindings=directory.bindings,
            uses=directory.uses,
            metadata=directory.metadata,
            provenance={
                **directory.provenance,
                "recipe": "mistral5_mxfp4_int8",
                "mistral5_int8": transformation,
            },
            profile=base.profile,
        ) as writer:
            total = sum(obj.bytes for obj in base.objects)
            done, last = 0, time.monotonic()
            for obj in base.objects:
                digest = hashlib.sha256()
                label  = f"{targets.get(obj.id, obj.id)} [{obj.id}]"
                try:
                    if obj.id in targets:
                        def stream(obj=obj, digest=digest):
                            for chunk in quantized_payload(
                                base, obj, spec, device, rows_per_chunk, stats, method
                            ):
                                digest.update(chunk)
                                yield chunk

                        writer.write_object(obj.id, stream())
                    else:
                        def copy(obj=obj, digest=digest):
                            for chunk in base.iter_object(obj.id):
                                digest.update(chunk)
                                yield chunk

                        writer.write_object(obj.id, copy())
                except Exception as exc:
                    raise RuntimeError(f"{label}: {exc}") from exc
                written[obj.id] = digest.hexdigest()
                done += obj.bytes
                if time.monotonic() - last >= 15:
                    print(json.dumps({"bytes": done, "total": total}), flush=True)
                    last = time.monotonic()
            identity = writer.artifact_id.hex()
        if verify:
            with Artifact(output) as result:
                if (
                    result.directory.bindings != directory.bindings
                    or result.directory.components != directory.components
                    or result.profile != base.profile
                ):
                    raise ValueError("output metadata mismatch")
                for obj in result.objects:
                    data = hashlib.sha256()
                    for chunk in result.iter_object(obj.id):
                        data.update(chunk)
                    if data.hexdigest() != written[obj.id]:
                        raise ValueError(f"{obj.id}: written payload hash mismatch")
    codes = stats["codes"]
    rms = (stats["squared_error"] / max(codes, 1)) ** 0.5
    energy = (stats["energy"] / max(codes, 1)) ** 0.5
    report = {
        "artifact_id": identity,
        "file": output.name,
        "bytes": output.stat().st_size,
        "transformation": transformation,
        "requantized": sorted(targets.values()),
        "kept_bf16": kept,
        "max_abs_error": stats["max_abs"],
        "rms_error": rms,
        "relative_rms_error": rms / energy if energy else 0.0,
        "elapsed_seconds": time.monotonic() - started,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--device",
        default="cpu",
        help="torch device for quantization (default cpu; keep the GPU for serving)",
    )
    parser.add_argument(
        "--rows-per-chunk", type=int, default=2048, help="rows per quantized chunk"
    )
    parser.add_argument(
        "--no-verify", action="store_true", help="skip output readback hash verification"
    )
    parser.add_argument(
        "--method",
        choices=("absmax", "search"),
        default="absmax",
        help="grouped scale encoder: canonical absmax (default) or error-minimizing search",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            requantize(
                args.input,
                args.output,
                device=args.device,
                rows_per_chunk=args.rows_per_chunk,
                verify=not args.no_verify,
                method=args.method,
            ),
            indent=2,
        )
    )
