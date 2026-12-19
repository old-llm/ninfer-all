"""The INT8 dense/head format (q8_g128_fp16) and the v4 artifact rewriter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tools.artifact.codecs.row_split import dequantize_row_split, encode_row_split
from tools.artifact.formats import BF16_C12_G256
from tools.artifact.layouts import row_split_geometry
from tools.artifact.reader import Artifact
from tools.artifact.schema import ResourceSpec, TensorSpec
from tools.artifact.writer import ArtifactWriter
from tools.convert.coded_bf16 import decode, encode
from tools.convert.requantize_mistral5_int8 import INT8_FORMAT, requantize


def test_q8_g128_format_contract():
    shape = (3, 384)
    geometry = row_split_geometry(INT8_FORMAT, shape)
    assert geometry.k_pad == 384 and geometry.groups_per_row == 3
    assert geometry.base_bytes == 3 * 384
    assert geometry.scale_offset == 1280  # align_up(1152, 256)
    assert geometry.payload_bytes == geometry.scale_offset + 3 * 3 * 2
    codes = torch.arange(3 * 3 * 128, dtype=torch.int32).reshape(3, 3, 128) % 255 - 127
    codes = codes.to(torch.int8)
    scales = torch.tensor(
        [[0.0, 0.5, -1.0], [0.25, 2.0, 3.0], [4.0, 0.125, 8.0]], dtype=torch.float16
    )
    codes[0, 0] = 0  # a zero-scale group has zero codes
    payload = encode_row_split(codes, scales, INT8_FORMAT, shape)
    assert len(payload) == geometry.payload_bytes
    assert payload[0] == codes[0, 0, 0].item() & 0xFF
    assert not (np.frombuffer(payload[:1152], np.uint8) == 0x80).any()
    decoded = dequantize_row_split(payload, INT8_FORMAT, shape, dtype=torch.float32)
    expected = (codes.float() * scales.float().unsqueeze(-1)).reshape(shape)
    assert torch.equal(decoded, expected)
    with pytest.raises(ValueError, match="codes must be in"):
        bad = codes.clone()
        bad[0, 0, 0] = -128
        encode_row_split(bad, scales, INT8_FORMAT, shape)


def _tiny_source(path: Path):
    generator = torch.Generator().manual_seed(17)

    def steady_bf16(rows: int, cols: int) -> torch.Tensor:
        values = torch.empty((rows, cols), dtype=torch.float32).uniform_(
            0.25, 0.5, generator=generator
        )
        values[:, 1::2] *= -1
        return values.to(torch.bfloat16)

    head = steady_bf16(8, 512)
    wq = steady_bf16(4, 512)
    keep = torch.randn((4, 512), generator=generator).to(torch.bfloat16)
    norm = torch.ones((1, 512), dtype=torch.bfloat16)
    head_rows = encode(head.view(torch.int16).numpy().view(np.uint16), BF16_C12_G256)
    wq_rows = encode(wq.view(torch.int16).numpy().view(np.uint16), BF16_C12_G256)
    assert head_rows is not None and wq_rows is not None
    specs = [
        TensorSpec("head", (8, 512), BF16_C12_G256.name, "row_blocks_v1"),
        TensorSpec("wq", (4, 512), BF16_C12_G256.name, "row_blocks_v1"),
        TensorSpec("keep", (4, 512), "bf16", "contiguous_le_v1"),
        TensorSpec("norm", (1, 512), "bf16", "contiguous_le_v1"),
        ResourceSpec("template", 5),
    ]
    bindings = {
        "text/output/weight": {"object": "head"},
        "text/layers/0/attention/wq/weight": {"object": "wq"},
        "text/layers/0/ffn/ffn/w2/weight": {"object": "keep"},
        "text/norm/weight": {"object": "norm"},
    }
    with ArtifactWriter(
        path,
        specs,
        components={"text": {"config": {"architectures": ["Mistral5ForCausalLM"]}}},
        bindings=bindings,
        metadata={"name": "tiny"},
        provenance={"converter": "ninfer-v4", "recipe": "mistral5_mxfp4"},
    ) as writer:
        writer.write_object("head", head_rows.tobytes())
        writer.write_object("wq", wq_rows.tobytes())
        writer.write_object("keep", keep.view(torch.int16).numpy().tobytes())
        writer.write_object("norm", norm.view(torch.int16).numpy().tobytes())
        writer.write_object("template", b"hello")
    return {"head": head, "wq": wq, "keep": keep, "norm": norm}


def test_rewriter_converts_coded_targets_and_copies_the_rest(tmp_path):
    source, output = tmp_path / "source.ninfer", tmp_path / "int8.ninfer"
    tensors = _tiny_source(source)
    report = requantize(source, output, device="cpu", rows_per_chunk=3)
    assert report["transformation"]["format"] == INT8_FORMAT
    assert report["transformation"]["artifact_format_revision"] == 5
    assert report["transformation"]["matrices"] == 2
    assert sorted(report["requantized"]) == [
        "text/layers/0/attention/wq/weight",
        "text/output/weight",
    ]
    assert report["kept_bf16"] == ["text/layers/0/ffn/ffn/w2/weight"]
    assert report["relative_rms_error"] < 0.01
    with Artifact(source) as base, Artifact(output) as result:
        assert result.directory.bindings == base.directory.bindings
        assert result.directory.components == base.directory.components
        assert result.directory.uses == base.directory.uses
        assert result.directory.provenance["recipe"] == "mistral5_mxfp4_int8"
        assert result.directory.provenance["mistral5_int8"]["matrices"] == 2
        objects = {obj.id: obj for obj in result.objects}
        for oid in ("head", "wq"):
            obj = objects[oid]
            assert obj.format == INT8_FORMAT and obj.layout == "row_split_k128_v1"
            payload = result.read_object(oid)
            geometry = row_split_geometry(INT8_FORMAT, obj.shape)
            assert len(payload) == geometry.payload_bytes
            assert not (np.frombuffer(payload[: obj.shape[0] * obj.shape[1]], np.uint8) == 0x80).any()
            scales = np.frombuffer(payload[geometry.scale_offset :], "<f2")
            assert np.isfinite(scales).all()
            want = tensors[oid].float().reshape(obj.shape)
            got = dequantize_row_split(payload, INT8_FORMAT, obj.shape, dtype=torch.float32)
            relative = float(
                ((got - want).double().square().sum() / want.double().square().sum()).sqrt()
            )
            assert relative < 0.01
            raw_rows = base.read_object(oid)
            blocks = np.frombuffer(raw_rows, np.uint8).reshape(
                obj.shape[0], obj.shape[1] // 256 * 400
            )
            words = decode(blocks, BF16_C12_G256)
            assert np.array_equal(
                words, tensors[oid].view(torch.int16).numpy().view(np.uint16)
            )
        for oid in ("keep", "norm", "template"):
            assert objects[oid].format == base.by_id[oid].format
            assert result.read_object(oid) == base.read_object(oid)


def test_rewriter_search_method(tmp_path):
    source, output = tmp_path / "source.ninfer", tmp_path / "search.ninfer"
    _tiny_source(source)
    report = requantize(
        source, output, device="cpu", rows_per_chunk=4, method="search"
    )
    assert report["transformation"]["method"] == "search"
    assert "search_quantize_matrix" in report["transformation"]["algorithm"]
    assert report["relative_rms_error"] < 0.01
    with Artifact(output) as result:
        assert result.directory.provenance["mistral5_int8"]["method"] == "search"
        obj = result.by_id["head"]
        assert obj.format == INT8_FORMAT and obj.layout == "row_split_k128_v1"


def _single_coded_source(path: Path, shape: tuple[int, int]):
    """A tiny v4 artifact whose only object is a 12-bit matrix of `shape`."""
    generator = torch.Generator().manual_seed(29)
    values = torch.empty(shape, dtype=torch.float32).uniform_(0.25, 0.5, generator=generator)
    values[:, 1::2] *= -1
    matrix = values.to(torch.bfloat16)
    rows = encode(matrix.view(torch.int16).numpy().view(np.uint16), BF16_C12_G256)
    assert rows is not None
    parameter = "text/layers/0/attention/w_decay/weight"
    with ArtifactWriter(
        path,
        [TensorSpec("head", shape, BF16_C12_G256.name, "row_blocks_v1")],
        components={"text": {"config": {"architectures": ["Mistral5ForCausalLM"]}}},
        bindings={parameter: {"object": "head"}},
        metadata={"name": "single"},
        provenance={"converter": "ninfer-v4", "recipe": "mistral5_mxfp4"},
    ) as writer:
        writer.write_object("head", rows.tobytes())
    return matrix, parameter


@pytest.mark.parametrize(
    ("shape", "rows_per_chunk"), [((24, 3072), 5), ((3072, 3072), 512)]
)
def test_rewriter_converts_k3072_24_group_shape(tmp_path, shape, rows_per_chunk):
    """K=3072 has 24 groups of 128: scale [rows,24] against codes [rows,24,128] must broadcast
    along a trailing group axis (the real-object conversion failure), also across chunks."""
    source, output = tmp_path / "source.ninfer", tmp_path / "int8.ninfer"
    matrix, parameter = _single_coded_source(source, shape)
    report = requantize(source, output, device="cpu", rows_per_chunk=rows_per_chunk)
    assert report["transformation"]["matrices"] == 1
    assert report["requantized"] == [parameter]
    assert report["relative_rms_error"] < 0.01
    with Artifact(output) as result:
        obj = result.by_id["head"]
        assert obj.shape == shape and obj.format == INT8_FORMAT
        assert obj.layout == "row_split_k128_v1"
        payload = result.read_object("head")
        geometry = row_split_geometry(INT8_FORMAT, shape)
        assert geometry.groups_per_row == 24
        assert len(payload) == geometry.payload_bytes
        assert not (np.frombuffer(payload[: shape[0] * shape[1]], np.uint8) == 0x80).any()
        got = dequantize_row_split(payload, INT8_FORMAT, shape, dtype=torch.float32)
        want = matrix.float()
        relative = float(
            ((got - want).double().square().sum() / want.double().square().sum()).sqrt()
        )
        assert relative < 0.01


def test_rewriter_reports_object_name_on_failure(tmp_path, monkeypatch):
    source, output = tmp_path / "source.ninfer", tmp_path / "int8.ninfer"
    _, parameter = _single_coded_source(source, (24, 3072))

    def fail(*args, **kwargs):
        raise RuntimeError("forced quantizer failure")

    monkeypatch.setattr(
        "tools.convert.requantize_mistral5_int8.quantize_matrix", fail
    )
    with pytest.raises(RuntimeError, match=parameter):
        requantize(source, output, device="cpu", rows_per_chunk=5)
