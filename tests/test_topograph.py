from __future__ import annotations

import io
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ulvn_core.io import load_topomap
from ulvn_core.topograph import (
    TopographReader,
    TopographWriter,
)


def _make_jpeg_bytes(color: tuple[int, int, int], size: tuple[int, int] = (32, 24)) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _normalized_descriptors(n: int, d: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = rng.standard_normal((n, d)).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / norms


def test_topograph_roundtrip_and_readonly(tmp_path: Path) -> None:
    out_path = tmp_path / "map.topograph"
    desc = _normalized_descriptors(4, 16)
    adj = np.array(
        [
            [0, 120, 0, 0],
            [120, 0, 80, 0],
            [0, 80, 0, 50],
            [0, 0, 50, 0],
        ],
        dtype=np.int32,
    )
    raw_adj = adj.copy()
    raw_adj[0, 2] = 10
    raw_adj[2, 0] = 10

    nodes = [
        ("cam0/000000.jpg", _make_jpeg_bytes((255, 0, 0))),
        ("cam0/000001.jpg", _make_jpeg_bytes((0, 255, 0))),
        ("cam1/000000.jpg", _make_jpeg_bytes((0, 0, 255))),
        ("000003.jpg", _make_jpeg_bytes((255, 255, 0))),
    ]
    viz_bytes = _make_jpeg_bytes((128, 128, 128), size=(64, 64))

    writer = TopographWriter(out_path)
    written = writer.write(
        descriptors=desc,
        adjacency_matrix=adj,
        nodes=nodes,
        vpr_arch="megaloc",
        vpr_img_size=[320, 320],
        pruned=True,
        mapping_params={"index_type": "flat", "num_threads": 1},
        raw_adjacency_matrix=raw_adj,
        artifacts={"pruned_graph_viz.png": (viz_bytes, "image/png")},
    )
    assert written == out_path
    assert out_path.exists()
    assert not out_path.with_name(f"{out_path.name}.tmp").exists()

    # Make file strictly read-only to verify immutable URI mode
    out_path.chmod(0o444)

    with TopographReader(out_path) as reader:
        assert reader.node_count == 4
        assert reader.metadata.vpr_arch == "megaloc"
        assert reader.metadata.descriptor_dim == 16
        assert reader.metadata.vpr_img_size == [320, 320]
        assert reader.metadata.mapping_params["index_type"] == "flat"
        assert np.allclose(reader.descriptors, desc, atol=1e-6)
        assert np.array_equal(reader.adjacency_matrix, adj)
        assert np.array_equal(reader.raw_adjacency_matrix, raw_adj)
        assert reader.image_names == [
            "cam0/000000.jpg",
            "cam0/000001.jpg",
            "cam1/000000.jpg",
            "000003.jpg",
        ]

        # Node resolution: exact, unambiguous basename, ambiguous basename, missing
        assert reader.resolve_node_by_name("cam1/000000.jpg") == 2
        assert reader.resolve_node_by_name("000001.jpg") == 1
        assert reader.resolve_node_by_name("000003.jpg") == 3
        with pytest.raises(ValueError, match="Ambiguous"):
            reader.resolve_node_by_name("000000.jpg")
        with pytest.raises(KeyError):
            reader.resolve_node_by_name("missing.jpg")

        raw_img, mime = reader.get_image_bytes(0)
        assert mime == "image/jpeg"
        assert len(raw_img) > 0
        pil_img = reader.get_pil_image(1)
        assert pil_img.size == (32, 24)
        assert pil_img.mode == "RGB"

        art = reader.get_artifact("pruned_graph_viz.png")
        assert art is not None
        assert art[0] == viz_bytes
        assert art[1] == "image/png"
        assert reader.get_artifact("nonexistent") is None

        # Immutable read-only mode rejects writes
        with pytest.raises(sqlite3.OperationalError):
            reader._conn.execute("DELETE FROM metadata")

        val = reader.validate()
        assert val["errors"] == []
        assert val["warnings"] == []
        assert val["nodes"] == 4
        assert val["descriptor_dim"] == 16

    # Dispatch via ulvn_core.io.load_topomap
    topo = load_topomap(topograph_path=out_path)
    assert np.allclose(topo.descriptors, desc)
    assert np.array_equal(topo.adjacency_matrix, adj)
    assert len(topo.image_paths) == 4


def test_topograph_atomic_failure_preserves_existing(tmp_path: Path) -> None:
    out_path = tmp_path / "map.topograph"
    desc = _normalized_descriptors(2, 8)
    adj = np.array([[0, 1], [1, 0]], dtype=np.int32)
    nodes = [
        ("0.jpg", _make_jpeg_bytes((1, 2, 3))),
        ("1.jpg", _make_jpeg_bytes((4, 5, 6))),
    ]
    TopographWriter(out_path).write(desc, adj, nodes)
    original_bytes = out_path.read_bytes()

    # Trigger failure (duplicate image_name)
    bad_nodes = [
        ("dup.jpg", _make_jpeg_bytes((1, 2, 3))),
        ("dup.jpg", _make_jpeg_bytes((4, 5, 6))),
    ]
    with pytest.raises(ValueError, match="Duplicate"):
        TopographWriter(out_path).write(desc, adj, bad_nodes)

    assert out_path.read_bytes() == original_bytes
    assert not out_path.with_name(f"{out_path.name}.tmp").exists()


def test_topograph_validation_detects_isolated_and_nan(tmp_path: Path) -> None:
    out_path = tmp_path / "bad.topograph"
    desc = _normalized_descriptors(3, 8)
    desc[1, 0] = np.nan
    adj = np.array([[0, 10, 0], [10, 0, 0], [0, 0, 0]], dtype=np.float32)
    nodes = [(f"{i}.jpg", _make_jpeg_bytes((i * 50, 0, 0))) for i in range(3)]
    TopographWriter(out_path).write(desc, adj, nodes)

    with TopographReader(out_path) as reader:
        report = reader.validate()
        assert any("NaN or Inf" in e for e in report["errors"])
        assert report["isolated_node_count"] == 1

    # Also test validate_topomap CLI on valid file
    good_path = tmp_path / "good.topograph"
    good_desc = _normalized_descriptors(2, 8)
    good_adj = np.array([[0, 5], [5, 0]], dtype=np.int32)
    TopographWriter(good_path).write(good_desc, good_adj, nodes[:2])
    proc = subprocess.run(
        [sys.executable, "scripts/validate_topomap.py", "--topograph", str(good_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
