"""Self-contained SQLite3 `.topograph` map artifact writer, reader, and validator."""

from __future__ import annotations

import hashlib
import io
import json
import os
import posixpath
import sqlite3
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union
from urllib.parse import quote

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

TOPOGRAPH_APPLICATION_ID = 0x544F504F  # 'TOPO' (1414484047)
TOPOGRAPH_SCHEMA_VERSION = 1

DEFAULT_VPR_NORMALIZATION: Dict[str, List[float]] = {
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}

_FORMAT_TO_MIME = {
    "JPEG": "image/jpeg",
    "JPG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "BMP": "image/bmp",
    "TIFF": "image/tiff",
}

_EXT_TO_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}


class TopographMetadata(BaseModel):
    """Typed metadata stored in the `.topograph` `metadata` table."""

    schema_version: int = TOPOGRAPH_SCHEMA_VERSION
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    node_count: int
    descriptor_dim: int
    vpr_arch: str = "megaloc"
    vpr_img_size: List[int] = Field(default_factory=lambda: [320, 320])
    vpr_normalization: Dict[str, List[float]] = Field(
        default_factory=lambda: {
            "mean": list(DEFAULT_VPR_NORMALIZATION["mean"]),
            "std": list(DEFAULT_VPR_NORMALIZATION["std"]),
        }
    )
    pruned: bool = True
    mapping_params: Dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class NodeImageInput:
    """Input image record for writing a node into `.topograph`."""

    image_name: str
    image_bytes: bytes
    mime_type: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    sha256: Optional[str] = None


def _normalize_posix_name(name: str) -> str:
    clean = name.replace("\\", "/").lstrip("/")
    norm = posixpath.normpath(clean)
    if norm in ("", ".") or norm.startswith("../") or norm == "..":
        raise ValueError(f"Invalid canonical image_name: {name!r}")
    return norm


def _inspect_image(image_bytes: bytes, image_name: str) -> Tuple[str, int, int, str]:
    with Image.open(io.BytesIO(image_bytes)) as img:
        width, height = img.size
        fmt = (img.format or "").upper()
    mime = _FORMAT_TO_MIME.get(fmt)
    if mime is None:
        ext = Path(image_name).suffix.lower()
        mime = _EXT_TO_MIME.get(ext, "application/octet-stream")
    digest = hashlib.sha256(image_bytes).hexdigest()
    return mime, int(width), int(height), digest


def _encode_tensor(arr: np.ndarray, compress: bool = True) -> Tuple[str, str, str, bytes]:
    c_arr = np.ascontiguousarray(arr)
    raw = c_arr.tobytes()
    if compress:
        data = zlib.compress(raw, level=6)
        compression = "zlib"
    else:
        data = raw
        compression = "none"
    return str(c_arr.dtype), json.dumps(list(c_arr.shape)), compression, data


def _decode_tensor(dtype_str: str, shape_json: str, compression: str, data: bytes) -> np.ndarray:
    if compression == "zlib":
        raw = zlib.decompress(data)
    elif compression == "none":
        raw = data
    else:
        raise ValueError(f"Unsupported tensor compression: {compression!r}")
    shape = tuple(json.loads(shape_json))
    arr = np.frombuffer(raw, dtype=np.dtype(dtype_str)).reshape(shape)
    return arr.copy()


class TopographWriter:
    """Atomic writer for self-contained SQLite3 `.topograph` files."""

    def __init__(self, output_path: Union[str, Path]) -> None:
        self.output_path = Path(output_path)

    def write(
        self,
        descriptors: np.ndarray,
        adjacency_matrix: np.ndarray,
        nodes: Sequence[Union[NodeImageInput, Tuple[str, Union[bytes, Path]]]],
        metadata: Optional[TopographMetadata] = None,
        *,
        vpr_arch: str = "megaloc",
        vpr_img_size: Sequence[int] = (320, 320),
        pruned: bool = True,
        mapping_params: Optional[Dict[str, Any]] = None,
        raw_adjacency_matrix: Optional[np.ndarray] = None,
        artifacts: Optional[Dict[str, Tuple[bytes, str]]] = None,
        compress_descriptors: bool = False,
    ) -> Path:
        """Write a `.topograph` database atomically via temp file + integrity check."""

        desc = np.asarray(descriptors, dtype=np.float32)
        adj = np.asarray(adjacency_matrix)
        if desc.ndim != 2:
            raise ValueError(f"descriptors must be 2D [N, D], got {desc.shape}")
        if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
            raise ValueError(f"adjacency_matrix must be square [N, N], got {adj.shape}")
        n_nodes, desc_dim = desc.shape
        if adj.shape[0] != n_nodes:
            raise ValueError(
                f"Node count mismatch: descriptors={n_nodes}, adjacency={adj.shape[0]}"
            )
        if len(nodes) != n_nodes:
            raise ValueError(f"Node count mismatch: descriptors={n_nodes}, nodes={len(nodes)}")
        if raw_adjacency_matrix is not None:
            raw_adj = np.asarray(raw_adjacency_matrix)
            if raw_adj.shape != (n_nodes, n_nodes):
                raise ValueError(
                    f"raw_adjacency_matrix shape {raw_adj.shape} != ({n_nodes}, {n_nodes})"
                )
        else:
            raw_adj = None

        if metadata is None:
            metadata = TopographMetadata(
                node_count=n_nodes,
                descriptor_dim=desc_dim,
                vpr_arch=vpr_arch,
                vpr_img_size=[int(vpr_img_size[0]), int(vpr_img_size[1])],
                pruned=pruned,
                mapping_params=dict(mapping_params or {}),
            )
        else:
            metadata = metadata.model_copy(
                update={"node_count": n_nodes, "descriptor_dim": desc_dim}
            )

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.output_path.with_name(f"{self.output_path.name}.tmp")
        if tmp_path.exists():
            tmp_path.unlink()

        conn: Optional[sqlite3.Connection] = None
        try:
            conn = sqlite3.connect(str(tmp_path))
            conn.execute("PRAGMA page_size = 65536;")
            conn.execute(f"PRAGMA application_id = {TOPOGRAPH_APPLICATION_ID};")
            conn.execute(f"PRAGMA user_version = {TOPOGRAPH_SCHEMA_VERSION};")
            conn.execute("PRAGMA journal_mode = OFF;")
            conn.execute("PRAGMA synchronous = OFF;")

            conn.executescript(
                """
                CREATE TABLE metadata (
                    key   TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE nodes (
                    node_id      INTEGER PRIMARY KEY CHECK (node_id >= 0),
                    image_name   TEXT NOT NULL UNIQUE,
                    mime_type    TEXT NOT NULL,
                    width        INTEGER NOT NULL,
                    height       INTEGER NOT NULL,
                    sha256       TEXT NOT NULL,
                    image_bytes  BLOB NOT NULL
                );

                CREATE TABLE tensors (
                    name         TEXT PRIMARY KEY,
                    dtype        TEXT NOT NULL,
                    shape        TEXT NOT NULL,
                    compression  TEXT NOT NULL,
                    data         BLOB NOT NULL
                );

                CREATE TABLE artifacts (
                    name         TEXT PRIMARY KEY,
                    mime_type    TEXT NOT NULL,
                    data         BLOB NOT NULL
                );
                """
            )

            meta_dict = metadata.model_dump()
            conn.executemany(
                "INSERT INTO metadata (key, value) VALUES (?, ?)",
                [(k, json.dumps(v)) for k, v in meta_dict.items()],
            )

            seen_names = set()
            node_rows = []
            for idx, entry in enumerate(nodes):
                if isinstance(entry, NodeImageInput):
                    img_name = _normalize_posix_name(entry.image_name)
                    img_bytes = entry.image_bytes
                    mime = entry.mime_type
                    width = entry.width
                    height = entry.height
                    sha = entry.sha256
                else:
                    raw_name, raw_payload = entry
                    img_name = _normalize_posix_name(raw_name)
                    img_bytes = (
                        Path(raw_payload).read_bytes()
                        if isinstance(raw_payload, (str, Path))
                        else bytes(raw_payload)
                    )
                    mime = None
                    width = None
                    height = None
                    sha = None

                if img_name in seen_names:
                    raise ValueError(f"Duplicate image_name in topograph: {img_name!r}")
                seen_names.add(img_name)

                if not img_bytes:
                    raise ValueError(f"Empty image bytes for node {idx} ({img_name})")

                if mime is None or width is None or height is None or sha is None:
                    det_mime, det_w, det_h, det_sha = _inspect_image(img_bytes, img_name)
                    mime = mime or det_mime
                    width = width if width is not None else det_w
                    height = height if height is not None else det_h
                    sha = sha or det_sha

                node_rows.append((idx, img_name, mime, width, height, sha, img_bytes))

            conn.executemany(
                """
                INSERT INTO nodes (node_id, image_name, mime_type, width, height, sha256, image_bytes)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                node_rows,
            )

            tensor_rows = []
            for t_name, t_arr, use_zlib in [
                ("descriptors", desc, compress_descriptors),
                ("adjacency_matrix", adj, True),
            ]:
                dtype_s, shape_s, comp_s, blob = _encode_tensor(t_arr, compress=use_zlib)
                tensor_rows.append((t_name, dtype_s, shape_s, comp_s, blob))

            if raw_adj is not None:
                dtype_s, shape_s, comp_s, blob = _encode_tensor(raw_adj, compress=True)
                tensor_rows.append(("raw_adjacency_matrix", dtype_s, shape_s, comp_s, blob))

            conn.executemany(
                "INSERT INTO tensors (name, dtype, shape, compression, data) VALUES (?, ?, ?, ?, ?)",
                tensor_rows,
            )

            if artifacts:
                art_rows = []
                for art_name, (art_bytes, art_mime) in artifacts.items():
                    art_rows.append((art_name, art_mime, bytes(art_bytes)))
                conn.executemany(
                    "INSERT INTO artifacts (name, mime_type, data) VALUES (?, ?, ?)",
                    art_rows,
                )

            conn.commit()
            check_row = conn.execute("PRAGMA integrity_check;").fetchone()
            if not check_row or check_row[0] != "ok":
                raise RuntimeError(f"SQLite integrity check failed: {check_row}")
            conn.close()
            conn = None

            os.replace(tmp_path, self.output_path)
            return self.output_path
        except Exception:
            if conn is not None:
                conn.close()
            if tmp_path.exists():
                tmp_path.unlink()
            raise


class TopographReader:
    """Read-only immutable SQLite3 `.topograph` reader."""

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"Topograph file not found: {self.path}")

        uri = f"file:{quote(str(self.path))}?mode=ro&immutable=1"
        self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)

        app_id_row = self._conn.execute("PRAGMA application_id;").fetchone()
        if not app_id_row or int(app_id_row[0]) != TOPOGRAPH_APPLICATION_ID:
            self._conn.close()
            raise ValueError(
                f"{self.path} is not a valid .topograph file (unexpected SQLite application_id)"
            )

        self._metadata_cache: Optional[TopographMetadata] = None
        self._descriptors_cache: Optional[np.ndarray] = None
        self._adjacency_cache: Optional[np.ndarray] = None
        self._image_names_cache: Optional[List[str]] = None

    def close(self) -> None:
        if getattr(self, "_conn", None) is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "TopographReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def metadata(self) -> TopographMetadata:
        if self._metadata_cache is None:
            rows = self._conn.execute("SELECT key, value FROM metadata").fetchall()
            raw = {k: json.loads(v) for k, v in rows}
            self._metadata_cache = TopographMetadata(**raw)
        return self._metadata_cache

    def _load_tensor(self, name: str) -> Optional[np.ndarray]:
        row = self._conn.execute(
            "SELECT dtype, shape, compression, data FROM tensors WHERE name = ?",
            (name,),
        ).fetchone()
        if row is None:
            return None
        return _decode_tensor(row[0], row[1], row[2], bytes(row[3]))

    @property
    def descriptors(self) -> np.ndarray:
        if self._descriptors_cache is None:
            arr = self._load_tensor("descriptors")
            if arr is None:
                raise KeyError("Missing 'descriptors' tensor in .topograph")
            self._descriptors_cache = arr.astype(np.float32, copy=False)
        return self._descriptors_cache

    @property
    def adjacency_matrix(self) -> np.ndarray:
        if self._adjacency_cache is None:
            arr = self._load_tensor("adjacency_matrix")
            if arr is None:
                raise KeyError("Missing 'adjacency_matrix' tensor in .topograph")
            self._adjacency_cache = arr
        return self._adjacency_cache

    @property
    def raw_adjacency_matrix(self) -> Optional[np.ndarray]:
        return self._load_tensor("raw_adjacency_matrix")

    @property
    def node_count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM nodes").fetchone()
        return int(row[0]) if row else 0

    @property
    def image_names(self) -> List[str]:
        if self._image_names_cache is None:
            rows = self._conn.execute(
                "SELECT image_name FROM nodes ORDER BY node_id ASC"
            ).fetchall()
            self._image_names_cache = [str(r[0]) for r in rows]
        return list(self._image_names_cache)

    def resolve_node_by_name(self, name: str) -> int:
        """Resolve a canonical `image_name` or unambiguous basename to its `node_id`."""

        norm = name.replace("\\", "/").lstrip("/")
        row = self._conn.execute(
            "SELECT node_id FROM nodes WHERE image_name = ?",
            (norm,),
        ).fetchone()
        if row is not None:
            return int(row[0])

        target_base = posixpath.basename(norm)
        matches = [
            (idx, img_name)
            for idx, img_name in enumerate(self.image_names)
            if posixpath.basename(img_name) == target_base
        ]
        if len(matches) == 1:
            return int(matches[0][0])
        if len(matches) > 1:
            candidates = ", ".join(m[1] for m in matches)
            raise ValueError(
                f"Ambiguous image name {name!r}; matching candidates: {candidates}"
            )
        raise KeyError(f"Image name {name!r} not found in .topograph")

    def get_image_bytes(self, node_id: int) -> Tuple[bytes, str]:
        row = self._conn.execute(
            "SELECT image_bytes, mime_type FROM nodes WHERE node_id = ?",
            (int(node_id),),
        ).fetchone()
        if row is None:
            raise KeyError(f"node_id {node_id} not found in .topograph")
        return bytes(row[0]), str(row[1])

    def get_pil_image(self, node_id: int) -> Image.Image:
        img_bytes, _ = self.get_image_bytes(node_id)
        with Image.open(io.BytesIO(img_bytes)) as img:
            return img.convert("RGB")

    def get_artifact(self, name: str) -> Optional[Tuple[bytes, str]]:
        row = self._conn.execute(
            "SELECT data, mime_type FROM artifacts WHERE name = ?",
            (name,),
        ).fetchone()
        if row is None:
            return None
        return bytes(row[0]), str(row[1])

    def list_artifacts(self) -> List[str]:
        rows = self._conn.execute("SELECT name FROM artifacts ORDER BY name ASC").fetchall()
        return [str(r[0]) for r in rows]

    def validate(self) -> Dict[str, Any]:
        """Run structural, numerical, and image integrity checks."""

        errors: List[str] = []
        warnings: List[str] = []

        meta = self.metadata
        descriptors = self.descriptors
        adjacency = self.adjacency_matrix

        if descriptors.ndim != 2:
            errors.append(f"descriptors must be 2D [N, D], got {descriptors.shape}")
        if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
            errors.append(f"adjacency_matrix must be square [N, N], got {adjacency.shape}")
        if descriptors.ndim == 2 and adjacency.ndim == 2 and descriptors.shape[0] != adjacency.shape[0]:
            errors.append(
                f"node count mismatch: descriptors={descriptors.shape[0]}, adjacency={adjacency.shape[0]}"
            )

        n_desc = int(descriptors.shape[0]) if descriptors.ndim >= 1 else 0
        d_desc = int(descriptors.shape[1]) if descriptors.ndim >= 2 else 0

        if meta.node_count != n_desc:
            errors.append(f"metadata.node_count ({meta.node_count}) != descriptors rows ({n_desc})")
        if meta.descriptor_dim != d_desc:
            errors.append(
                f"metadata.descriptor_dim ({meta.descriptor_dim}) != descriptors cols ({d_desc})"
            )

        if not np.all(np.isfinite(descriptors)):
            errors.append("descriptors contain NaN or Inf values")
        if not np.all(np.isfinite(adjacency)):
            errors.append("adjacency matrix contains NaN or Inf values")
        if np.any(adjacency < 0):
            warnings.append(
                "adjacency matrix contains negative entries; only positive entries are treated as edges"
            )

        positive = adjacency > 0
        row_degrees = positive.sum(axis=1)
        col_degrees = positive.sum(axis=0)
        isolated = np.where((row_degrees + col_degrees) == 0)[0].astype(int).tolist()
        if isolated:
            warnings.append(f"{len(isolated)} isolated nodes found")

        node_rows = self._conn.execute(
            "SELECT node_id, length(image_bytes) FROM nodes ORDER BY node_id ASC"
        ).fetchall()
        node_ids = [int(r[0]) for r in node_rows]
        empty_blobs = [int(r[0]) for r in node_rows if int(r[1]) <= 0]

        if len(node_rows) != n_desc:
            errors.append(f"nodes table count ({len(node_rows)}) != descriptors rows ({n_desc})")
        if node_ids != list(range(len(node_rows))):
            errors.append("node_id sequence is not contiguous 0..N-1")
        if empty_blobs:
            errors.append(f"{len(empty_blobs)} nodes have empty image_bytes BLOBs")

        symmetric = bool(np.allclose(adjacency, adjacency.T))
        return {
            "topograph_path": str(self.path),
            "schema_version": meta.schema_version,
            "vpr_arch": meta.vpr_arch,
            "vpr_img_size": list(meta.vpr_img_size),
            "pruned": meta.pruned,
            "nodes": n_desc,
            "descriptor_dim": d_desc,
            "adjacency_shape": list(adjacency.shape),
            "adjacency_dtype": str(adjacency.dtype),
            "directed_edges": int(np.count_nonzero(positive)),
            "undirected_edge_upper_bound": int(np.count_nonzero(np.triu(positive, k=1))),
            "symmetric": symmetric,
            "isolated_nodes": isolated[:20],
            "isolated_node_count": len(isolated),
            "image_path_count": len(node_rows),
            "missing_image_count": len(empty_blobs),
            "artifacts": self.list_artifacts(),
            "errors": errors,
            "warnings": warnings,
        }
