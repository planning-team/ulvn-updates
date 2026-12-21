"""Input ingestion for ULVN mapping: image dirs, file lists, `.mp4` videos, and archives."""

from __future__ import annotations

import os
import posixpath
import shutil
import subprocess
import tarfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Sequence, Union

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")
VIDEO_EXTENSIONS = {".mp4"}


@dataclass(frozen=True)
class IngestResult:
    """Result of normalizing user inputs into a flat/nested staging image directory."""

    staging_img_dir: Path
    source_metadata: Dict[str, Any] = field(default_factory=dict)
    canonical_names_by_path: Dict[str, str] = field(default_factory=dict)


def is_image_filename(name: str) -> bool:
    return Path(name).suffix.lower() in IMAGE_EXTENSIONS


def is_archive_path(path: Path) -> bool:
    lower = path.name.lower()
    return any(lower.endswith(sfx) for sfx in ARCHIVE_SUFFIXES)


def is_video_path(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTENSIONS


def _is_junk_member(member_name: str) -> bool:
    parts = PurePosixPath(member_name.replace("\\", "/")).parts
    if not parts:
        return True
    if "__MACOSX" in parts:
        return True
    if any(p.startswith("._") for p in parts):
        return True
    return False


def _validate_safe_rel_posix(member_name: str) -> PurePosixPath:
    """Validate archive member path against Zip-Slip / path traversal."""

    raw = member_name.replace("\\", "/")
    if raw.startswith("/") or (len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha()):
        raise ValueError(f"Unsafe absolute path in archive: {member_name!r}")
    norm = posixpath.normpath(raw)
    if norm in ("", ".") or norm == ".." or norm.startswith("../"):
        raise ValueError(f"Unsafe path traversal in archive: {member_name!r}")
    return PurePosixPath(norm)


def _extract_video_ffmpeg(
    video_path: Path,
    out_dir: Path,
    video_fps: float,
    video_frame_step: int,
    video_max_frames: int,
) -> List[Path]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found")

    if video_fps > 0:
        vf = f"fps={video_fps}"
    else:
        step = max(1, int(video_frame_step))
        vf = f"select='not(mod(n\\,{step}))'"

    pattern = str(out_dir / "frame_%06d.jpg")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        vf,
    ]
    if video_fps <= 0:
        cmd.extend(["-vsync", "vfr"])
    cmd.extend(["-q:v", "2"])
    if video_max_frames > 0:
        cmd.extend(["-frames:v", str(int(video_max_frames))])
    cmd.extend(["-start_number", "0", pattern])

    subprocess.run(cmd, check=True)
    return sorted(out_dir.glob("frame_*.jpg"))


def _extract_video_cv2(
    video_path: Path,
    out_dir: Path,
    video_fps: float,
    video_frame_step: int,
    video_max_frames: int,
) -> List[Path]:
    import cv2  # lazy import so core tests don't require cv2 unless needed

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {video_path}")

    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if video_fps > 0 and native_fps > 0:
            step = max(1, int(round(native_fps / video_fps)))
        else:
            step = max(1, int(video_frame_step))

        extracted: List[Path] = []
        frame_idx = 0
        saved_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step == 0:
                out_file = out_dir / f"frame_{saved_idx:06d}.jpg"
                cv2.imwrite(str(out_file), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                extracted.append(out_file)
                saved_idx += 1
                if video_max_frames > 0 and saved_idx >= video_max_frames:
                    break
            frame_idx += 1
        return extracted
    finally:
        cap.release()


def _extract_video_frames(
    video_path: Path,
    out_dir: Path,
    video_fps: float = 1.0,
    video_frame_step: int = 1,
    video_max_frames: int = 0,
    prefer_ffmpeg: bool = True,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    method = "ffmpeg"
    if prefer_ffmpeg and shutil.which("ffmpeg"):
        try:
            frames = _extract_video_ffmpeg(
                video_path, out_dir, video_fps, video_frame_step, video_max_frames
            )
        except Exception:
            for leftover in out_dir.glob("frame_*.jpg"):
                leftover.unlink(missing_ok=True)
            method = "cv2"
            frames = _extract_video_cv2(
                video_path, out_dir, video_fps, video_frame_step, video_max_frames
            )
    else:
        method = "cv2"
        frames = _extract_video_cv2(
            video_path, out_dir, video_fps, video_frame_step, video_max_frames
        )

    if not frames:
        raise ValueError(f"No frames extracted from video: {video_path}")
    return {
        "input_type": "video",
        "video_file": video_path.name,
        "video_fps": video_fps,
        "video_frame_step": video_frame_step,
        "video_max_frames": video_max_frames,
        "extractor": method,
        "frame_count": len(frames),
    }


def _extract_zip(archive_path: Path, out_dir: Path) -> List[Path]:
    extracted: List[Path] = []
    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir() or _is_junk_member(info.filename):
                continue
            rel = _validate_safe_rel_posix(info.filename)
            if not is_image_filename(rel.name):
                continue
            dest = (out_dir / Path(*rel.parts)).resolve()
            if not str(dest).startswith(str(out_dir.resolve())):
                raise ValueError(f"Unsafe archive destination: {info.filename!r}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(dest)
    return extracted


def _extract_tar(archive_path: Path, out_dir: Path) -> List[Path]:
    extracted: List[Path] = []
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            if member.isdir() or _is_junk_member(member.name):
                continue
            if member.issym() or member.islnk():
                raise ValueError(f"Unsafe symlink/hardlink in archive: {member.name!r}")
            rel = _validate_safe_rel_posix(member.name)
            if not is_image_filename(rel.name):
                continue
            dest = (out_dir / Path(*rel.parts)).resolve()
            if not str(dest).startswith(str(out_dir.resolve())):
                raise ValueError(f"Unsafe archive destination: {member.name!r}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(dest)
    return extracted


def _collect_staged_names(staging_dir: Path) -> Dict[str, str]:
    root = staging_dir.resolve()
    mapping: Dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and is_image_filename(p.name):
            mapping[str(p)] = p.relative_to(root).as_posix()
    return mapping


def ingest_inputs(
    inputs: Union[str, Path, Sequence[Union[str, Path]]],
    staging_dir: Union[str, Path],
    *,
    video_fps: float = 1.0,
    video_frame_step: int = 1,
    video_max_frames: int = 0,
    prefer_ffmpeg: bool = True,
    copy_dir_images: bool = False,
) -> IngestResult:
    """Normalize directory, multi-image list, `.mp4` video, or archive into a staging dir."""

    if isinstance(inputs, (str, Path)):
        input_paths = [Path(inputs)]
    else:
        input_paths = [Path(p) for p in inputs]

    if not input_paths:
        raise ValueError("No inputs provided to ingest_inputs()")

    for p in input_paths:
        if not p.exists():
            raise FileNotFoundError(f"Input path does not exist: {p}")

    stage = Path(staging_dir).resolve()
    stage.mkdir(parents=True, exist_ok=True)

    if len(input_paths) == 1:
        single = input_paths[0]
        if single.is_dir():
            if copy_dir_images:
                for src in sorted(single.rglob("*")):
                    if src.is_file() and is_image_filename(src.name):
                        rel = src.relative_to(single)
                        dest = stage / rel
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src, dest)
                target_dir = stage
            else:
                target_dir = single.resolve()

            names = _collect_staged_names(target_dir)
            if not names:
                raise ValueError(f"No valid images found in directory: {single}")
            return IngestResult(
                staging_img_dir=target_dir,
                source_metadata={"input_type": "directory", "source": str(single), "image_count": len(names)},
                canonical_names_by_path=names,
            )

        if is_video_path(single):
            meta = _extract_video_frames(
                single,
                stage,
                video_fps=video_fps,
                video_frame_step=video_frame_step,
                video_max_frames=video_max_frames,
                prefer_ffmpeg=prefer_ffmpeg,
            )
            names = _collect_staged_names(stage)
            return IngestResult(
                staging_img_dir=stage,
                source_metadata=meta,
                canonical_names_by_path=names,
            )

        if is_archive_path(single):
            if single.name.lower().endswith(".zip"):
                _extract_zip(single, stage)
            else:
                _extract_tar(single, stage)
            names = _collect_staged_names(stage)
            if not names:
                raise ValueError(f"No valid images found in archive: {single}")
            return IngestResult(
                staging_img_dir=stage,
                source_metadata={
                    "input_type": "archive",
                    "archive_file": single.name,
                    "image_count": len(names),
                },
                canonical_names_by_path=names,
            )

    # Multiple files (or single image file)
    copied = 0
    for src in input_paths:
        if src.is_dir():
            raise ValueError(f"Cannot mix directories with multiple file inputs: {src}")
        if not is_image_filename(src.name):
            raise ValueError(f"Unsupported input file type: {src}")
        dest = stage / src.name
        if dest.exists():
            # Disambiguate duplicate filenames from multi-file uploads
            stem = src.stem
            suffix = src.suffix
            idx = 1
            while (stage / f"{stem}_{idx}{suffix}").exists():
                idx += 1
            dest = stage / f"{stem}_{idx}{suffix}"
        shutil.copy2(src, dest)
        copied += 1

    names = _collect_staged_names(stage)
    if not names:
        raise ValueError("No valid images staged from file inputs")
    return IngestResult(
        staging_img_dir=stage,
        source_metadata={"input_type": "images", "image_count": copied},
        canonical_names_by_path=names,
    )
