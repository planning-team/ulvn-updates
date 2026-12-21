from __future__ import annotations

import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from ulvn_mapping.ingest import ingest_inputs


def _save_img(path: Path, color: tuple[int, int, int] = (10, 20, 30)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 24), color=color).save(path)
    return path


def test_ingest_directory_preserves_relative_posix_names(tmp_path: Path) -> None:
    src_dir = tmp_path / "imgs"
    _save_img(src_dir / "cam0" / "000000.jpg", (255, 0, 0))
    _save_img(src_dir / "cam0" / "000001.png", (0, 255, 0))
    (src_dir / "notes.txt").write_text("ignore me")

    res = ingest_inputs(src_dir, tmp_path / "stage")
    names = sorted(res.canonical_names_by_path.values())
    assert names == ["cam0/000000.jpg", "cam0/000001.png"]
    assert res.source_metadata["input_type"] == "directory"


def test_ingest_multiple_images_disambiguates_duplicates(tmp_path: Path) -> None:
    a = _save_img(tmp_path / "a" / "frame.jpg", (1, 2, 3))
    b = _save_img(tmp_path / "b" / "frame.jpg", (4, 5, 6))
    res = ingest_inputs([a, b], tmp_path / "stage")
    names = sorted(res.canonical_names_by_path.values())
    assert len(names) == 2
    assert "frame.jpg" in names
    assert "frame_1.jpg" in names


def test_ingest_zip_filters_macosx_and_blocks_zip_slip(tmp_path: Path) -> None:
    good_zip = tmp_path / "good.zip"
    img1 = _save_img(tmp_path / "raw" / "sub" / "001.jpg", (100, 100, 100))
    junk = _save_img(tmp_path / "raw" / "__MACOSX" / "._001.jpg", (0, 0, 0))
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.write(img1, arcname="sub/001.jpg")
        zf.write(junk, arcname="__MACOSX/._001.jpg")
        zf.writestr("sub/readme.txt", "skip")

    res = ingest_inputs(good_zip, tmp_path / "stage_good")
    assert list(res.canonical_names_by_path.values()) == ["sub/001.jpg"]

    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../evil.jpg", b"bad")

    with pytest.raises(ValueError, match="Unsafe"):
        ingest_inputs(bad_zip, tmp_path / "stage_bad")


def test_ingest_tar_gz_and_blocks_traversal(tmp_path: Path) -> None:
    good_tar = tmp_path / "good.tar.gz"
    img1 = _save_img(tmp_path / "t" / "a.webp", (50, 60, 70))
    with tarfile.open(good_tar, "w:gz") as tf:
        tf.add(img1, arcname="nested/a.webp")

    res = ingest_inputs(good_tar, tmp_path / "stage_tar")
    assert list(res.canonical_names_by_path.values()) == ["nested/a.webp"]

    bad_tar = tmp_path / "bad.tar"
    with tarfile.open(bad_tar, "w") as tf:
        info = tarfile.TarInfo(name="../../evil.jpg")
        info.size = 3
        import io
        tf.addfile(info, io.BytesIO(b"abc"))

    with pytest.raises(ValueError, match="Unsafe"):
        ingest_inputs(bad_tar, tmp_path / "stage_bad_tar")


def test_ingest_mp4_video_ffmpeg_and_cv2(tmp_path: Path) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        pytest.skip("ffmpeg not installed")

    video_path = tmp_path / "clip.mp4"
    # Generate a 2-second 10fps synthetic test video (20 frames)
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=64x64:r=10:d=2",
            "-pix_fmt",
            "yuv420p",
            str(video_path),
        ],
        check=True,
    )

    res_ffmpeg = ingest_inputs(
        video_path,
        tmp_path / "stage_ffmpeg",
        video_fps=2.0,
        video_max_frames=3,
        prefer_ffmpeg=True,
    )
    assert res_ffmpeg.source_metadata["extractor"] == "ffmpeg"
    assert len(res_ffmpeg.canonical_names_by_path) == 3

    res_cv2 = ingest_inputs(
        video_path,
        tmp_path / "stage_cv2",
        video_fps=2.0,
        video_max_frames=3,
        prefer_ffmpeg=False,
    )
    assert res_cv2.source_metadata["extractor"] == "cv2"
    assert len(res_cv2.canonical_names_by_path) == 3
