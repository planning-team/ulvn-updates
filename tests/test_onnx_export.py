from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.export_vpr_onnx import _load_pytorch_encoder, export_vpr_onnx
from ulvn_core.topograph import TopographMetadata
from ulvn_core.vpr_runtime import OnnxVPRRuntime

TEST_SEQ_DIR = Path(
    "/vol1/personal/timur_akht/sequences/SEBRA_Cohort_2026_12_01/2026_12_01__simplesim-azure__tennis-gate__1"
)


def test_vpr_runtime_has_no_torch_import() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import ulvn_core.vpr_runtime; assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_validate_against_topograph_mismatch(tmp_path: Path) -> None:
    onnx_path = tmp_path / "dummy.onnx"
    # Build a tiny identity ONNX model for unit testing runtime validation
    import onnx
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 2, 2])
    y = helper.make_tensor_value_info("descriptor", TensorProto.FLOAT, [1, 12])
    flat = helper.make_node("Flatten", ["image"], ["descriptor"], axis=1)
    graph = helper.make_graph([flat], "tiny", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, str(onnx_path))

    Path(f"{onnx_path}.json").write_text(
        json.dumps(
            {
                "arch": "megaloc",
                "logical_img_size": [2, 2],
                "model_input_size": [2, 2],
                "output_dim": 12,
            }
        ),
        encoding="utf-8",
    )

    rt = OnnxVPRRuntime(onnx_path, backend="cpu", trt_cache_dir=tmp_path / "trt")
    good_meta = TopographMetadata(
        node_count=1, descriptor_dim=12, vpr_arch="megaloc", vpr_img_size=[2, 2]
    )
    rt.validate_against_topograph(good_meta)

    bad_dim = TopographMetadata(
        node_count=1, descriptor_dim=512, vpr_arch="megaloc", vpr_img_size=[2, 2]
    )
    with pytest.raises(ValueError, match="Descriptor dim mismatch"):
        rt.validate_against_topograph(bad_dim)

    bad_arch = TopographMetadata(
        node_count=1, descriptor_dim=12, vpr_arch="resnet18", vpr_img_size=[2, 2]
    )
    with pytest.raises(ValueError, match="VPR arch mismatch"):
        rt.validate_against_topograph(bad_arch)


@pytest.mark.skipif(not TEST_SEQ_DIR.is_dir(), reason="Real test sequence directory not present")
def test_megaloc_onnx_export_and_trt_accuracy(tmp_path: Path) -> None:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required for TensorRT verification")

    frames = sorted(TEST_SEQ_DIR.glob("*.jpg"))[:5]
    assert len(frames) == 5

    onnx_path = Path("models/megaloc_320x320.onnx").resolve()
    trt_cache = Path("cache/trt").resolve()

    export_vpr_onnx(
        arch="megaloc",
        img_size=(320, 320),
        output_path=onnx_path,
        opset=17,
        static_batch=True,
        verify_images=None,
        verify_trt=False,
    )
    assert onnx_path.is_file()
    sidecar = json.loads(Path(f"{onnx_path}.json").read_text(encoding="utf-8"))
    assert sidecar["logical_img_size"] == [320, 320]
    assert sidecar["model_input_size"] == [322, 322]
    assert sidecar["output_dim"] == 8448

    raw_model, _ = _load_pytorch_encoder("megaloc", h_eff=322, w_eff=322)
    raw_model = raw_model.cuda().eval()

    pil_imgs = [Image.open(p).convert("RGB") for p in frames]
    mean_t = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    pt_vecs = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for im in pil_imgs:
            resized = im.resize((320, 320), Image.Resampling.BILINEAR)
            arr = torch.from_numpy(np.asarray(resized, dtype=np.float32) / 255.0).cuda()
            x = (arr.permute(2, 0, 1).unsqueeze(0) - mean_t) / std_t
            vec = raw_model(x)[0].cpu().numpy().astype(np.float32)
            vec /= max(float(np.linalg.norm(vec)), 1e-12)
            pt_vecs.append(vec)
    torch.cuda.synchronize()
    pt_ms = (time.perf_counter() - t0) * 1000.0 / len(pil_imgs)

    rt_cuda = OnnxVPRRuntime(onnx_path, backend="cuda", trt_cache_dir=trt_cache, warmup=True)
    t0 = time.perf_counter()
    cuda_vecs = [rt_cuda.encode(im) for im in pil_imgs]
    cuda_ms = (time.perf_counter() - t0) * 1000.0 / len(pil_imgs)

    rt_trt_fp32 = OnnxVPRRuntime(
        onnx_path, backend="tensorrt", fp16=False, trt_cache_dir=trt_cache, warmup=True
    )
    assert rt_trt_fp32.active_provider == "TensorrtExecutionProvider"
    t0 = time.perf_counter()
    trt_fp32_vecs = [rt_trt_fp32.encode(im) for im in pil_imgs]
    trt_fp32_ms = (time.perf_counter() - t0) * 1000.0 / len(pil_imgs)

    rt_trt_fp16 = OnnxVPRRuntime(
        onnx_path, backend="tensorrt", fp16=True, trt_cache_dir=trt_cache, warmup=True
    )
    assert rt_trt_fp16.active_provider == "TensorrtExecutionProvider"
    t0 = time.perf_counter()
    trt_fp16_vecs = [rt_trt_fp16.encode(im) for im in pil_imgs]
    trt_fp16_ms = (time.perf_counter() - t0) * 1000.0 / len(pil_imgs)

    cuda_sims = [float(np.dot(a, b)) for a, b in zip(pt_vecs, cuda_vecs)]
    trt_fp32_sims = [float(np.dot(a, b)) for a, b in zip(pt_vecs, trt_fp32_vecs)]
    trt_fp16_sims = [float(np.dot(a, b)) for a, b in zip(pt_vecs, trt_fp16_vecs)]
    print(
        f"\n[Benchmark] PyTorch={pt_ms:.2f}ms | CUDA ORT={cuda_ms:.2f}ms | "
        f"TRT FP32={trt_fp32_ms:.2f}ms | TRT FP16={trt_fp16_ms:.2f}ms"
    )
    print(
        f"[Accuracy] min_cos_cuda_fp32={min(cuda_sims):.6f} | "
        f"min_cos_trt_fp32={min(trt_fp32_sims):.6f} | min_cos_trt_fp16={min(trt_fp16_sims):.6f}"
    )

    assert min(cuda_sims) >= 0.9999
    assert min(trt_fp32_sims) >= 0.9999
    assert min(trt_fp16_sims) >= 0.97
    engines = list(trt_cache.glob("*.engine"))
    assert len(engines) >= 1, f"Expected cached .engine files in {trt_cache}"
