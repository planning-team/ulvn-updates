# Mapping Pipeline Performance & Hang Report

Static analysis of `scripts/run_mapping_pipeline.py` and the underlying `RAVEL/scripts/` pipeline (`encode_images.py`, `build_index.py`, `analyze_parameters.py`, `build_matrix.py`).

## 1. GPU Usage & Silent CPU Fallback

- **`encode_images.py`** defaults to `--device auto` (`cuda` if available, else `cpu`) and logs the selected device.
- **`build_matrix.py` / `analyze_parameters.py`** do not accept `--device` from `run_mapping_pipeline.py`; `analyze_parameters.py` hardcodes `torch.device("cuda" if torch.cuda.is_available() else "cpu")` without logging which device it picked.
- **`environment.yml` / `requirements-ravel.txt`** do not pin a CUDA PyTorch build (`pytorch-cuda`), so installing from `environment.yml` often installs CPU-only PyTorch and causes silent CPU execution.
- **FAISS (`faiss-cpu`) and OpenCV RANSAC (`cv2.findFundamentalMat`)** always run on CPU.

## 2. Why the Adjacency Matrix Stage Hangs

1. **10-thread `ThreadPoolExecutor` over shared PyTorch + OpenCV + FAISS (`--num-threads 10`):**
   - Both `analyze_parameters.py` (Step 1) and `build_matrix.py` (Step 2) call a single shared `SuperPoint` + `LightGlue` model and OpenCV from 10 concurrent threads.
   - **On CPU:** Mixing FAISS OpenMP with 10 Python threads each invoking PyTorch/OpenCV internal thread pools causes severe thread oversubscription and OpenMP/futex deadlocks.
   - **On GPU:** Concurrent calls to one PyTorch module on the default CUDA stream are not cuDNN-safe, serialize on the GIL/stream, and spike VRAM (~10×). Both match functions also wrap errors in `except Exception: return 0`, silently swallowing OOMs or runtime failures.
2. **Coarse outer-loop progress bar (`build_matrix.py`):**
   - `tqdm` only ticks once per outer `i` after all `j > i` futures finish. Iteration `i = 0` has the largest number of pairs, so the bar stays at `0%` for the longest stretch.

## 3. General Performance Bottlenecks

1. **No SuperPoint feature caching (`analyze_parameters.py`):** `get_general_match_count(i, j)` reloads both images from disk and runs `SuperPoint.extract()` on both images for every candidate pair `(i, j)` instead of once per image ($O(N^2)$ extractions instead of $N$).
2. **Forced 1024px resize (`RAVEL/scripts/lightglue/superpoint.py`):** `SuperPoint.preprocess_conf` sets `"resize": 1024`, upscaling even downsampled frames.
3. **Heavy LightGlue configuration (`analyze_parameters.py`):** `max_num_keypoints=2048`, `depth_confidence=-1` (disables early layer exit so all 9 layers always run), `mp=False` (no FP16 autocast), batch size 1. (Note: `--lightglue-weights indoor` is also ignored when `features="superpoint"`.)
4. **Outlier-sensitive VPR radius (`analyze_parameters.py`):** `vpr_dist_thresh = max(rank_1_vpr_dists)` with 2-cluster K-Means can expand to nearly all images if a single distant false positive enters cluster 1.

## 4. Default Pipeline Bug (`--index-type hnsw`)

- `run_mapping_pipeline.py` defaults to `--index-type hnsw`, while `build_matrix.py` calls `index.range_search(...)`.
- FAISS `IndexHNSWFlat` does **not** implement `range_search` (and `analyze_parameters.py` notes the index must be `IndexFlatL2` or `IndexFlatIP`). Passing `--index-type flat` avoids `range_search` failing for every node.

## 5. Recommended Workarounds & Next Steps

- **Install CUDA-enabled PyTorch** in the `ulvn` conda environment and verify `torch.cuda.is_available() == True`.
- **Run with safer CLI flags:**
  ```bash
  python3 scripts/run_mapping_pipeline.py \
    --img-dir "cohort_2026_24_10_1_front_frames_downsampled/" \
    --lightglue-weights "indoor" \
    --num-threads 1 \
    --index-type flat
  ```
- **Optional code optimizations:** Cache SuperPoint features once per image, remove `ThreadPoolExecutor` around GPU inference, re-enable LightGlue early stopping (`depth_confidence=0.95`) + mixed precision (`mp=True`), and avoid upscaling small images to `1024px`.
