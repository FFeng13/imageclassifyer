# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Setup (requires uv)
uv venv --python 3.12 .venv && uv pip install -r requirements.txt

# Run classification
./classify.sh /path/to/photos                              # defaults
./classify.sh /path/to/photos -c "男生,女生,风景"           # custom categories (comma-separated)
./classify.sh /path/to/photos -c ./categories_config.json   # JSON config file

# Key flags
#   -b N        batch-size (default 64)
#   -w N        DataLoader workers (default 4)
#   -t 0.20     confidence threshold
#   -k 3        top-k predictions
#   --device auto|mps|cuda|cpu
#   --no-face-cluster   disable face clustering
#   --face-threshold 0.40  cosine distance threshold for clustering

# Generate synthetic test images (for verification)
uv run .venv/bin/python generate_test_images.py
```

## Architecture

Single-file Python tool (`imageclassifyer.py`, ~1478 lines) with two ML pipelines orchestrated by `main()`:

**Scene Classification (Chinese-CLIP)**
- `FastImageClassifier` loads ViT-B-16 model (cached at `~/.cache/chinese_clip/`, ~753 MB).
- `setup_categories()` precomputes normalized text embeddings at startup — classification is a single matrix dot-product per batch, no per-image text encoding.
- FP16 half-precision enabled automatically on MPS/CUDA. Multi-threaded `DataLoader` with `safe_collate_fn` silently drops corrupt images.
- Category prompts are either built-in (`DEFAULT_CATEGORY_PROMPTS`), simple (`PEOPLE_SCENERY_PROMPTS`), or user-provided via `-c` (comma list or JSON path).

**Face Detection & Clustering (FaceNet)**
- `FaceClusterManager` wraps MTCNN (CPU only — MPS tensor interpolation bug) and InceptionResnetV1 (512-dim embeddings, same device as CLIP).
- Run as a second pass after scene classification. Detected faces are aggregated across all images, then clustered with `AgglomerativeClustering` (cosine distance, average linkage).
- Cluster frequency by unique photo count drives numbering: `Person_001`, `Person_002`, ...
- Embeddings are L2-normalized before clustering.

**Output Generation**
- `ReportGenerator` produces CSV, JSON, and self-contained dark-themed HTML gallery (category filter, search, file::// image references).
- `PersonReportGenerator` produces person-summary CSV, photo-person mapping CSV, JSON manifest, and an Apple-Photos-style HTML gallery with in-page rename + export.
- All outputs are timestamped and written next to the input directory.

**Key files**
- `imageclassifyer.py` — entire application, no submodules
- `classify.sh` — venv-aware launcher (`.venv/bin/python`, exits if missing)
- `categories_config.json` — category name → prompt list mapping
- `generate_test_images.py` — synthetic test images (landscape, document, city, food)
- `test_images/` — sample images and previous run outputs (gitignored)

## Hardware Notes

- Apple Silicon MPS is the primary target. FP16 + MPS gives 150–300+ FPS.
- CUDA fallback exists but is secondary. MTCNN must stay on CPU (MPS resize bug).
- `pillow-heif` (optional) enables HEIC/HEIF from iPhones.

## Testing

No test framework configured. When adding tests, use `pytest` inside `.venv`. For fast CI, mock the CLIP model and test `parse_custom_categories`, `scan_images`, and report generators without downloading weights.
