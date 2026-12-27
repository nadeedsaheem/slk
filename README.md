# SLK MatchVision

**SLK MatchVision** is a modular, production-oriented computer vision research prototype for broadcast football match intelligence.

> **Current Scope:** Milestone 0 (Repository Foundation) and Milestone 1 (Video Ingestion, Sampling, Quality Inspection & Contact Sheet Generation).  
> Detection (YOLO), multi-object tracking (ByteTrack / BoT-SORT), team classification, and analytics are planned for later milestones and are intentionally **not** implemented yet.

---

## Architecture Overview

```text
slk-matchvision/
├── configs/
│   ├── default.yaml               # Local/default configuration
│   └── colab.yaml                 # Google Colab + Google Drive configuration
├── docs/
│   └── colab_guide.md             # Google Colab workflow guide
├── notebooks/
│   └── 01_video_inspection.ipynb  # Thin Colab launcher notebook
├── scripts/
│   └── inspect_video.py           # CLI entrypoint for video inspection
├── src/matchvision/
│   ├── config.py                  # YAML config loader and validation
│   ├── cli.py                     # Console script entrypoint (`matchvision-inspect`)
│   ├── utils/
│   │   └── logging_config.py      # Structured logging setup
│   ├── ingestion/                 # Milestone 1: reader, extractor, models, inspector
│   ├── visualization/             # Milestone 1: contact sheet generator
│   ├── preprocessing/             # Planned milestone stub
│   ├── detection/                 # Planned milestone stub (YOLO)
│   ├── tracking/                  # Planned milestone stub (ByteTrack / BoT-SORT)
│   ├── classification/            # Planned milestone stub (team/role classification)
│   └── evaluation/                # Planned milestone stub (metrics & benchmarks)
├── tests/                         # Unit tests using synthetic temp MP4 fixtures
├── data/                          # Git-ignored local data (raw / interim / outputs)
└── models/                        # Git-ignored model weights
```

---

## Design Principles

- **Lightweight local footprint:** Default dependencies use `opencv-python-headless`, `numpy`, and `PyYAML`. Heavy GPU libraries (`torch`, `ultralytics`, `supervision`, `pandas`, `scikit-learn`) are isolated in the optional `[ml]` extra for future Google Colab milestones.
- **Configuration over hardcoding:** Sampling modes, quality check thresholds, contact sheet layout, and output paths live in YAML config files (`configs/default.yaml`, `configs/colab.yaml`).
- **Corrupted vs. suspicious frames:** Actual decode/integrity failures (`corrupted_frames` / `failed_frames`) are tracked separately from low-information frames (`suspicious_frames`, e.g., dark fades or solid broadcast slates). Low-variance frames are never automatically labelled as corrupted.
- **Git hygiene:** Raw videos, extracted frames, datasets, logs, and model weights are excluded via `.gitignore`.

---

## Windows Local Setup

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Upgrade pip and install the package with dev/test tools
python -m pip install --upgrade pip
pip install -e ".[dev]"

# (Alternative without editable install)
# pip install -r requirements.txt
```

---

## Running Unit Tests

```powershell
pytest
```

Optional lint check (if `ruff` is installed):

```powershell
ruff check src tests scripts
```

---

## Running Video Inspection Locally

No videos are processed automatically. When you want to inspect a clip manually:

```powershell
python scripts/inspect_video.py `
  --config configs/default.yaml `
  --video "data/raw/your_match_clip.mp4" `
  --output-dir "data/outputs/inspection/my_clip"
```

### Common CLI Overrides

| Flag | Description |
| :--- | :--- |
| `--config` | Path to YAML config (default: `configs/default.yaml`) |
| `--video` | Path to input MP4 file (required) |
| `--output-dir` | Override output directory from config |
| `--strategy` | Override sampling strategy: `interval`, `uniform_count`, or `timestamps` |
| `--num-frames` | Number of frames for `uniform_count` strategy |
| `--interval` | Step size in frames for `interval` strategy |
| `--scan-all` | Force full decode check of every frame in the video |
| `--no-save-frames` | Skip writing individual frame image files |
| `--no-contact-sheet` | Skip generating the contact sheet image |

### Outputs Produced

Inside the output directory:
- `inspection_report.json` — Video metadata, processing duration, sampling details, decoded/failed/suspicious frame counts and records, and output file paths.
- `contact_sheet.jpg` — Grid overview of sampled frames with frame index and timestamp overlays.
- `frames/` — Extracted sample images (when `save_frames: true`).

---

## Google Colab Execution

See [docs/colab_guide.md](docs/colab_guide.md) and open `notebooks/01_video_inspection.ipynb` in Google Colab to run full inspections on videos stored in Google Drive.

---

## Licensing Note (Future Milestones)

- **Ultralytics YOLO** is distributed under **AGPL-3.0** (or a commercial Enterprise licence). Licence compatibility must be reviewed before any commercial deployment or distribution.
