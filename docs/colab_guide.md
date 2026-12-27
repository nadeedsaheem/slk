# Google Colab Execution Guide — SLK MatchVision

SLK MatchVision is designed to keep heavy video processing, AI inference, and future model training on **Google Colab** while keeping local Windows development lightweight.

## 1. Recommended Google Drive Layout

Create this folder structure in your Google Drive (`MyDrive`):

```text
MyDrive/
└── SLK_MatchVision/
    ├── videos/              # Place raw MP4 match clips here (never commit to GitHub)
    ├── datasets/            # Future labelled datasets
    ├── models/              # Future model weights (.pt, .onnx)
    ├── outputs/
    │   └── inspection/      # Generated reports, extracted frames, contact sheets
    └── logs/                # Persistent run logs
```

## 2. Launching Milestone 1 in Colab

1. Open Google Colab (`https://colab.research.google.com`).
2. Upload or open `notebooks/01_video_inspection.ipynb` from your GitHub repository.
3. Run the cells in order:
   - Mount Google Drive (`drive.mount('/content/drive')`).
   - Clone your repository (or pull the latest commit).
   - Install lightweight Milestone 0/1 dependencies (`pip install -e .`).
   - Point `VIDEO_PATH` to your clip in Google Drive (e.g., `/content/drive/MyDrive/SLK_MatchVision/videos/match_clip.mp4`).
   - Execute `scripts/inspect_video.py --config configs/colab.yaml --video <VIDEO_PATH>`.
4. Inspect the generated outputs saved directly to Google Drive:
   - `inspection_report.json`
   - `contact_sheet.jpg`
   - `frames/` (if `save_frames: true`)

## 3. Notes on Hardware Runtime

- **Milestone 1 (Video Ingestion & Inspection)**: CPU runtime is sufficient (no GPU required). OpenCV decodes frames using CPU.
- **Future Milestones (Detection, Tracking, Classification)**: Switch runtime to **GPU (T4 / L4 / A100)** via *Runtime → Change runtime type*.

## 4. Handling Large Videos Safely

- Do **not** upload videos into the GitHub repository.
- Keep `scan_all_frames: true` in `configs/colab.yaml` for full decode verification of 5-minute clips on Colab.
- If a full 90-minute broadcast match is inspected later, switch `scan_all_frames: false` or use `interval` sampling for faster initial triage.
- Copy very large videos from Drive to `/content/` inside Colab only when I/O speed becomes a bottleneck.

## 5. Installing Future ML Stack (Do Not Run for Milestone 1)

When later milestones begin, install the optional ML extras inside Colab:

```bash
pip install -e ".[ml]"
```

> **Licensing note:** Ultralytics YOLO is subject to AGPL-3.0 / Enterprise licensing. Confirm licence compliance before deploying commercially.
