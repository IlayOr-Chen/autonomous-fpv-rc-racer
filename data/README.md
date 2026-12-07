# Local FPV Test Videos (`data/`)

This directory holds local recorded First-Person View (FPV) videos from the mini WiFi RC car for offline vision development, tuning, and automated benchmarking.

## Repository Hygiene Policy

Large video files (`*.mp4`, `*.avi`, `*.mov`, `*.mkv`) inside `data/` are **explicitly ignored by `.gitignore`** so heavy binary media is never pushed to GitHub. Only this `README.md` is version-controlled.

## How to Add Local Test Videos

1. Copy your recorded RC car FPV clips (for example, `4.mp4`, `5.mp4`, `6.mp4`, `7.mp4`, `8.mp4`) directly into this `data/` folder:
   ```text
   data/
   ├── README.md
   ├── 4.mp4
   ├── 5.mp4
   └── ...
   ```
2. **In the GUI Dashboard**: Select source **`Video File (data/)`** and choose any video from the dropdown. Use Play, Pause, Loop, Step-Frame, and Replay to inspect live lane tracking and steering/speed predictions.
3. **Headless Evaluation**: Run the verification script across all videos in `data/`:
   ```bash
   python scripts/evaluate_video.py
   ```
   Diagnostic overlay frames and per-video metrics (detection rate %, steering stability, FPS) are written to `tmp_debug/` (also gitignored).
