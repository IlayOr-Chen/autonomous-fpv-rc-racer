# Training, Calibration & Benchmark Methodology (`docs/BENCHMARK.md`)

**Project**: Autonomous FPV RC Racer — Ex4: *The Amazing Race*  
**Course**: Introduction to Software Engineering, Ariel University  
**Version**: 1.0 (Updated with measured results in Milestones 3, 5 & 8)  
**Authors**: Ilay & Roie  

---

## 1. Parameter Tuning & Calibration Mechanism

Because the autonomous stack relies on deterministic, explainable classical computer vision paired with closed-loop PID + curvature feedforward control (rather than an opaque black-box neural network that overfits to one floor color), "training" takes the form of **structured multi-stage parameter calibration** persisted in `config/default_profile.json`.

### Stage 1 — Vision Horizon & Contrast Calibration (Real FPV Videos)
1. **Horizon ROI (`roi_top_ratio`)**: Sweep from `0.45` to `0.58` on real RC car videos (`data/*.mp4`) so the upper boundary sits just below classroom clutter (desks, shoes, overhead glare) while retaining sufficient lookahead distance for upcoming hairpins.
2. **Adaptive Contrast (`adaptive_block_size`, `adaptive_c_offset`)**: Tune local thresholding window and offset across both light-mat and dark-mat frames until solid lane edges and dashed center segments stay cleanly separated without picking up floor texture noise.
3. **Bottom-Up Corridor Margin**: Validate that the active corridor locks onto the current lane and rejects parallel adjacent loops in the upper ROI.

### Stage 2 — Closed-Loop Steering & Adaptive Speed Calibration (FPV Simulator)
1. **Ziegler-Nichols / Step-Response PID Tuning (`pid_kp`, `pid_ki`, `pid_kd`)**:
   - Start with `Ki = 0, Kd = 0`; raise `Kp` until the simulated car tracks straightaways cleanly without oscillation.
   - Add `Kd` to damp steering overshoot on curve exits.
   - Add small `Ki` (with anti-windup clamping) to remove steady-state drift on long sweeping arcs.
2. **Curvature Feedforward (`curvature_ff_gain`)**:
   - Use segment-by-segment `dx/dy` slope curvature to pre-steer proactively as a 90° corner or U-turn hairpin enters the upper strips, reducing peak Cross-Track Error (CTE).
3. **Speed-Curvature Envelope (`max_straight_speed_pct`, `min_curve_speed_pct`)**:
   - Maximize straightaway velocity while keeping `off_track_violations == 0` through the sharpest hairpin across all 3 track color themes.

### Stage 3 — Live Hardware Fine-Tuning (GUI Sliders)
- Fine-tune `max_straight_speed_pct`, `min_curve_speed_pct`, and `roi_top_ratio` live via the Mission Control sidebar sliders to match real RC battery voltage and floor grip, then save via `ProfileManager`.

---

## 2. Quantitative Benchmark Metrics

| Metric | Definition | Target |
| :--- | :--- | :--- |
| **Throughput (FPS)** | Frames processed per second (Vision + Control). | `>= 30 FPS` |
| **Latency (ms)** | Mean end-to-end per-frame processing duration. | `<= 33 ms` |
| **Detection Rate (%)** | Percentage of frames with confident lane lock. | `>= 95%` |
| **Steering Stability (Delta %)** | Mean frame-to-frame absolute change in `wheel %`. | Smooth, jitter-free (`<= 4.5%`) |
| **Mean Cross-Track Error (m)** | Average lateral offset from simulated track centerline. | `<= 0.15 m` |
| **Lap Time (s)** | Seconds per full closed-circuit autonomous lap. | `< 60 s` (maximize laps/min) |
| **Laps Per Minute** | Completed valid laps within the 60-second race window. | `>= 1` (target `>= 2`) |
| **Off-Track Violations** | Count of frames where car leaves drivable lane width. | `0` |

---

## 3. Simulation Benchmark Results (Multi-Theme Color-Agnostic Proof)

*(Measured via `python scripts/verify_sim_laps.py` — 60-second autonomous race per theme, identical code — Milestone 5)*

| Track Theme | Auto Polarity Detected | Laps in 60s | Best Lap (s) | Mean CTE (m) | Off-Track Count | Avg FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `White Mat / Black Lines` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **16.53 s** | **0.089 m** | **0** | **43.9** |
| `Dark Asphalt / White Lines` | `LIGHT_LINES_ON_DARK_ROAD` | **3** | **16.63 s** | **0.089 m** | **0** | **45.4** |
| `High-Contrast Gray` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **16.53 s** | **0.090 m** | **0** | **48.5** |

---

## 4. Real FPV Video Benchmark Results (`data/`)

*(Measured headlessly via `python scripts/evaluate_video.py` on all 5 real RC car FPV videos — Milestone 3)*

| Video File | Frames | Resolution | Direct Lock (%) | Effective Track (%) | Mean Latency (ms) | Avg FPS | Steering Stability (d%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `data/4.mp4` | 818 | `848x478` | **99.1%** | **100.0%** | **23.5 ms** | **42.6** | **3.57%** |
| `data/5.mp4` | 1501 | `848x478` | **99.4%** | **100.0%** | **21.6 ms** | **46.2** | **5.20%** |
| `data/6.mp4` | 595 | `848x478` | **100.0%** | **100.0%** | **20.8 ms** | **48.0** | **6.58%** |
| `data/7.mp4` | 899 | `848x478` | **99.4%** | **100.0%** | **21.8 ms** | **45.9** | **4.19%** |
| `data/8.mp4` | 1455 | `848x478` | **100.0%** | **100.0%** | **23.9 ms** | **41.8** | **3.41%** |
