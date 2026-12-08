# Training, Calibration & Benchmark Methodology (`docs/BENCHMARK.md`)

**Project**: Autonomous FPV RC Racer — Ex4: *The Amazing Race*  
**Course**: Introduction to Software Engineering, Ariel University  
**Version**: 1.0 (Final Release — Freshly Verified Across All Real Videos & Sim Themes)  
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

### Stage 3 — Live Hardware Fine-Tuning (2-Tab GUI Controls)
- Adjust the single prominent **DRIVE SPEED** slider (`20%–100%`) or one-click presets (`Slow 40% | Normal 65% | Fast 85% | Turbo 100%`) on the **`Control`** tab to scale cruise, straight, and cornering speeds proportionally for real RC battery voltage and floor grip; open **`Advanced Tuning`** (hover tooltips on every slider) for fine-grained PID/ROI adjustments and persist via `ProfileManager`.

---

## 2. Quantitative Benchmark Metrics

| Metric | Definition | Target |
| :--- | :--- | :--- |
| **Throughput (FPS)** | Frames processed per second (Vision + Control). | `>= 60 FPS` (achieved `103.2–108.7 FPS`) |
| **Latency (ms)** | Mean end-to-end per-frame vision processing duration. | `<= 15 ms` (achieved `9.20–9.69 ms`) |
| **Detection Rate (%)** | Percentage of frames with confident lane lock. | `>= 95%` |
| **Steering Stability (Delta %)** | Mean frame-to-frame absolute change in `wheel %`. | Smooth, jitter-free (`<= 3.5%` with slew limiter) |
| **Mean Cross-Track Error (m)** | Average lateral offset from simulated track centerline. | `<= 0.10 m` |
| **Lap Time (s)** | Seconds per full closed-circuit autonomous lap. | `< 60 s` (maximize laps/min) |
| **Laps Per Minute** | Completed valid laps within the 60-second race window. | `>= 1` (target `>= 3–4`) |
| **Off-Track Violations** | Count of frames where car leaves drivable lane width. | `0` |

---

## 3. Simulation Benchmark Results (Multi-Theme Color-Agnostic Proof)

*(Measured via `python scripts/verify_sim_laps.py` — 60-second autonomous race per theme + off-track recovery check, identical code — Final Upgraded Run)*

| Track Theme | Auto Polarity Detected | Laps in 60s | Best Lap (s) | Mean CTE (m) | Off-Track Count | Avg FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `White Mat / Black Lines` | `DARK_LINES_ON_LIGHT_ROAD` | **4** | **13.50 s** | **0.074 m** | **0** | **59.0** |
| `Dark Asphalt / White Lines` | `LIGHT_LINES_ON_DARK_ROAD` | **4** | **13.53 s** | **0.073 m** | **0** | **62.3** |
| `High-Contrast Gray` | `DARK_LINES_ON_LIGHT_ROAD` | **4** | **13.50 s** | **0.072 m** | **0** | **64.7** |

- **Off-Track Recovery Verification (`RECOVERY_REVERSE -> REACQUIRE -> NORMAL_DRIVE`)**: **PASS**
- **Outer-Border Rejection Recovery (Left & Right Border -> Dashed Center)**: **PASS** (White Mat & Dark Asphalt, `0` off-track)

---

## 4. Real FPV Video Benchmark Results (`data/`)

*(Final verification via `python scripts/evaluate_video.py` using fast `320px` near-field vision, calibrated `config/default_profile.json`, and full `AutopilotController` + `DrivingStateMachine`)*

| Video File | Frames | Resolution | Direct Lock (%) | Effective Track (%) | Mean Latency (ms) | Avg FPS | Steering Stability (d%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `data/4.mp4` | 818 | `848x478` | **99.5%** | **100.0%** | **9.69 ms** | **103.2** | **2.18%** |
| `data/5.mp4` | 1501 | `848x478` | **99.7%** | **100.0%** | **9.65 ms** | **103.6** | **3.04%** |
| `data/6.mp4` | 595 | `848x478` | **99.7%** | **100.0%** | **9.20 ms** | **108.7** | **2.96%** |
| `data/7.mp4` | 899 | `848x478` | **99.9%** | **100.0%** | **9.56 ms** | **104.6** | **1.98%** |
| `data/8.mp4` | 1455 | `848x478` | **99.9%** | **100.0%** | **9.55 ms** | **104.7** | **2.02%** |

---

## 5. Final Calibrated Production Profile (`config/default_profile.json`)

| Parameter | Calibrated Value | Engineering Rationale |
| :--- | :---: | :--- |
| `roi_top_ratio` | `0.55` | Excludes top 55% classroom clutter (desks, projector, spectators' shoes); top 14% of ROI is further masked to keep strict near-to-mid road focus. |
| `adaptive_block_size` | `31` | Scaled proportionally to `320px` working width to span center dashes cleanly without hollowing out markings. |
| `adaptive_c_offset` | `12.0` | Rejects mild floor shadows/glare while preserving crisp high-contrast lines on all mat polarities. |
| `polarity_mode` | `AUTO` | Automatically switches between `DARK_LINES_ON_LIGHT_ROAD` and `LIGHT_LINES_ON_DARK_ROAD` with hysteresis. |
| `pid_kp` / `pid_ki` / `pid_kd` | `58.0` / `0.2` / `3.5` | Tight near-field 70/30 centering (`0.072–0.074 m` mean CTE) stabilized by steering slew-rate limiting and dashed-vs-solid edge rejection. |
| `curvature_ff_gain` | `8.0` | Smooth curve pre-steering assist paired with slope-rate curve deceleration. |
| `target_cruise_speed_pct` | `82.0%` | User-adjustable Target / Average Cruise Speed driving **4 clean laps/minute** in simulation with `0` off-track violations. |
| `max_straight_speed_pct` / `min_curve_speed_pct` | `88.0%` / `32.0%` | Fast straightaway ceiling with automatic hairpin slowdown across all 3 track themes. |
