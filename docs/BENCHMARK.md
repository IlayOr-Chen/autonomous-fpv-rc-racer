# Training, Calibration & Benchmark Methodology (`docs/BENCHMARK.md`)

**Project**: Autonomous FPV RC Racer — Ex4: *The Amazing Race*  
**Course**: Introduction to Software Engineering, Ariel University  
**Version**: 1.0 (Final Release — Freshly Verified Across All Real Videos & Sim Themes)  
**Authors**: Ilay & Roie  

---

## 1. Parameter Tuning & Calibration Mechanism

Because the autonomous stack relies on deterministic, explainable classical computer vision paired with closed-loop PID + curvature feedforward control (rather than an opaque black-box neural network that overfits to one floor color), "training" takes the form of **structured multi-stage parameter calibration** persisted in `config/default_profile.json`.

### Stage 1 — Real-Video Forensics & Pure Dashed-Center-Line Calibration
1. **Empirical Dash vs. Border Measurements (`data/4.mp4`–`8.mp4` & live RC footage)**: Frame-by-frame forensics at `320px` working width measured genuine dashes at `w=4–28px, h=3–17px, area=12–193px²` with bilateral road flanks (`minRoad=1.00, diffRoad=0.00`), whereas solid outer borders, horizontal mat boundaries, and classroom tile grout reached `w<=114px, h<=57px, area<=574px²` with asymmetric flanks (`minRoad=0.00, diffRoad=0.97`).
2. **Horizon ROI (`roi_top_ratio = 0.55`) & Compact Morphology (`MORPH_CLOSE_KERNEL_SIZE = 3`)**: Excludes classroom clutter (desks, shoes, overhead glare) while preventing adjacent far dashes from merging into single blobs at `320px` width.
3. **Pure Dashed-Line Chaining**: Extracts discrete center dashes via perspective-scaled bounding boxes + bilateral road-flank check and chains bottom-up ($P_0 \to P_1 \to \dots \to P_k$) with temporal anchor continuity and zero hallucinated outer borders.

### Stage 2 — Near-Slope Dominant Steering, Turn Commitment & Slow-In/Fast-Out Calibration
1. **Near-Slope Dominant Lateral Law (`NEAR_SLOPE_STEER_GAIN = 13.5`, `FAR_SLOPE_STEER_GAIN = 2.0`, `LATERAL_ERROR_STEER_GAIN = 140.0`)**:
   - Drives primarily from the closest 1–3 chained dash segments ($P_0, P_1, P_2$) projected onto the flat ground plane, smoothed via temporal EMA (`SLOPE_EMA_ALPHA = 0.45`) to absorb single-frame transitions when the bottom dash scrolls off-camera.
   - Applies a smooth straight-line anti-drift deadband (`STRAIGHT_LATERAL_DEADBAND = 0.03`, `STRAIGHT_SLOPE_DEADBAND_RAD = 3°`) plus `STEERING_HYBRID_PP_BLEND = 0.10` Pure Pursuit arc assistance.
2. **Hard Turn Commitment (`TURN_COMMIT_SLOPE_RAD = 0.48`, `96%`/`4%` lock)**:
   - Latches `committed_turn_dir` (`LEFT` or `RIGHT`) on sharp turns and holds strong lock when dashes exit the wide-angle FOV mid-90° corner, blocking noisy opposite-direction flips (**38 → 0 sign flips** across all 5,268 real frames).
3. **Slow-In, Fast-Out 3-Phase Speed Envelope (`target_cruise_speed_pct`, `max_straight_speed_pct`, `min_curve_speed_pct`)**:
   - Uses `far_slope` and `curvature_delta` primarily for proactive `BRAKE_ENTRY` deceleration before corners and `APEX_ACCEL` ramp-up past the apex, scaling cleanly from all 4 Master Speed presets (including **Turbo 100%**).

### Stage 3 — Live Hardware Calibration (Deadzone, Trim, Camera Offset & Invert)
- On the **`Control`** tab, set **DRIVE SPEED** (`20%–100%`) or presets (`Slow 40% | Normal 65% | Fast 85% | Turbo 100%`).
- On **`Advanced Tuning`**, calibrate real-car mechanics without editing code: **Steering Trim** (`-20` to `+20` byte offset around `0x80`), **Camera Center Offset** (`-15%` to `+15%`), and **Invert Hardware Steering** checkbox — all persisted via `ProfileManager` in `config/default_profile.json`. Non-zero throttle commands automatically jump past the RC motor stall zone (`[0x89, 0xA4]` fwd, `[0x75, 0x5C]` rev), and non-center steering jumps past servo slack (`±12` bytes).

---

## 2. Quantitative Benchmark Metrics

| Metric | Definition | Target |
| :--- | :--- | :--- |
| **Throughput (FPS)** | Frames processed per second (Vision + Control). | `>= 60 FPS` (achieved `75.7–84.2 FPS`) |
| **Latency (ms)** | Mean end-to-end per-frame vision processing duration. | `<= 15 ms` (achieved `11.88–13.22 ms`) |
| **Mid-Turn Sign Flips** | Sudden steering sign reversals (`>= 30%` swing across center) mid-corner. | `0` (achieved **`0` across 5,268 frames**, down from `38`) |
| **Effective Track Rate (%)** | Percentage of frames with locked dashes or active Turn Memory. | `>= 98%` (achieved `100.0%`) |
| **Steering Stability (Delta %)** | Mean frame-to-frame absolute change in `wheel %`. | Smooth on straights, full `0%–100%` corner lock (`2.54–4.50%`) |
| **Mean Cross-Track Error (m)** | Average lateral offset from simulated track centerline. | `<= 0.15 m` (achieved `0.120–0.123 m`) |
| **Lap Time (s)** | Seconds per full closed-circuit autonomous lap. | `< 60 s` (achieved `15.40–15.70 s`) |
| **Laps Per Minute** | Completed valid laps within the 60-second race window. | `>= 1` (achieved `3` clean laps/60s) |
| **Off-Track Violations** | Count of frames where car leaves drivable lane width. | `0` |

---

## 3. Simulation Benchmark Results (Multi-Theme Color-Agnostic Proof)

*(Measured via `python scripts/verify_sim_laps.py` — 60-second autonomous race per theme + off-track recovery check, identical code — Final Advanced Upgrade Run)*

| Track Theme | Auto Polarity Detected | Laps in 60s | Best Lap (s) | Mean CTE (m) | Off-Track Count | Avg FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `White Mat / Black Lines` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **15.70 s** | **0.120 m** | **0** | **44.1** |
| `Dark Asphalt / White Lines` | `LIGHT_LINES_ON_DARK_ROAD` | **3** | **15.70 s** | **0.123 m** | **0** | **44.6** |
| `High-Contrast Gray` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **15.40 s** | **0.121 m** | **0** | **46.9** |

- **Off-Track & Short Reverse Re-Acquire (`SHORT_REVERSE_REACQUIRE` / `RECOVERY_REVERSE -> REACQUIRE -> NORMAL_DRIVE`)**: **PASS**
- **Outer-Border Rejection & Turbo (100%) Zero-Understeer Proof**: **PASS** (White Mat & Dark Asphalt, `0` off-track)

---

## 4. Real FPV Video Benchmark Results (`data/4.mp4`–`8.mp4` — Before vs. After Overhaul)

*(Verified via `python scripts/evaluate_video.py` across all 5,268 frames on `848x478` real classroom videos with `GroundPlaneProjector`, `TemporalLaneFilter`, `TurnMemoryPlanner`, and `LatencyCompensator`)*

| Video File | Frames | Direct Lock (%) | Effective Track (%) | Latency Before → After | FPS Before → After | Mean Delta Before → After | Sign Flips Before → After |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `data/4.mp4` | 818 | **96.9%** | **100.0%** | 16.07 ms → **11.88 ms** | 62.2 → **84.2** | 4.56% → **3.23%** | 6 → **0** |
| `data/5.mp4` | 1501 | **94.9%** | **100.0%** | 15.86 ms → **12.05 ms** | 63.1 → **83.0** | 5.73% → **4.45%** | 10 → **0** |
| `data/6.mp4` | 595 | **98.2%** | **100.0%** | 15.63 ms → **12.11 ms** | 64.0 → **82.5** | 4.85% → **3.89%** | 6 → **0** |
| `data/7.mp4` | 899 | **99.9%** | **100.0%** | 16.36 ms → **13.22 ms** | 61.1 → **75.7** | 3.45% → **2.54%** | 8 → **0** |
| `data/8.mp4` | 1455 | **99.2%** | **100.0%** | 16.15 ms → **12.56 ms** | 61.9 → **79.6** | 3.88% → **3.11%** | 8 → **0** |
| **TOTAL / RANGE** | **5,268** | **94.9–99.9%** | **100.0%** | **15.6–16.4 → 11.88–13.22 ms** | **61–64 → 75.7–84.2** | **3.45–5.73% → 2.54–4.50%** | **38 → 0** |

---

## 5. Final Calibrated Production Profile (`config/default_profile.json`)

| Parameter | Calibrated Value | Engineering Rationale |
| :--- | :---: | :--- |
| `roi_top_ratio` | `0.55` | Excludes top 55% classroom clutter (desks, projector, spectators' shoes); top 8% of ROI is further masked to suppress horizon artifacts. |
| `adaptive_block_size` / `adaptive_c_offset` | `31` / `12.0` | Scaled proportionally to `320px` working width paired with `3x3` morphological closing so discrete dashes stay cleanly separated without hollowing. |
| `polarity_mode` | `AUTO` | Automatically switches between `DARK_LINES_ON_LIGHT_ROAD` and `LIGHT_LINES_ON_DARK_ROAD` with hysteresis. |
| `NEAR_SLOPE_STEER_GAIN` / `FAR_SLOPE_STEER_GAIN` / `LATERAL_ERROR_STEER_GAIN` | `13.5` / `2.0` / `140.0` | Near-slope dominant steering driven by closest 1–3 dashes (`P_0..P_2`) + smooth straight-line anti-drift deadband (`< 0.03` lat, `< 3°` slope). |
| `stanley_heading_gain` / `stanley_cte_gain` / `pure_pursuit_gain` | `0.44` / `6.60` / `2.15` | Speed-adaptive Pure Pursuit arc blend (`10%`) & smooth cornering authority reaching full `0%–100%` lock on tight 90° corners. |
| `target_cruise_speed_pct` / `max_straight_speed_pct` / `min_curve_speed_pct` | `88.0%` / `95.0%` / `42.0%` | Slow-In (`BRAKE_ENTRY`) before sharp turns, Fast-Out (`APEX_ACCEL`) past the apex, and full straightaway pace (`STRAIGHT`). |
| `steering_trim` / `camera_center_offset_pct` / `invert_steering` | `0` / `0.0%` / `False` | Live physical RC car calibration knobs persisted in JSON for straight-line wheel centering, off-center camera mounts, and servo polarity. |
