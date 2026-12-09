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

### Stage 3 — Field Calibration Wizard (`scripts/track_setup.py`) & Live Hardware Tuning
- **Offline Horizon Calibration**: Run `python scripts/track_setup.py --horizon` to automatically analyze recordings in `data/` via row-wise Sobel texture transition + upper percentile of detected dashes and persist the exact `roi_horizon_ratio` (`roi_top_ratio`) into `config/default_profile.json` (calibrated `y = 271 px`, `0.567` across `data/4.mp4`–`8.mp4`).
- **Interactive Live RC Hardware Setup**: Run `python scripts/track_setup.py --hardware` for a 2-minute guided floor test stepping raw throttle bytes from `0x80` (`throttle_min_move_fwd`, `throttle_min_move_rev`), straight-line `steering_trim` & `steering_max_range` lock test, and live RTSP `frame_age_ms` latency probe (`system_latency_ms`) — with guaranteed 10x stop+center UDP safety on exit or Ctrl+C.
- **Mission Control GUI**: Set **DRIVE SPEED** (`20%–100%`) on **`Control`** (`Slow 40% | Normal 65% | Fast 85% | Turbo 100%`) and fine-tune **Steering Trim**, **Camera Center Offset**, **Hardware Max Turn Range**, **Latency Comp (ms)**, and **Invert Hardware Steering** on **`Advanced Tuning`**.

---

## 2. Quantitative Benchmark Metrics

| Metric | Definition | Target |
| :--- | :--- | :--- |
| **Throughput (FPS)** | Frames processed per second (Dual-Layer Vision + 3-Tier Control). | `>= 60 FPS` (achieved `70.2–99.3 FPS` vision; `58.2 FPS` live `1280x720` + async recording) |
| **Latency (ms)** | Mean end-to-end per-frame dual-layer vision processing duration. | `<= 15 ms` (achieved `10.07–14.24 ms`) |
| **Mid-Turn Sign Flips** | Sudden steering sign reversals (`>= 30%` swing across center) mid-corner. | `0` (achieved **`0` across 5,268 frames**, down from `38`) |
| **Effective Track Rate (%)** | Percentage of frames with locked dashes or active Turn Memory. | `>= 98%` (achieved `100.0%`) |
| **Steering Stability (Delta %)** | Mean frame-to-frame absolute change in `wheel %`. | Smooth on straights, true `0%/100%` 90° lock (`2.88–4.57%`) |
| **Mean Cross-Track Error (m)** | Average lateral offset from simulated track centerline. | `<= 0.15 m` (achieved `0.127–0.134 m`) |
| **Lap Time (s)** | Seconds per full closed-circuit autonomous lap. | `< 60 s` (achieved `17.27–17.77 s`) |
| **Laps Per Minute** | Completed valid laps within the 60-second race window. | `>= 1` (achieved `3` clean laps/60s at Default & Turbo 100%) |
| **Off-Track Violations** | Count of frames where car leaves drivable lane width. | `0` |

---

## 3. Simulation Benchmark Results (Multi-Theme Color-Agnostic Proof — Default & Turbo 100%)

*(Measured via `python scripts/verify_sim_laps.py` — 60-second autonomous race per theme at BOTH Default and Turbo 100% speed profiles + off-track recovery check)*

| Track Theme (Speed Profile) | Auto Polarity Detected | Laps in 60s | Best Lap (s) | Mean CTE (m) | Off-Track Count | Avg FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `White Mat / Black Lines [Default]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **17.77 s** | **0.131 m** | **0** | **39.6** |
| `Dark Asphalt / White Lines [Default]` | `LIGHT_LINES_ON_DARK_ROAD` | **3** | **17.77 s** | **0.131 m** | **0** | **39.5** |
| `High-Contrast Gray [Default]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **17.63 s** | **0.133 m** | **0** | **40.0** |
| `White Mat / Black Lines [Turbo 100%]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **17.40 s** | **0.133 m** | **0** | **55.1** |
| `Dark Asphalt / White Lines [Turbo 100%]` | `LIGHT_LINES_ON_DARK_ROAD` | **3** | **17.27 s** | **0.134 m** | **0** | **56.1** |
| `High-Contrast Gray [Turbo 100%]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **17.33 s** | **0.127 m** | **0** | **58.0** |

- **Off-Track & Tier-3 `REVERSE_COUNTER_STEER` Recovery**: **PASS**
- **Outer-Border Rejection (`< 0.16 m` CTE) & Turbo (100%) High-Speed Proof**: **PASS** (White Mat, Dark Asphalt & High-Contrast Gray, `0` off-track)

---

## 4. Real FPV Video Benchmark Results (`data/4.mp4`–`8.mp4` + Live `1280x720` Replay)

*(Verified via `python scripts/evaluate_video.py` across all 5,268 frames on `848x478` real classroom videos with dual-layer `RoadBoundaryObserver` + 3-tier control + full `1280x720` live recording replay `recordings/original_20261209_195138.mp4`)*

| Video File | Frames | Direct Lock (%) | Effective Track (%) | Latency Before → After | FPS Before → After | Mean Delta Before → After | Sign Flips Before → After |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `data/4.mp4` | 818 | **96.5%** | **100.0%** | 16.07 ms → **14.24 ms** | 62.2 → **70.2** | 4.56% → **3.47%** | 6 → **0** |
| `data/5.mp4` | 1501 | **92.2%** | **100.0%** | 15.86 ms → **10.54 ms** | 63.1 → **94.9** | 5.73% → **4.57%** | 10 → **0** |
| `data/6.mp4` | 595 | **97.0%** | **100.0%** | 15.63 ms → **10.07 ms** | 64.0 → **99.3** | 4.85% → **4.56%** | 6 → **0** |
| `data/7.mp4` | 899 | **99.4%** | **100.0%** | 16.36 ms → **11.06 ms** | 61.1 → **90.4** | 3.45% → **2.88%** | 8 → **0** |
| `data/8.mp4` | 1455 | **98.5%** | **100.0%** | 16.15 ms → **10.67 ms** | 61.9 → **93.7** | 3.88% → **3.69%** | 8 → **0** |
| **TOTAL / RANGE** | **5,268** | **92.2–99.4%** | **100.0%** | **15.6–16.4 → 10.07–14.24 ms** | **61–64 → 70.2–99.3** | **3.45–5.73% → 2.88–4.57%** | **38 → 0** |

- **Live `1280x720` End-to-End Loop + Active Dual-MP4 Recording (`original_20261209_195138.mp4`, 997 frames)**: Jumped from `11.6–14.7 FPS` to **58.2 FPS** (`4.0×` speedup) via sub-ROI alpha blending, `16 ms` / `40 ms` decoupled GUI repainting, and background async `RaceRecorder` queue; achieved **433 full-lock frames** (`<=5%` / `>=95%`), **254 `TURN_MEMORY_ACTIVE` frames**, early right-turn queuing on `f0398`, and 100% rejection of bare-floor smudges (`f0199`).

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
| `steering_trim` / `camera_center_offset_pct` / `steering_max_range` / `invert_steering` | `0` / `0.0%` / `64` / `False` | Live physical RC car calibration knobs persisted in JSON for straight-line wheel centering, off-center camera mounts, expandable hardware steering range (`±32..±127`), and servo polarity. |
