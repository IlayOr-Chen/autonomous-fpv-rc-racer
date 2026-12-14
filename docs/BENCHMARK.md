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

### Stage 2 — Measured Real-Car Physics Separation, Unified PD+FF Steering & Smooth Hardware Calibration
1. **Measured Physical Mini-Car vs. Simulator `ChassisKinematicsProfile` Separation**:
   - Strictly decouples measured physical mini-car geometry (`REAL_CHASSIS_PROFILE`: `wheelbase=0.040 m` [4.0 cm], `camera_height=0.030 m` [3.0 cm], `lane_width=0.100 m` [10.0 cm average with dynamic EMA adaptation], `max_steer=17.8°` [`~0.311 rad` from measured `28 cm` left / `32 cm` right turning diameters at 84% deflection], piecewise speed curve anchored at measured **`0.27 m/s` @ 30%** [`1.0 m / 3.7 s`]: `((0,0),(5,0),(30,0.27),(60,0.50),(100,0.68))`, and grip-safe real-car default speeds `30% / 28% / 16% / 24%`) from simulator geometry (`SIM_CHASSIS_PROFILE`).
   - Calibrates end-to-end `real_car_latency_ms = 110.0 ms` (`44.5 ms` measured RTSP probe at `26–28 FPS` with `6–12 ms` frame age + `~65.5 ms` actuator/UDP margin).
2. **Unified Image-Space Normalized PD + Feedforward Core & Corner Inner-Edge Protection**:
   - Uses a single unified Image-Space Normalized PD + speed-adaptive Feedforward steering law (`CORE_PD_KP = 0.660`, `CORE_PD_KD = 0.080`, `CORE_PD_KF = 0.140`, `CORE_PD_STEER_GAIN = 2.60`, `CORE_PD_SLOPE_GAIN = 0.21`) with kinematic forward pose prediction (zero double latency gain damping), derivative reset on every state/tier transition, and Corner Inner-Edge Protection (anti-swing-out hold when approaching near center + inner-apex cap allowing full return to center).
   - Hardens `TemporalLaneFilter` to require 3 consecutive frames before outlier relock while decaying velocity (`0.50×`) on rejected outlier frames, feeds spatial prior predictions back into dash chaining, restricts `anti_stall_floor` strictly to trusted detected frames (`confidence >= 0.50`), and uses proportional inside-overshoot recovery.
3. **Balanced Asymmetric Knee Steering, Full Manual Lock & Measured Motor Breakaway Floors**:
   - Measured via `scripts/track_setup.py --hardware`: `steering_trim = -8` (center byte `120`), balanced normal spans `steering_normal_left = 64` / `steering_normal_right = 64` up to `steering_knee_threshold = 0.90`, and balanced hairpin lock `steering_max_left = 127` / `steering_max_right = 115` (`120 + 115 = 235 <= 255`) compensating for the wider `32 cm` vs `28 cm` right turn diameter; smooth `±2`-byte deadzone jump with `3.0%` center deadband; manual `A`/`D` unlocked to full `0%`/`100%` (`MANUAL_STEER_STEP_PCT = 50.0`).
   - Measured motor breakaway floors: `throttle_min_move_fwd = 0x85 (133)`, `throttle_max_fwd = 0xA6 (166)`, `throttle_min_move_rev = 0x7B (123)` with `0% -> 0x80` instant neutral braking and `enable_auto_reverse_recovery = False` default in live racing.

### Stage 3 — Field Calibration Wizard (`scripts/track_setup.py`) & Live Hardware Tuning
- **Offline Horizon Calibration**: Run `python scripts/track_setup.py --horizon` to automatically analyze recordings in `data/` via row-wise Sobel texture transition + upper percentile of detected dashes and persist the exact `roi_horizon_ratio` (`roi_top_ratio`) into `config/default_profile.json` (calibrated `y = 271 px`, `0.567` across `data/4.mp4`–`8.mp4`).
- **Interactive Live RC Hardware Setup**: Run `python scripts/track_setup.py --hardware` for a 2-minute guided floor test stepping raw throttle bytes from `0x80` (`throttle_min_move_fwd`, `throttle_min_move_rev`), straight-line `steering_trim` & `steering_max_range` lock test, and live RTSP `frame_age_ms` latency probe (`system_latency_ms`) — with guaranteed 10x stop+center UDP safety on exit or Ctrl+C.
- **Mission Control GUI**: Set **DRIVE SPEED** (`20%–100%`) on **`Control`** (`Slow 40% | Normal 65% | Fast 85% | Turbo 100%`) and fine-tune **Steering Trim**, **Camera Center Offset**, **Hardware Max Turn Range**, **Latency Comp (ms)**, and **Invert Hardware Steering** on **`Advanced Tuning`**.

---

## 2. Quantitative Benchmark Metrics

| Metric | Definition | Target |
| :--- | :--- | :--- |
| **Throughput (FPS)** | 640px full vision pipeline (`640×360` / `640×480` headless) & full 60s closed-loop sim. | `>= 55 FPS` headless (achieved **`104.9 FPS` / `9.54 ms`** on `640×360`, **`87.3 FPS` / `11.45 ms`** on `640×480`; `32.0–36.7 FPS` in full 640px simulation) |
| **Vision & Wall Mask Latency (ms)** | Mean per-frame 640px vision latency (with/without debug mask) and coarse-scale wall occlusion. | `<= 18 ms` headless / `<= 2 ms` boundary observer (achieved **`9.54–11.45 ms`** headless, **`10.23–14.33 ms`** w/ debug mask, **`1.39 ms`** full boundary observer) |
| **Manual UDP Dispatch Latency (ms)** | Keypress-to-UDP socket dispatch time in `MANUAL` / E-Stop mode. | `< 10 ms` (achieved **`0.058 ms` mean / `0.958 ms` max**) |
| **Mid-Turn Sign Flips** | Sudden steering sign reversals (`>= 30%` swing across center) mid-corner. | `0` (achieved **`0` across 5,268 frames**, down from `38`) |
| **Effective Track Rate (%)** | Percentage of frames with locked near dashes, dual-border midpoint, or active Turn Memory. | `>= 90%` strict near-zone gated (achieved `90.1%–98.2%` across `data/4–8.mp4`) |
| **Steering Stability (Delta %)** | Mean frame-to-frame absolute change in `wheel %`. | Smooth on straights (`±2`-byte smooth deadzone), true `0%/100%` 90° lock |
| **Mean Cross-Track Error (m)** | Average lateral offset from simulated track centerline. | `<= 0.20 m` (achieved `0.074–0.181 m` ideal, **`0.168 m`** Sim-to-Real `170 ms + Noise`) |
| **Lap Time (s)** | Seconds per full closed-circuit autonomous lap. | `< 60 s` (achieved `18.10–25.10 s` ideal, **`23.37 s`** Sim-to-Real `170 ms + Noise`) |
| **Laps Per Minute** | Completed valid laps within the 60-second race window. | `>= 1` (achieved `2–3` clean laps/60s across all 3 themes Default & Turbo 100%; `2` clean laps/60s Sim-to-Real `170 ms + Noise`) |
| **Off-Track Violations** | Count of frames where car leaves drivable lane width. | `0` across all 7 races |

---

## 3. Simulation Benchmark Results (Default, Turbo 100% & Sim-to-Real `170 ms + Noise`)

*(Measured via `python scripts/verify_sim_laps.py` at full `640px` vision working width — 60-second autonomous races across all 3 themes at Default & Turbo 100%, plus Sim-to-Real `170 ms` actuation delay + glare/noise/vibration + off-track recovery check)*

| Track Theme (Profile) | Auto Polarity Detected | Laps in 60s | Best Lap (s) | Mean CTE (m) | Off-Track Count | Avg FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `White Mat / Black Lines [Default]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **17.70 s** | **0.173 m** | **0** | **95.7** |
| `Dark Asphalt / White Lines [Default]` | `LIGHT_LINES_ON_DARK_ROAD` | **3** | **17.70 s** | **0.183 m** | **0** | **86.4** |
| `High-Contrast Gray [Default]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **17.40 s** | **0.178 m** | **0** | **93.1** |
| `White Mat / Black Lines [Turbo 100%]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **17.30 s** | **0.169 m** | **0** | **92.8** |
| `Dark Asphalt / White Lines [Turbo 100%]` | `LIGHT_LINES_ON_DARK_ROAD` | **3** | **17.13 s** | **0.185 m** | **0** | **94.3** |
| `High-Contrast Gray [Turbo 100%]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **17.13 s** | **0.174 m** | **0** | **92.6** |
| `White Mat [Sim-to-Real 170ms+Noise]` | `DARK_LINES_ON_LIGHT_ROAD` | **2** | **23.03 s** | **0.170 m** | **0** | **33.1** |

- **Off-Track & Tier-3 `REVERSE_COUNTER_STEER` Recovery**: **PASS**
- **Sim-to-Real (`170 ms` Actuation Delay + Glare/Noise/Jitter) & Turbo (100%) Proof**: **PASS** (`0` off-track violations across all 7 races)

---

## 4. Real FPV Video Benchmark Results (`data/4.mp4`–`8.mp4` + Live `1280x720` Replay)

*(Verified via `python scripts/evaluate_video.py` across all 5,268 frames on `848x478` real classroom videos with HSV saturation deviation + collinear wall-gap merging + vectorized opaque wall occlusion + Near-PID gate)*

| Video File | Frames | Direct Lock (%) | Effective Track (%) | Mean Latency (ms) | Avg FPS | Mean Steer Delta (%) | Sign Flips Before → After |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `data/4.mp4` | 818 | **89.4%** | **95.2%** | **15.56 ms** | **64.3** | **3.90%** | 6 → **0** |
| `data/5.mp4` | 1501 | **86.5%** | **94.6%** | **12.11 ms** | **82.6** | **4.84%** | 10 → **0** |
| `data/6.mp4` | 595 | **84.9%** | **90.1%** | **12.41 ms** | **80.6** | **5.12%** | 6 → **0** |
| `data/7.mp4` | 899 | **97.8%** | **98.2%** | **13.11 ms** | **76.3** | **3.06%** | 8 → **0** |
| `data/8.mp4` | 1455 | **95.5%** | **97.8%** | **12.64 ms** | **79.1** | **4.46%** | 8 → **0** |
| **TOTAL / RANGE** | **5,268** | **84.9–97.8%** | **90.1–98.2%** | **12.11–15.56 ms** | **64.3–82.6** | **3.06–5.12%** | **38 → 0** |

- **Live `1280x720` End-to-End Loop + Pluggable Zero-Buffer RTSP Capture**: Decoupled `AutonomousEngineLoop` + process-isolated `IsolatedStreamGrabber` with lock-free `SharedMemory` double-buffer seqlock and pluggable single-threaded RTSP backends (`rtsp_backend`: `"auto"` → `PYAV-UDP` with `thread_count=1`, `FFMPEG-UDP` pipe, or hardened `CV-UDP` with `buffer_size;262144|probesize;32|analyzeduration;0|reorder_queue_size;0|max_delay;0`) + `scripts/track_setup.py --stopwatch` glass-to-glass calibration eliminates multi-threaded H.264 buffering, `2.76 MB/frame` Windows pipe pickling, and GUI BGR→RGB copies (**`0.058 ms`** manual UDP dispatch; **`7.63 ms` (`131.1 FPS`)** full Vision on `3,083` `1280×720` recording frames: `pre 4.14 ms` + `bnd 1.96 ms` + `trk+slp 1.53 ms`, `auto 0.18 ms`, vectorized `hud_render 4.08 ms`).
- **Dec 13 Live Track Border & Polarity Forensics (`recordings/original_20261213_*.mp4`, 3,083 frames)**: Fixing the horizontal spine `y`-scramble bug, adding smooth-arc/zigzag-reversal + inner-road geometry validation & adaptive temporal gating, and widening shaded-mat polarity tail sampling cut weird borders by **-46.1%** (`749 → 404`, eliminating jagged orange zigzags & shaded white-mat polarity flips on `f=17`/`f=32`), cut phantom border jumps by **-48.9%** (`45 → 23`), and kept `far_only` false locks near zero while separating `near_dashed_points` from `far_preview_points`.
- **Dec 14 Hairpin Recording Forensics (`recordings/original_20261214_154419.mp4`, 1,067 frames), Curved Polyline Borders & Colored Mats (Pink Track #4)**: Replacing straight-line border rejection with row-by-row curved `x(y)` tracing + 2nd-order quadratic smoothness validation, widening foreground road closing (`15×11`), adding circular `(H, S, V)` colored-mat reference-patch isolation + off-center collinear glare bridging + strict corridor lateral gating boosted dual-border coverage from `78.4% → 90.4%` (+12.0%), near-dash lock from `83.3% → 95.1%` (+11.8%), and cut low-confidence frames from `0.7% → 0.0%` at **`5.84 ms` (`171.2 FPS`)** while recovering both tight hairpin failure frames (`f=355`, `f=1066`: `3–4` dashes locked, `Conf=0.83`, `Wheel=100.0%`).
- **Separated Horizons & Bounded Dual-Border Lane Width**: `sim_roi_top_ratio` (`0.52`) is strictly decoupled from `real_roi_top_ratio` (`0.583`, written by `scripts/track_setup.py --horizon`), dynamic lane-width EMA updates strictly within `[0.65×, 1.50×]` only when BOTH solid borders are visible, and turn-commitment now releases immediately whenever the inside solid border closes within `APEX_HUG_HARD_INNER_WALL_MARGIN` (`0.28`).

---

## 5. Final Calibrated Production Profile (`config/default_profile.json`)

| Parameter | Calibrated Value | Engineering Rationale |
| :--- | :---: | :--- |
| `sim_roi_top_ratio` / `real_roi_top_ratio` / `NEAR_PID_ZONE_RATIO` | `0.52` / `0.583` / `0.54` | Strictly separated horizons: simulator keeps full lookahead (`0.52`) while `track_setup.py --horizon` writes only `real_roi_top_ratio` (`0.583`, `y = 279 px / 478 px`); valid dashed tracking is gated to the lower 54% Near-PID zone. |
| `VISION_WORKING_WIDTH_PX` / `ROAD_SURFACE_NEUTRAL_SAT_MAX` | `640` / `48.0` | Full `640px` shadow-immune local `cv2.boxFilter` background subtraction (`11.8–12.3 ms` on 720p) + polarity-aware `(L, S)` track-only mat isolation (erasing warm floor/clutter while preserving bright white glare & table shadows). |
| `polarity_mode` | `AUTO` | Automatically switches between `DARK_LINES_ON_LIGHT_ROAD` and `LIGHT_LINES_ON_DARK_ROAD` with hysteresis. |
| `real_target_cruise_speed_pct` / `real_max_straight_speed_pct` | `35.0%` / `48.0%` | Recommended Live RC default envelope (`20%` min curve / `28%` corner cap) directly scalable upward/downward via the single Master **`DRIVE SPEED`** slider in BOTH **Manual** and **Live RC Autonomous** modes. |
| `real_car_latency_ms` / `real_wheelbase_m` | `110.0 ms` / `0.040 m` | Measured RTSP pipeline (`44.5 ms` @ `26–28 FPS`, `6–12 ms` frame age) + actuator margin; measured `4.0 cm` wheelbase, `3.0 cm` lens height, `10.0 cm` lane width, `17.8°` max steer (`28/32 cm` turn diameters), and `0.27 m/s` @ `30%`. |
| `steering_trim` / `steering_normal_left` / `right` | `-8` / `64` / `64` | Center byte `120` with symmetric straightaway/gentle-curve steering up to `steering_knee_threshold = 0.90` and smooth `±2`-byte deadzone / `3.0%` deadband. |
| `steering_max_left` / `steering_max_right` | `127` / `115` | Balanced top-10% hairpin lock (`120 + 115 = 235 <= 255`) compensating for `32 cm` right vs `28 cm` left turn diameter; manual `A`/`D` reaches full `0%`/`100%`. |
| `throttle_min_move_fwd` / `max_fwd` / `min_rev` | `133 (0x85)` / `166 (0xA6)` / `123 (0x7B)` | Measured physical motor breakaway floors and traction ceiling; `0% -> 0x80` instant neutral braking. |
| `enable_auto_reverse_recovery` | `False` (Live) / `True` (Sim) | Race-smart default avoids lap-wasting reverse cycles during Live RC runs while remaining 1-click toggleable in GUI. |
