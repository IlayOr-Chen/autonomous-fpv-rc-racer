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

### Stage 2 — Real-Car Physics Separation, Unified PD+FF Steering & Smooth Hardware Calibration
1. **Dedicated Real Mini-Car vs. Simulator `ChassisKinematicsProfile` Separation**:
   - Strictly decouples physical mini-car kinematics (`REAL_CHASSIS_PROFILE`: `wheelbase=0.044 m`, `max_steer=18.7°`, `cam_height=0.032 m`, `lane_width=0.05 m`, piecewise nonlinear speed curve `((0,0),(5,0),(25,0.16),(58,0.37),(100,0.47))`, and grip-safe real-car default speeds `30% / 28% / 16% / 24%`) from simulator geometry (`SIM_CHASSIS_PROFILE`), preventing 5×–15× latency over-prediction and 2.5× overspeed on physical mats.
2. **Unified Image-Space Normalized PD + Feedforward Core & Corner Inner-Edge Protection**:
   - Uses a single unified Image-Space Normalized PD + speed-adaptive Feedforward steering law (`CORE_PD_KP = 0.560`, `CORE_PD_KD = 0.080`, `CORE_PD_KF = 0.140`, `CORE_PD_STEER_GAIN = 2.60`, `CORE_PD_SLOPE_GAIN = 0.28`) with kinematic `170 ms` forward pose prediction (zero double latency gain damping), derivative reset on every state/tier transition, and Corner Inner-Edge Protection (anti-swing-out hold when approaching near center + inner-apex cap allowing full return to center).
   - Hardens `TemporalLaneFilter` to require 3 consecutive frames before outlier relock while decaying velocity (`0.50×`) on rejected outlier frames, feeds spatial prior predictions back into dash chaining, restricts `anti_stall_floor` strictly to trusted detected frames (`confidence >= 0.50`), and replaces bang-bang wall-guard flips with proportional inside-overshoot recovery.
3. **Smooth Center Deadband, Asymmetric Two-Stage "Knee" Steering & Traction-Aware Throttle**:
   - Reduces `STEERING_HARDWARE_DEADZONE_JUMP` from `12 -> 2` with a smooth `3.0%` center deadband (`STEERING_HARDWARE_CENTER_DEADBAND_PCT`), paired with balanced asymmetric normal ranges (`steering_normal_left = 64`, `steering_normal_right = 61`) up to `steering_knee_threshold = 0.90` and top-10% expansion (`127 / 96`) for tight hairpins.
   - Forward throttle operates inside traction-calibrated `[0x8E (142), 0xA6 (166)]` with `0% -> 0x80` instant neutral braking and `enable_auto_reverse_recovery = False` default in live racing.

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
| `White Mat / Black Lines [Default]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **18.87 s** | **0.158 m** | **0** | **32.0** |
| `Dark Asphalt / White Lines [Default]` | `LIGHT_LINES_ON_DARK_ROAD` | **3** | **19.10 s** | **0.169 m** | **0** | **36.4** |
| `High-Contrast Gray [Default]` | `DARK_LINES_ON_LIGHT_ROAD` | **2** | **25.10 s** | **0.076 m** | **0** | **33.7** |
| `White Mat / Black Lines [Turbo 100%]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **18.10 s** | **0.171 m** | **0** | **34.1** |
| `Dark Asphalt / White Lines [Turbo 100%]` | `LIGHT_LINES_ON_DARK_ROAD` | **3** | **18.40 s** | **0.181 m** | **0** | **36.7** |
| `High-Contrast Gray [Turbo 100%]` | `DARK_LINES_ON_LIGHT_ROAD` | **2** | **22.07 s** | **0.074 m** | **0** | **35.7** |
| `White Mat [Sim-to-Real 170ms+Noise]` | `DARK_LINES_ON_LIGHT_ROAD` | **2** | **23.37 s** | **0.168 m** | **0** | **11.5** |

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

- **Live `1280x720` End-to-End Loop + Active Dual-MP4 Recording**: Decoupled `AutonomousEngineLoop` + process-isolated `IsolatedStreamGrabber` + vectorized `0.64 ms` wall occlusion + async `RaceRecorder` queue eliminates main-process GIL contention and GUI render stalls (**`0.058 ms`** manual UDP dispatch; **-68.4%** beyond-wall false locks and **-83.9%** far-only locks on live `recordings/`).

---

## 5. Final Calibrated Production Profile (`config/default_profile.json`)

| Parameter | Calibrated Value | Engineering Rationale |
| :--- | :---: | :--- |
| `roi_top_ratio` / `NEAR_PID_ZONE_RATIO` | `0.55` / `0.54` | Excludes top 55% classroom clutter (`0.61` on Live RC) and restricts valid dashed tracking strictly to the lower 54% Near-PID zone inside the unmasked road corridor. |
| `VISION_WORKING_WIDTH_PX` / `SATURATION_DEVIATION_THRESHOLD` | `640` / `90.0` | Full `640px` dash detection (`9.54–11.45 ms` headless) with fail-closed surface isolation, clean row-band contrast (no CLAHE), warm-floor hue exclusion (`H ∈ [8, 55]`), and polarity-aware mat validation. |
| `polarity_mode` | `AUTO` | Automatically switches between `DARK_LINES_ON_LIGHT_ROAD` and `LIGHT_LINES_ON_DARK_ROAD` with hysteresis. |
| `real_car_latency_ms` / `real_wheelbase_m` | `170.0 ms` / `0.044 m` | Dedicated `REAL_CHASSIS_PROFILE` (`4.4 cm` wheelbase, `18.7°` max steer, nonlinear speed curve, `30/28/16/24%` real-car speeds) decoupled from `SIM_CHASSIS_PROFILE`. |
| `steering_normal_left` / `steering_normal_right` | `64` / `61` | Balanced asymmetric straightaway & gentle-curve steering up to `steering_knee_threshold = 0.90` with smooth `±2`-byte deadzone & `3.0%` center deadband. |
| `steering_max_left` / `steering_max_right` | `127` / `96` | Sharp top-10% knee expansion unlocking full ~14 cm hairpin lock without straightaway twitchiness. |
| `throttle_min_move_fwd` / `throttle_max_fwd` | `142 (0x8E)` / `166 (0xA6)` | Traction-calibrated motor floor preventing corner stalls and traction ceiling preventing high-throttle wheel slip; `0% -> 0x80` instant neutral braking. |
| `enable_auto_reverse_recovery` | `False` (Live) / `True` (Sim) | Race-smart default avoids lap-wasting reverse cycles during Live RC runs while remaining 1-click toggleable in GUI. |
