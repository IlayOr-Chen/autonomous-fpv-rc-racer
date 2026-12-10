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

### Stage 2 — Latency-Compensated Steering, Fast S-Turn Reversal & Wall-Guard Calibration
1. **Normalized Image-Space PD + Speed-Adaptive Lookahead + Active `170 ms` Latency Compensation**:
   - Configures source-aware latency automatically (`real_car_latency_ms = 170.0 ms` on Live RC and `Sim-to-Real`, `sim_latency_ms = 0.0 ms` in ideal simulation) using kinematic bicycle forward pose prediction (`LatencyCompensator`), paired with phase-margin damping (`LATENCY_STEER_GAIN_DAMP_PER_100MS = 0.08`) and latency-aware straightaway speed derating (`LATENCY_SPEED_DERATE_PER_100MS = 0.14`).
   - Blends `IMAGE_PD_NEAR_KP = 128.0`, `IMAGE_PD_FAR_KF = 14.0` (speed-scaled), and `IMAGE_PD_BLEND_WEIGHT = 0.20` with the ground-plane near-slope law (`NEAR_SLOPE_STEER_GAIN = 13.5`, `FAR_SLOPE_STEER_GAIN = 2.0`, `LATERAL_ERROR_STEER_GAIN = 140.0`) and smooth straight-line deadband (`STRAIGHT_LATERAL_DEADBAND = 0.03`, `STRAIGHT_SLOPE_DEADBAND_RAD = 3°`).
2. **Fast 2-Frame S-Turn Reversal, 3-Frame Straight Dropout Grace & Wall-Collision / Inside-Cut Guard**:
   - `TurnMemoryPlanner` reverses cleanly across S-chicanes in 2 consistent frames instead of holding stale turn memory.
   - Brief 2–3 frame straight-line dash dropouts hold smooth straight tracking without premature panic transitions.
   - Inside-cut and wall-collision guards immediately release stale `_committed_turn_dir` locks whenever a close solid boundary opposes the committed direction — preventing late-latency corner clipping (**0 off-track violations** under `170 ms` Sim-to-Real latency).
3. **Asymmetric Two-Stage "Knee" Steering & Traction-Aware Throttle**:
   - Normal steering (`steering_normal_left = 62`, `steering_normal_right = 64`) keeps straightaways calm up to `steering_knee_threshold = 0.90`, then ramps steeply to `steering_max_left = 127` / `steering_max_right = 96` in the top `10%` to unlock ~14 cm tight hairpins.
   - Forward throttle operates inside traction-calibrated `[0x8E (142), 0xA6 (166)]` (eliminating corner stalls and high-throttle wheel slip), `0%` commands instant neutral braking (`0x80`), and `enable_auto_reverse_recovery = False` by default in live racing to preserve lap pace.

### Stage 3 — Field Calibration Wizard (`scripts/track_setup.py`) & Live Hardware Tuning
- **Offline Horizon Calibration**: Run `python scripts/track_setup.py --horizon` to automatically analyze recordings in `data/` via row-wise Sobel texture transition + upper percentile of detected dashes and persist the exact `roi_horizon_ratio` (`roi_top_ratio`) into `config/default_profile.json` (calibrated `y = 271 px`, `0.567` across `data/4.mp4`–`8.mp4`).
- **Interactive Live RC Hardware Setup**: Run `python scripts/track_setup.py --hardware` for a 2-minute guided floor test stepping raw throttle bytes from `0x80` (`throttle_min_move_fwd`, `throttle_min_move_rev`), straight-line `steering_trim` & `steering_max_range` lock test, and live RTSP `frame_age_ms` latency probe (`system_latency_ms`) — with guaranteed 10x stop+center UDP safety on exit or Ctrl+C.
- **Mission Control GUI**: Set **DRIVE SPEED** (`20%–100%`) on **`Control`** (`Slow 40% | Normal 65% | Fast 85% | Turbo 100%`) and fine-tune **Steering Trim**, **Camera Center Offset**, **Hardware Max Turn Range**, **Latency Comp (ms)**, and **Invert Hardware Steering** on **`Advanced Tuning`**.

---

## 2. Quantitative Benchmark Metrics

| Metric | Definition | Target |
| :--- | :--- | :--- |
| **Throughput (FPS)** | Frames processed per second (Full Vision w/ Saturation Dev + Collinear Merging + Wall Occlusion + 3-Tier Control). | `>= 60 FPS` (achieved `64.3–82.6 FPS` on `848x478` real videos; `47.7–53.3 FPS` in simulation) |
| **Vision & Wall Mask Latency (ms)** | Mean per-frame vision latency / vectorized 720p wall occlusion mask time. | `<= 16 ms` vision / `<= 2 ms` wall mask (achieved `12.11–15.56 ms` vision, **`0.64 ms`** wall mask, **`1.62 ms`** full observer) |
| **Manual UDP Dispatch Latency (ms)** | Keypress-to-UDP socket dispatch time in `MANUAL` / E-Stop mode. | `< 10 ms` (achieved **`0.058 ms` mean / `0.958 ms` max**) |
| **Mid-Turn Sign Flips** | Sudden steering sign reversals (`>= 30%` swing across center) mid-corner. | `0` (achieved **`0` across 5,268 frames**, down from `38`) |
| **Effective Track Rate (%)** | Percentage of frames with locked near dashes or active Turn Memory. | `>= 90%` strict near-zone gated (achieved `90.1%–98.2%` across `data/4–8.mp4`) |
| **Steering Stability (Delta %)** | Mean frame-to-frame absolute change in `wheel %`. | Smooth on straights, true `0%/100%` 90° lock (`3.06–5.12%`) |
| **Mean Cross-Track Error (m)** | Average lateral offset from simulated track centerline. | `<= 0.15 m` (achieved `0.132–0.141 m` ideal, **`0.127 m`** Sim-to-Real `170 ms + Noise`) |
| **Lap Time (s)** | Seconds per full closed-circuit autonomous lap. | `< 60 s` (achieved `17.53–18.23 s` ideal, **`23.33 s`** Sim-to-Real `170 ms + Noise`) |
| **Laps Per Minute** | Completed valid laps within the 60-second race window. | `>= 1` (achieved `3` clean laps/60s Default & Turbo 100%; `2` clean laps/60s Sim-to-Real `170 ms + Noise`) |
| **Off-Track Violations** | Count of frames where car leaves drivable lane width. | `0` across all 7 races |

---

## 3. Simulation Benchmark Results (Default, Turbo 100% & Sim-to-Real `170 ms + Noise`)

*(Measured via `python scripts/verify_sim_laps.py` — 60-second autonomous races across all 3 themes at Default & Turbo 100%, plus Sim-to-Real `170 ms` actuation delay + glare/noise/vibration + off-track recovery check)*

| Track Theme (Profile) | Auto Polarity Detected | Laps in 60s | Best Lap (s) | Mean CTE (m) | Off-Track Count | Avg FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `White Mat / Black Lines [Default]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **18.23 s** | **0.139 m** | **0** | **47.7** |
| `Dark Asphalt / White Lines [Default]` | `LIGHT_LINES_ON_DARK_ROAD` | **3** | **18.10 s** | **0.136 m** | **0** | **50.4** |
| `High-Contrast Gray [Default]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **18.07 s** | **0.132 m** | **0** | **51.4** |
| `White Mat / Black Lines [Turbo 100%]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **17.53 s** | **0.136 m** | **0** | **51.7** |
| `Dark Asphalt / White Lines [Turbo 100%]` | `LIGHT_LINES_ON_DARK_ROAD` | **3** | **17.73 s** | **0.141 m** | **0** | **53.3** |
| `High-Contrast Gray [Turbo 100%]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **17.53 s** | **0.137 m** | **0** | **52.9** |
| `White Mat [Sim-to-Real 170ms+Noise]` | `DARK_LINES_ON_LIGHT_ROAD` | **2** | **23.33 s** | **0.127 m** | **0** | **14.3** |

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
| `roi_top_ratio` / `NEAR_PID_ZONE_RATIO` | `0.55` / `0.54` | Excludes top 55% classroom clutter and restricts valid dashed tracking strictly to the lower 54% Near-PID zone inside the unmasked road corridor. |
| `adaptive_block_size` / `adaptive_c_offset` | `31` / `12.0` | Scaled to `320px` working width paired with `3x3` close + color-agnostic HSV saturation-deviation fusion so glare-washed markings stay intact. |
| `polarity_mode` | `AUTO` | Automatically switches between `DARK_LINES_ON_LIGHT_ROAD` and `LIGHT_LINES_ON_DARK_ROAD` with hysteresis. |
| `real_car_latency_ms` / `sim_latency_ms` | `170.0 ms` / `0.0 ms` | Source-aware latency compensation auto-enabled on Live RC & Sim-to-Real with phase-margin gain damping (`0.08/100ms`) & speed derating (`0.14/100ms`). |
| `steering_normal_left` / `steering_normal_right` | `62` / `64` | Calm, asymmetric straightaway & gentle-curve steering up to `steering_knee_threshold = 0.90`. |
| `steering_max_left` / `steering_max_right` | `127` / `96` | Sharp top-10% knee expansion unlocking full ~14 cm hairpin lock without straightaway twitchiness. |
| `throttle_min_move_fwd` / `throttle_max_fwd` | `142 (0x8E)` / `166 (0xA6)` | Traction-calibrated motor floor preventing corner stalls and traction ceiling preventing high-throttle wheel slip; `0% -> 0x80` instant neutral braking. |
| `enable_auto_reverse_recovery` | `False` (Live) / `True` (Sim) | Race-smart default avoids lap-wasting reverse cycles during Live RC runs while remaining 1-click toggleable in GUI. |
