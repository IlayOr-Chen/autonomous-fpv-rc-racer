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
| **Mean Cross-Track Error (m)** | Average lateral offset from simulated track centerline. | `<= 0.20 m` (achieved **`0.106–0.112 m`** ideal across all 3 themes Default & Turbo, **`0.116 m`** Sim-to-Real `170 ms + Noise`) |
| **Lap Time (s)** | Seconds per full closed-circuit autonomous lap (`22.90 m` perimeter; theoretical flat-out floor `9.54 s`). | `<= 12.0 s` (`>= 5.0 LPM`; achieved **`10.97–11.07 s`** Default, **`10.47–10.57 s`** Turbo 100%, **`17.03 s`** Sim-to-Real `170 ms + Noise`) |
| **Laps Per Minute** | Completed valid laps within the 60-second race window. | `>= 5.0` ideal / `>= 2` delayed (achieved **5 clean laps/60s [`5.42–5.73 LPM`]** across all 3 themes Default & Turbo 100%; **3 clean laps/60s [`3.52 LPM`]** Sim-to-Real `170 ms + Noise`) |
| **Off-Track Violations** | Count of frames where car leaves drivable lane width. | `0` across all 7 races |

---

## 3. Simulation Benchmark Results (Default, Turbo 100% & Sim-to-Real `170 ms + Noise`)

*(Measured via `python scripts/verify_sim_laps.py` at full `640px` vision working width — 60-second autonomous races across all 3 themes at Default & Turbo 100%, plus Sim-to-Real `170 ms` actuation delay + glare/noise/vibration + off-track recovery check)*

| Track Theme (Profile) | Auto Polarity Detected | Laps in 60s | Best Lap (LPM) | Mean CTE (m) | Off-Track Count | Avg FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `White Mat / Black Lines [Default]` | `DARK_LINES_ON_LIGHT_ROAD` | **5** | **11.30 s (`5.31 LPM`)** | **0.111 m** | **0** | **82.9** |
| `Dark Asphalt / White Lines [Default]` | `LIGHT_LINES_ON_DARK_ROAD` | **5** | **11.03 s (`5.44 LPM`)** | **0.115 m** | **0** | **69.7** |
| `High-Contrast Gray [Default]` | `DARK_LINES_ON_LIGHT_ROAD` | **5** | **11.20 s (`5.36 LPM`)** | **0.112 m** | **0** | **70.0** |
| `Pink Mat / Black Lines [Default]` | `DARK_LINES_ON_LIGHT_ROAD` | **5** | **11.13 s (`5.39 LPM`)** | **0.109 m** | **0** | **66.8** |
| `White Mat / Black Lines [Turbo 100%]` | `DARK_LINES_ON_LIGHT_ROAD` | **5** | **10.43 s (`5.75 LPM`)** | **0.117 m** | **0** | **67.9** |
| `Dark Asphalt / White Lines [Turbo 100%]` | `LIGHT_LINES_ON_DARK_ROAD` | **5** | **10.63 s (`5.64 LPM`)** | **0.115 m** | **0** | **63.8** |
| `High-Contrast Gray [Turbo 100%]` | `DARK_LINES_ON_LIGHT_ROAD` | **5** | **10.53 s (`5.70 LPM`)** | **0.113 m** | **0** | **62.9** |
| `Pink Mat / Black Lines [Turbo 100%]` | `DARK_LINES_ON_LIGHT_ROAD` | **5** | **10.50 s (`5.71 LPM`)** | **0.109 m** | **0** | **66.8** |
| `White Mat [Sim-to-Real 170ms+Noise]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **17.40 s (`3.45 LPM`)** | **0.124 m** | **0** | **17.0** |
| `Pink Track #4 (Real Mini-RC, 4.61m, 11cm, 4cm WB, 170ms, 30% scrub) [Master 45%]` | `DARK_LINES_ON_LIGHT_ROAD` | **1 (+0.66)** | **24.90 s (`2.41 LPM`)** | **0.024 m** | **—** | **30.0** |

- **F1 Vehicle Dynamics & Autonomous R&D Optimization**: Replaced the coarse binary `48%` corner speed ceiling on smooth sweepers with continuous curvature-limited speed $v_{\max}(\kappa)=\sqrt{a_{\text{lat,max}}/|\kappa|}$ (`F1_SIM_A_LAT_MAX_MPS2=3.85` vs `F1_REAL_A_LAT_MAX_MPS2=0.55`), kinematic braking lookahead $d_{\text{brake}}=\max(0,v^2-v_c^2)/(2a_{\text{brake}})+v\tau_{\text{latency}}$, friction-circle throttle coupling $(1-|\delta|^p)$, corner-type (`STRAIGHT` / `SWEEPER` U-Line / `HAIRPIN` V-Line / `S_CURVE`) classification, speed-adaptive output EMA phase-lag reduction, and Ackermann-matched high-speed corner feedforward. Cut Default lap times from **`16.83 s` (`3.56 LPM`, 3 laps) → `10.97 s` (`5.47 LPM`, 5 laps)**, Turbo 100% from **`16.77 s` → `10.47 s` (`5.73 LPM`, 91.1% of `9.54 s` theoretical flat-out minimum)**, Sim-to-Real `170 ms` from **`23.73 s` (2 laps) → `17.03 s` (`3.52 LPM`, 3 laps)**, and slashed Mean CTE in half (`0.225 m → 0.106–0.116 m`) with strictly **`0` off-track violations**.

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
- **Competition Track Empirical Analysis (`recordings/PinkR.jpeg`, `1200×1600`) & 8 Perspective FPV Crop Benchmarks (`tmp_debug/pinkr_eval/`)**:
  - Measured empirical HSV statistics: pink foam mat `H_circ = 171.9` (`p10–p90: 171–172`), `S = 106/113/120`, `V = 194/212/221` (`BGR=(144,118,212)`); surrounding gray floor tiles `H = 16`, `S = 18`, `V = 160` (`BGR=(148,155,160)`); black marker ink `V = 8/27/68` with glossy specular glare streaks; lane width `~12–14 cm` and tightest S-curve/hairpin centerline radius `~11.5 cm` (< `13–14 cm` physical car minimum turning radius).
  - Across all 8 perspective FPV crops (straightaway, specular glare streak, tight 180° hairpins, bottom-left `4מ` mark, and direct/side views of the red/white/black off-road Camel Warning Sign): **8/8 locked `DARK_LINES_ON_LIGHT_ROAD` (`Conf 0.74–0.87`, `5.6–9.1 ms`)**, **0 false dash or guardrail locks on the Camel Sign or `4מ`**, gray floor fail-closed excluded, and front-corner curved borders cleanly sealed the opaque wall mask (`fw = 0.59–0.69`).
- **Dec 14 Live Pink-Track Forensics (`recordings/original_20261214_174929.mp4` [845 f] & `175124.mp4` [395 f]), `NavigationIntentVoter` & 3D Game HUD**:
  - Fixed the HSV `V`-vs-Grayscale `luma` mismatch in `_sample_road_color_stats` (which falsely classified pink mats as neutral white and blacked out `road_mask` on `f=30`), relaxed diagonal-dash bounding-box fill ratio (`0.22 → 0.13`, keeping convex-hull solidity `0.56` strict) and upper-curve chaining delta (`35° → 65°`), added strict straddling anti-hallucination gating on `_reconstruct_from_dual_borders` (`fake_recon` slashed `94 → 29` on `174929` and `4 → 2` on `175124`), resolved sweeping diagonal front-wall side from geometric slope (`/` always LEFT wall opening RIGHT), and added `NavigationIntentVoter` multi-frame consensus (`STRAIGHT` / `TURN_RIGHT` / `TURN_LEFT`) with anti-reversal lock + 3D shaded checkpoint spheres on every real dash + top-center directional navigation arrow banner (`4.16–5.98 ms/frame` on `1280×720` live footage).
- **Dec 14 `183409` Recording Forensics (`2,136` frames, `71.2 s`, `1280×720`), Strict `>= 2`-Dash Voting, Border-Fragment Rejection & Blind-Stop Brisk Auto-Reverse**:
  - Added top-flank road check (`DASH_TOP_FLANK_MIN_ROAD_RATIO = 0.25`), guardrail segment & tangent-endpoint exclusion (`_is_near_guardrail_wall`: `14 px` / `36 px` extension with O(1) bounding-box pre-check), and isolated 1-blob edge/wall artifact filtering (`DASH_SINGLE_MAX_EDGE_OFFSET_RATIO = 0.34`, `DASH_SINGLE_MIN_FRONT_WALL_DIST = 0.45`) — erasing fake outer-border `orb 2` (`0:00:46`) and bottom-left `4מ` `DASH x1` (`0:00:47`, `f=150, 160, 1434`).
  - Strictly required `>= 2` real chained dashes (`MIN_POINTS_FOR_SLOPE`) for ALL `NavigationIntentVoter` directional votes, committed-turn exits, and overshoot bypasses, plus dual-border-verified (`left_x < right_x`) proportional inner-wall escape (`0` unwanted `LOCK` flips across all `2,136` frames).
  - Added automatic `blind_stop_trigger` in `DrivingStateMachine` (`BLIND_STOP_REVERSE_SPEED_THRESHOLD_PCT = 0.5`, `BLIND_STOP_REVERSE_TRIGGER_FRAMES = 6`) executing brisk `SHORT_REVERSE_REACQUIRE` (`-72%`, `29` reverse frames on `f=1515..1540` instead of stalling dead at `0%`) and optimized vision throughput down to **`8.67 ms` (`115.4 FPS`)** on `1280×720` live footage (histogram percentiles, O(1) LUTs, straight-chord `polyfit` fast path, debug-scale Canny).
  - Shifted road-surface reference patch (`72%–88%` of ROI) & anchor (`72%–90%`) above the bottom ~10% purple RC LED glare strip and suppressed narrow high-saturation violet glare (`H ∈ [120, 162], S >= 110, V >= 80`, cleanly disjoint from pink mat `H = 171–172`).
  - Added sub-minimum-radius hairpin physics override (`HAIRPIN_WIDE_ENTRY_CURVATURE = 0.85`, `HAIRPIN_WIDE_ENTRY_SLOPE_RAD = 0.82`, `HAIRPIN_WIDE_ENTRY_FAR_SLOPE_RAD = 0.92`) biasing a wider outside-in arc (`16%` Live RC / `5%` Sim, bounded away from the outer solid wall) on extreme `~11.5 cm` hairpins.
  - Calibrated `real_car_latency_ms = 170.0 ms` (`168 ms` p50 / `196 ms` p95 measured 720p H.264 @ 25 fps), `MAX_FRESH_FRAME_AGE_MS = 150.0 ms`, `real_roi_top_ratio = 0.50` (`sim_roi_top_ratio = 0.52` separate), upgraded `ffmpeg_pipe` to direct single-slot `640×360 yuv420p` (`readinto()`, `stderr=DEVNULL`, `-fps_mode passthrough`), and upgraded PyQt6 manual controls with Windows hardware scan codes (`W/A/S/D/M` Hebrew-layout safe) + `focusOutEvent` safe stop.
- **Targeted Cornering, Back-to-Back 180°/S-Curve Handling & Anti-Loop K-Turn Recovery (`video_1.mp4` Pink Track Fix)**:
  - **Wide-In Pre-Turn Positioning + 100% Full-Lock Hairpins**: Far-preview sharp corners (`curvature >= 0.65`, `|far_slope| >= 0.62 rad`, `|e_far| >= 0.40`, or queued turn) bias the Live RC car smoothly toward the **OUTSIDE** edge of the lane before rotating in (bounded from the outer solid border), then command **100% full steering lock** (`0%` / `100%`, crossing the `0.90` hardware knee) inside sharp hairpins (`curvature >= 0.78` / `|near_slope| >= 0.72 rad`) and committed boundary turns at safe cornering speed.
  - **Back-to-Back 180° Double-Corners & S-Curves**: `NavigationIntentVoter` and `_apply_turn_commitment` require BOTH near AND far dashes to be straight & low-curvature (`|far_slope| <= 0.32 rad`, `|curvature| <= 0.35`, `|e_far| <= 0.34`) across consecutive trusted frames before releasing corner commitment; opposite-direction S-curves suppress `APEX_ACCEL` (`BRAKE_ENTRY` hold) and convert Turn 1's slight inside-exit into Turn 2's outside wide-in entry.
  - **Counter-Steer K-Turn Recovery, Anti-Loop Escalation & Off-Mat `SAFE_STOP`**: Overshooting a turn reverses with **100% opposite counter-steer** (`0%` LEFT on RIGHT overshoot, `100%` RIGHT on LEFT overshoot) for at least `0.65 s` (up to `1.80 s`) until road surface + aligned dashes confirm for `2` consecutive frames, followed by a committed `0.55 s` **100% full-lock forward re-entry** (`24%` speed). Repeated recoveries within `3.5 s` escalate reverse duration by `1.4×` (up to `2.5×`), and `3` consecutive off-mat failures (`road_surface_ratio < 0.06`) latch `DRIVE_STATE_SAFE_STOP` (`Wheel = 50%`, `Speed = 0%`, `MODE_STOPPED`).
- **Dec 14 `210800` Recording Forensics (`5,774` frames, `192.5 s`) & External Videos (`21.14.19` / `21.14.20`)**:
  - **Perceptual Brightness Polarity (`912 → 0` False Flips)**: Colored mats (e.g., shaded pink `HSV=(168,144,183)` with green-weighted grayscale `luma=112 < 116`) now resolve polarity using `max(road_luma, road_val)` on saturated mats, eliminating **100%** of false `LIGHT_LINES_ON_DARK_ROAD` flips (`912 → 0` across all `5,774` frames).
  - **Locked Color-Agnostic Track Surface Fingerprint + Glare Resilience (`0 → 715` Off-Mat Frames Detected)**: Learning a slow-EMA `(H, S, V, luma)` surface fingerprint on verified `>= 2`-dash frames detects bare gray classroom floor tiles (`f=2391`: `road_surface_ratio 0.94 → 0.00`), blocks off-mat floor smudges, enables genuine `SAFE_STOP` on prolonged off-mat escapes, and preserves bright overhead ceiling-light reflections (`luma >= road_luma + 28`) inside glossy mats (`f=5020`: `1 → 3` dashes locked).
  - **Curved Corner Dash Chaining (`DASH_CHAIN_FIRST_MAX_ANGLE_DEG: 38° → 58°`)**: Unlocks real `39°–58°` perspective corner dashes (`f=1260`: `0 → 4` dashes locked; total multi-dash frames `+24.8%` from `1,942 → 2,423`, `4+`-dash frames `+36.7%` from `869 → 1,188`).
  - **Urgent Corner `STABILIZE` Escape & Single-Wall Anti-Breach Guard**: Exits `DRIVE_STATE_STABILIZE` immediately when `bypass_slew=True` (`f=228`: `Wheel 48.7% → 100.0%` full lock; trapped `STABILIZE` frames `-68.5%` from `400 → 126`), gates dual-border `inner_wall_critical` to open-ahead corridors (`front_dist > FRONT_WALL_FULL_LOCK_DIST_NORM`), and overrides stale opposite locks when an unambiguous close single outer wall directly blocks the car (`f=4016`).
- **Smooth Continuous Cornering Upgrade (`video_1.mov` Telemetry Fixes)**:
  - **Corridor-Based Cornering & Smooth Inside-`eN` Attenuation**: Inside active corners (`|e_far| >= 0.36`) with safe inner-border clearance (`> 0.28`), smoothly attenuates opposite-sign `eN` (`CORNER_INSIDE_EN_SCALE = 0.12` up to `|eN| <= 0.38`, ramping cleanly to `1.0` by `0.62`) and suppresses counter-turn PID derivative kicks so slight inside offset never fights `Kf * eF` or straightens/counter-steers mid-arc.
  - **Monotonic Turn Steering Floor & Mid-Corner `STABILIZE` Protection**: Enforces a smooth curvature-proportional steering floor (`TURN_FLOOR_BASE_OFFSET_PCT = 10% + 21% * |e_far|`, smoothly scaled by corridor margin) and guarantees `BOUNDARY_GUIDED_TURN` never crosses `50%` (`>= 58%` RIGHT / `<= 42%` LEFT) when inner clearance is safe; prevents `FSM: STABILIZE` from interrupting committed corners or back-to-back 180°/S-curve transitions; restricts pre-turn `wide_in` strictly to pre-corner approach.
  - **F1 4-Phase Racing Line Planner (`src/control/racing_line.py`)**: Modular `RacingLinePlanner` implementing `STRAIGHT` (`0.0` center) → `APPROACH_OUTSIDE` (proactive Slow-In braking + outside wide-in bias + early inward `e_far` attenuation, hard-gated on visible outer border clearance & lane width with blind-wall `0.0` fail-safe) → `LATE_APEX_TURN` (monotonic full-rotation commitment + gentle inner-wall-clamped second-half late apex + sub-radius `11.5 cm` hairpin wide allowance) → `EXIT_OR_CHAIN` (steering-unwind-gated Fast-Out acceleration vs. 2-frame-confirmed S-Curve Sacrifice positioning on Turn-2 outside vs. 180° double-apex continuity vs. smooth rate-limited kink-abort decay), plus 1-frame glitch immunity, Live RC latency margin boost, and full `NaN`/`Inf`/stale-frame exception resilience (verified bounded `[-0.078, +0.072]`, `max_step = 0.0392` across `600` Live RC `210800` frames).

---

## 5. Final Calibrated Production Profile (`config/default_profile.json`)

| Parameter | Calibrated Value | Engineering Rationale |
| :--- | :---: | :--- |
| `sim_roi_top_ratio` / `real_roi_top_ratio` / `NEAR_PID_ZONE_RATIO` | `0.52` / `0.50` / `0.54` | Strictly separated horizons: simulator keeps `0.52` while physical camera uses measured `0.50` (`~0.534` horizon, `+2.4°` pitch, `roi_bottom=1.0`) so lookahead is preserved; valid dashes gated to lower 54% Near-PID zone. |
| `VISION_WORKING_WIDTH_PX` / `ROAD_SURFACE_NEUTRAL_SAT_MAX` | `640` / `48.0` | Full `640px` shadow-immune local `cv2.boxFilter` background subtraction (`11.8–12.3 ms` on 720p) + polarity-aware `(L, S)` track-only mat isolation (erasing warm floor/clutter while preserving bright white glare & table shadows). |
| `polarity_mode` | `AUTO` | Automatically switches between `DARK_LINES_ON_LIGHT_ROAD` and `LIGHT_LINES_ON_DARK_ROAD` with hysteresis. |
| `real_target_cruise_speed_pct` / `real_max_straight_speed_pct` | `35.0%` / `48.0%` | Recommended Live RC default envelope (`20%` min curve / `28%` corner cap) directly scalable upward/downward via the single Master **`DRIVE SPEED`** slider in BOTH **Manual** and **Live RC Autonomous** modes. |
| `real_car_latency_ms` / `MAX_FRESH_FRAME_AGE_MS` / `real_wheelbase_m` | `170.0 ms` / `150.0 ms` / `0.040 m` | Measured 720p H.264 Baseline @ 25 fps glass-to-glass latency (`168 ms` p50 / `196 ms` p95) with `150 ms` stale-frame gate; measured `4.0 cm` wheelbase, `3.0 cm` lens height, `10.0 cm` lane width, `17.8°` max steer (`28/32 cm` turn diameters), and `0.27 m/s` @ `30%`. |
| `steering_trim` / `steering_normal_left` / `right` | `-8` / `64` / `64` | Center byte `120` with symmetric straightaway/gentle-curve steering up to `steering_knee_threshold = 0.90` and smooth `±2`-byte deadzone / `3.0%` deadband. |
| `steering_max_left` / `steering_max_right` | `127` / `115` | Balanced top-10% hairpin lock (`120 + 115 = 235 <= 255`) compensating for `32 cm` right vs `28 cm` left turn diameter; manual `A`/`D` reaches full `0%`/`100%`. |
| `throttle_min_move_fwd` / `max_fwd` / `min_rev` | `133 (0x85)` / `166 (0xA6)` / `123 (0x7B)` | Measured physical motor breakaway floors and traction ceiling; `0% -> 0x80` instant neutral braking. |
| `enable_auto_reverse_recovery` | `False` (Live) / `True` (Sim) | Race-smart default avoids lap-wasting reverse cycles during Live RC runs while remaining 1-click toggleable in GUI. |
