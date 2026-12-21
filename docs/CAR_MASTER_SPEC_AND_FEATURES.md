# Complete Master Specification & Feature Guide — Autonomous FPV RC Racer (3+ Laps/Min)

This document consolidates, from scratch to full deployment, **every physical calibration setting, hardware parameter, computer-vision feature, Formula 1 cornering algorithm, speed profile, simulator mode, and CLI command** powering the working Autonomous FPV RC Racer.

> Every constant and table in this document is 100% synchronized with the live codebase in [settings.py](../src/config/settings.py) and [default_profile.json](../config/default_profile.json).

---

## 1. Physical Chassis Profile & Hardware Calibration (Real Mini-RC vs. Simulator)

### 1.1 Measured Vehicle Physics (`REAL_CHASSIS_PROFILE` vs. `SIM_CHASSIS_PROFILE`)
The system automatically switches between the physical **Mini-RC car kinematics profile** and the **Simulator profile**, ensuring latency compensation, ground-plane homography, and cornering grip limits match real indoor physics:

| Parameter | Real Mini-RC (`REAL_MINI_RC`) | Simulator (`SIMULATOR`) | Description |
| :--- | :---: | :---: | :--- |
| **Wheelbase (`wheelbase_m`)** | `0.040 m` (4.0 cm) | `0.240 m` (24 cm) | Physical axle-to-axle chassis length |
| **Camera Height (`camera_height_m`)** | `0.030 m` (3.0 cm) | `0.480 m` | Lens height above track surface for ground-plane projection |
| **Base Lane Width (`lane_width_m`)** | `0.100 m` (~10 cm) | `1.050 m` | Nominal track width (with bounded live EMA adaptation) |
| **Max Steering Angle (`max_steer_rad`)** | `17.8°` (`0.311 rad`) | `42.4°` (`0.740 rad`) | Measured turning diameter: Left `28 cm` (`R=14 cm`), Right `32 cm` (`R=16 cm`) |
| **Horizontal FOV (`camera_hfov_deg`)** | `100.0°` | `100.0°` | FPV wide-angle lens field of view |
| **Max Forward Speed (`max_speed_mps`)** | `0.68 m/s` | `2.40 m/s` | Calibrated from real test: `30% = 0.27 m/s` (`1.0 m` in `3.7 s`) |
| **Max Reverse Speed (`max_reverse_mps`)** | `0.38 m/s` | `2.00 m/s` | Used for controlled reverse recovery and Micro K-Turn |
| **Speed Curve (`speed_pct → m/s`)** | `(0→0), (5→0), (30→0.27), (60→0.50), (100→0.68)` | Linear `0 → 2.40` | Piecewise nonlinear empirical speed lookup table |
| **Glass-to-Glass Latency (`latency_ms`)** | `170.0–200.0 ms` (~0.20 s) | `0.0 ms` (or `170 ms` in Sim-to-Real mode) | Basis for kinematic pose prediction and early turn-in/braking lead |

---

### 1.2 Network Protocol (UDP / RTSP) & Actuator Calibration
- **RC Car Control Endpoint (UDP):** `172.16.11.1:23458`
- **Live Camera Stream (RTSP):** `rtsp://172.16.11.1/live/ch00_1`
- **Dedicated UDP Heartbeat:** `20 Hz` (`0.05 s`) on its own background thread (never blocked by GUI or CV ticks).
- **Emergency Safety Stop:** Sends `10` consecutive neutral stop packets (`0x80`) spaced `0.02 s` apart.
- **16-Byte UDP Control Packet Layout:**
  - Byte `9`: Steering (`0x80 = 128` nominal center)
  - Byte `10`: Throttle (`0x80 = 128` neutral stop)
  - Byte `11`: Auxiliary (`0x80`)
  - Byte `14`: XOR checksum

#### Asymmetric Two-Stage "Knee" Steering Calibration + Center Trim
Because the physical RC chassis has slight center drift and asymmetric left/right mechanical throw, steering is mapped across two regimes around a trimmed center:
- **`steering_trim = -8`** → Shifts true mechanical center to byte `120` (`0x78`), ensuring `Wheel = 50.0%` tracks dead straight.
- **Normal Driving Zone (`|u| ≤ 0.90`):** `steering_normal_left = 64`, `steering_normal_right = 64` for smooth, fine-grained straightaway and gentle curve control.
- **Full-Lock Knee (`steering_knee_threshold = 0.90`):** Above `90%` steering demand (`Wheel ≤ 5%` or `Wheel ≥ 95%`), output snaps across the knee to full mechanical lock:
  - **`steering_max_left = 127`** (full mechanical left lock)
  - **`steering_max_right = 115`** (`120 + 115 = 235 ≤ 255`, balancing left and right turning diameters)
- **Center Hardware Deadband:** `±3.0%` around `50.0%` eliminates micro-servo jitter on straights.

#### Motor Throttle Calibration (Breakaway Floor & Indoor Traction Ceiling)
- **`throttle_min_move_fwd = 133` (`0x85`):** Measured forward motor breakaway floor (instant launch without stalling).
- **`throttle_max_fwd = 166` (`0xA6`):** Traction-safe indoor forward ceiling preventing spinouts.
- **`throttle_min_move_rev = 123` (`0x7B`):** Measured reverse motor breakaway floor.
- **`THROTTLE_BYTE_MAX_REV = 92` (`0x5C`):** Crisp, safe indoor reverse speed for K-Turn and recovery maneuvers.

---

### 1.3 Saved Field Calibration Profile (`config/default_profile.json`)
```json
{
  "roi_top_ratio": 0.52,
  "sim_roi_top_ratio": 0.52,
  "real_roi_top_ratio": 0.5,
  "real_car_roi_top_ratio": 0.5,
  "adaptive_block_size": 31,
  "adaptive_c_offset": 12.0,
  "polarity_mode": "AUTO",
  "pid_kp": 58.0,
  "pid_ki": 0.2,
  "pid_kd": 3.5,
  "curvature_ff_gain": 8.0,
  "target_cruise_speed_pct": 88.0,
  "max_straight_speed_pct": 95.0,
  "min_curve_speed_pct": 42.0,
  "stanley_heading_gain": 0.44,
  "stanley_cte_gain": 6.6,
  "pure_pursuit_gain": 2.15,
  "steering_trim": -8,
  "steering_max_range": 95,
  "steering_normal_left": 64,
  "steering_normal_right": 64,
  "steering_max_left": 127,
  "steering_max_right": 115,
  "steering_knee_threshold": 0.9,
  "throttle_min_move_fwd": 133,
  "throttle_max_fwd": 166,
  "throttle_min_move_rev": 123,
  "camera_center_offset_pct": 0.0,
  "invert_steering": false,
  "system_latency_ms": 0.0,
  "real_car_latency_ms": 170.0,
  "sim_latency_ms": 0.0,
  "enable_auto_reverse_recovery": false,
  "real_wheelbase_m": 0.04,
  "real_max_straight_speed_pct": 48.0,
  "real_target_cruise_speed_pct": 35.0,
  "real_min_curve_speed_pct": 20.0,
  "real_max_safe_corner_speed_pct": 28.0,
  "rtsp_backend": "auto"
}
```

---

## 2. Zero-Lag Real-Time Video Streaming & Manual Controls

Achieving true **~170–200 ms** glass-to-glass latency (down from `1–3 s` with standard buffered OpenCV capture) relies on:
1. **Direct `ffmpeg_pipe` UDP Subprocess (`src/hardware/frame_grabber.py`):**
   - Zero-buffer FFmpeg flags: `nobuffer+discardcorrupt+genpts`, `probesize=32768`, `analyzeduration=100000`, `flush_packets=1`, `fps_mode=passthrough`, `bufsize=0`.
   - `stderr=DEVNULL` with `-loglevel error` prevents Windows 4 KB pipe deadlocks.
   - Decodes `640×360` `yuv420p` (50% less pipe bandwidth than raw BGR) directly into pre-allocated double buffers.
   - **Zero-Queue Single Latest-Frame Slot:** Any unread older frame is overwritten immediately, guaranteeing the CV pipeline always processes the freshest camera frame (tracking `Age: X ms` and `Dropped` count).
   - Automatic backend fallback chain (`auto`: `ffmpeg_pipe` → `pyav` → `opencv`, `UDP` → `TCP`).
2. **Layout-Independent Instant Manual Controls (`WASD` / Arrows):**
   - Reads Windows **Hardware Scan Codes / Virtual Keys**, so `W/A/S/D/M` work identically regardless of active keyboard layout (English, Hebrew, etc.).
   - Manual commands dispatch directly over UDP without waiting for the next video frame tick.

---

## 3. Color-Agnostic Computer Vision Pipeline (`src/vision/`)

The exact same computer-vision pipeline runs across live RTSP footage, recorded videos, and the interactive simulator:

1. **Separated Horizon Cutoff (`real_roi_top_ratio` vs. `sim_roi_top_ratio`):**
   - Masks out all upper-frame classroom clutter (walls, desks, shoes, chairs, laptops) above the red `ROI HORIZON` line.
   - Calibrating the physical car's low camera horizon never blinds the simulator's higher virtual camera.
2. **100% Color-Agnostic Preprocessing (`preprocessor.py`):**
   - Grayscale + CLAHE + adaptive contrast thresholding (`block_size=31`, `C=12.0`).
   - Automatic polarity detection (`AUTO`): seamlessly identifies **`DARK_ON_LIGHT`** (white, gray, or pink mats with black lines) and **`LIGHT_ON_DARK`** (dark asphalt or F1 tarmac with white lines).
   - **Reference-Patch Surface Isolation:** Builds a live HSV/luma track-surface fingerprint (supporting circular Hue wrap-around on pink foam mats) to reject gray off-mat floor tiles and ceiling glare.
   - **Global Fill for Wide Close-Up Dashes:** Ensures very thick black dashes directly in front of the lens remain solid rather than hollowing out under local box filtering.
3. **Solid-Border "Opaque Wall Occlusion" Mask (`boundary_observer.py`):**
   - Detects continuous **solid road borders** first (left, right, and front-crossing corner walls, bridging specular glare gaps along black marker strokes).
   - Casts upward visibility rays from the bottom of the ROI: **the instant a ray hits a solid border pixel, every pixel above/beyond that wall is zeroed (`0`, rendered red in `CV DEBUG MASK`)**.
   - **Result:** Off-road warning signs, track numbers (`#2`), shoes, and adjacent loops beyond the solid border are 100% erased and can never hijack steering.
   - Sweeping diagonal wall slope protection ensures a sweeping `/` left outer corner wall crossing center never mislabels as a right wall.
4. **Strict Solid-Line Rejection & Bottom-Up Dash Chaining (`lane_tracker.py`):**
   - Rejects continuous outer borders and off-road smudges by perspective-scaled blob geometry.
   - Chains genuine center dashes bottom-up (`P_0 → P_1 → P_2 → ...`) through a tight lateral corridor gate.
   - Requires **at least 2 verified dashes** to determine straight heading/slope (never fabricating fake centerlines between empty walls).
5. **Multi-Zone Slope Analysis & Ground-Plane Homography (`slope_analyzer.py`, `ground_plane.py`, `lane_filter.py`):**
   - Splits ROI into **Near Zone** (`e_near`, `near_slope` for tight lane alignment) and **Far Preview** (`e_far`, `far_slope`, `curvature_delta`, `bend_metric` for early corner anticipation).
   - `dt`-aware `TemporalLaneFilter` rejects 1-frame outlier spikes and smoothly decays confidence during brief dash gaps.
   - Projects tracked lane points onto the metric ground plane (`ground_points`) using the active chassis profile's camera height and HFOV.

---

## 4. 3-Tier Autonomous Control & Formula 1 Cornering (`src/control/`)

### Tier 1 — `DASHED_TRACK` (F1 Racing Line & Predictive Cornering)
1. **Hybrid Stanley + Pure Pursuit + Image-Space PD+FF (`HybridStanleyPurePursuitController`):**
   - Combines normalized image-space PD+FF (`CORE_PD_KP=0.66`, `KD=0.08`, `KF=0.14`) with **Stanley** heading/cross-track terms and speed-adaptive **Pure Pursuit** geometric lookahead.
   - **Straight-Line Anti-Drift Lock:** Soft deadband (`< 3°` slope, `< 0.03` lateral error) + straight center snap (`50.0%`) + 2-frame outlier confirmation.
   - **High-Speed Nyquist Straightaway Damping (`60%–100%` at `0.20 s` latency):** Because a `4 cm` wheelbase car has `~253°/s` yaw authority at full lock, above `0.36 m/s` straightaway `Kp` scales down inversely with speed (to `0.42×`), preventing high-speed zig-zag oscillation.
   - **Speed × Latency Predictive Early Turn-In Lead:** Above `0.45 m/s` on Live RC, far-preview feedforward `Kf` boosts up to `+45%` and turn-in thresholds drop dynamically (`eff_turn_in_far_err` scales from `0.74` down to `0.50`) so steering initiates **~0.20 s before** reaching the corner.
   - **Mid-Turn Corridor Anti-Fighting:** Inside an active corner with safe inner-wall clearance, opposite-sign `e_near` is attenuated (`CORNER_INSIDE_EN_SCALE = 0.12`) so the wheel never straightens back to `50%` mid-arc.
2. **4-Phase Formula 1 Racing Line Planner (`RacingLinePlanner`):**
   - **Phase 1 — `STRAIGHT`:** Dead-center lane tracking (`offset = 0.0`) with full straightaway acceleration.
   - **Phase 2 — `APPROACH_OUTSIDE`:** Controlled outside setup (`0.32`) *only* when not yet outside (`eN < 0.22`) and strictly gated on a clearly visible outer border with safe clearance (Blind-Wall Fail-Safe), paired with proactive Slow-In braking.
   - **Phase 3 — `LATE_APEX_TURN` (Inside-Apex Clipping):** Pulls decisively onto the **inside racing line** (`RACING_LINE_LATE_APEX_OFFSET_RATIO = 0.18`, sustained to `eN = -0.18`) strictly clamped by the inner solid border (while protecting sub-radius hairpins `curv ≥ 0.85` from cutting the entry wall).
   - **Phase 4 — `EXIT_OR_CHAIN` & S-Curve Sacrifice:** Unwinds cleanly to center for Fast-Out acceleration once steering straightens; if an opposite corner is confirmed for 2 consecutive frames (S-Curve), holds the inside exit (= outside entry for Turn 2) and suppresses premature exit acceleration.

### Tier 2 — `BOUNDARY_GUIDED_TURN` (Turn Queue, 100% Full-Lock Hold & Wall Follow)
1. **Multi-Frame Navigation Intent Voter (`NavigationIntentVoter`):** 7-frame consensus window (`STRAIGHT`, `TURN_RIGHT`, `TURN_LEFT`, `LOCK RIGHT`, `LOCK LEFT`) blocking single-frame noise flips.
2. **Predictive Turn Memory Planner (`TurnMemoryPlanner`):** Queues sharp upcoming turns before corner entry and releases only on verified straight exit (`>= 2` straight dashes for `3` frames) or confirmed opposite S-curve.
3. **Continuous `100% / 0%` Full-Lock Hold (`_update_live_full_lock_hold`):**
   - Holds uninterrupted full steering lock through sharp 90° corners and back-to-back 180° hairpins even when dashes momentarily leave camera FOV.
   - **Wrong-Way Lock Immunity:** Consensus `hairpin_dir` resolution (`nav_decision` / `e_far` / `raw_near_slope`) prevents latency yaw subtraction from ever inverting full lock into the wrong direction, backed by an instant Wrong-Way Sanity Flip against blocking walls.
   - **Latency-Anticipated Exit:** Releases full lock cleanly once predicted in-flight yaw rotation aligns with the exit dashes.
   - **Inner-Wall Escape Guard:** When both borders are visible and inner clearance drops below `0.28`, smoothly modulates steering outward to avoid clipping the inside border.

### Tier 3 — `REVERSE_COUNTER_STEER` (Micro K-Turn & Anti-Loop Recovery)
1. **Micro K-Turn Wall Escape:** When nose-to-wall blind (`front_wall_dist ≤ 0.15`, `0` dashes) at full lock (with `Auto-Recovery Reverse` enabled), executes a brisk `0.27 s` counter-steered reverse (`-34%` speed) to pivot the nose into the corner and resume forward immediately.
2. **Anti-Loop Reverse Recovery (`DrivingStateMachine`):** Controlled brisk reverse until `>= 2` dashes re-lock, with progressive backoff (`×1.4`) to prevent forward/reverse loops and automatic `SAFE_STOP` after `3` consecutive off-mat failures.

---

## 5. Speed Control System & `DRIVE SPEED` Master Scaling

### 5.1 Slow-In / Fast-Out & F1 Friction-Circle Physics (`speed_controller.py`)
- **Curvature Speed Law (`v_max = sqrt(a_lat_max / κ)`):** `a_lat_max = 1.25 m/s²` (Real Mini-RC) vs. `3.85 m/s²` (Simulator).
- **Kinematic Braking Window + Latency Margin:** Computes stopping distance including latency travel (`v * latency_sec + 0.045 m` per `100 ms`) and shifts braking triggers up to `0.50×` earlier at high speeds (`≥ 50%`).
- **Pre-Turn Brake Pulse:** Entering a sharp corner from `≥ 56%` speed fires a brief 2-frame braking pulse (`18%`) to shed momentum immediately before turn-in.
- **Friction-Circle Coupling:** Smoothly trades longitudinal speed for lateral grip as steering deflection increases.
- **Full-Lock Tire Scrub Compensation (`+7%`):** Adds `+7%` throttle when `|Wheel - 50| ≥ 42%` (strictly capped by `real_max_safe_corner_speed_pct`) to overcome front-tire scrub on foam mats.
- **Asymmetric Slew Rates:** Instant braking on corner entry (`240%/s`), controlled corner-exit ramp (`52%/s`), and brisk straightaway acceleration (`95%/s` real car, `190%/s` simulator).

### 5.2 Complete `DRIVE SPEED` Master Slider Scaling Table
Moving the single `DRIVE SPEED` slider on Tab 1 (`Control`)—or clicking any of the 4 one-click presets—automatically computes all speed limits for both the real car and simulator:

| `DRIVE SPEED` Setting | Real Car: Cruise | Real Car: Max Straight | Real Car: Min Curve | Real Car: Safe Corner Cap | Simulator (`cruise / str / crv`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Safe Default (`35%`)** | `35%` | `48%` | `24%` | `30%` | `35% / 38% / 18%` |
| **`Slow (40%)`** | `40%` | `55%` | `27%` | `34%` | `40% / 43% / 19%` |
| **Balanced (`45%–50%`)** | `45%–50%` | `62%–69%` | `31%–34%` | `38%–42%` | `45%–50% / 49%–54% / 22%–24%` |
| **Fast (`60%`)** | `60%` | `83%` | `41%` | `51%` | `60% / 65% / 29%` |
| **`Normal (65%)`** | `65%` | `90%` | `44%` | `52%` | `65% / 70% / 31%` |
| **High-Speed Race (`80%`)** | `80%` | **`100%`** | `44%` | **`52%`** (grip-capped!) | `80% / 86% / 38%` |
| **`Fast (85%)`** | `85%` | `100%` | `44%` | `52%` | `85% / 92% / 41%` |
| **`Turbo (100%)`** | `100%` | `100%` | `44%` | `52%` | `100% / 100% / 48%` |

*(In Manual `WASD` mode, the `DRIVE SPEED` slider directly controls manual forward and reverse speed).*

---

## 6. Mission Control GUI, AR HUD & Race Recorder

- **Responsive Full-Screen PyQt6 Layout (`src/gui/`):** ~72% horizontal FPV viewport, zero clipped bottom controls (`RECORD RACE`, `Screenshot`, `EMERGENCY STOP [SPACE / ESC]`) across `1280×720`–`1920×1080` at `125%–150%` Windows DPI scaling.
- **Two Clean Sidebar Tabs:**
  1. **`Control` (Default KISS Tab):** 2D Mini-Map, Race Status & Telemetry (`60 s` timer, laps, best lap, FPS/latency, off-track count, polarity), animated steering wheel & speed gauge, and single `DRIVE SPEED` slider + 4 presets.
  2. **`Advanced Tuning`:** Polarity, ROI horizon, PID (`Kp/Ki/Kd/FF`), asymmetric steering calibration (`Trim`, `Knee`, `Normal/Max L/R`), throttle bounds, latency compensation (`ms`), and JSON profile Save/Load/Defaults.
- **Resolution-Responsive Tesla/Game AR HUD (`src/vision/renderer.py`):**
  - Scales cleanly across `640×360` (Live RC), `640×480` (Simulator), and `1280×720` (recorded videos) with zero overlap between the top-left telemetry card, top-center arrow banner, top-right `CV DEBUG MASK`, and red `ROI HORIZON`.
  - Renders bright **YELLOW** lane centerline, numbered **3D checkpoint spheres** on every dash, near/far slope arrows, and orange solid-border guardrails.
  - **Top Navigation Arrow Banner:** `STRAIGHT` (green), `TURN LEFT/RIGHT` (amber), `LOCK LEFT/RIGHT` (orange) + confidence bar.
  - **`CV DEBUG MASK` Color Legend:**
    - **Dark Blue:** Free drivable corridor inside the track mat.
    - **Bright Cyan:** Detected center dashes and solid road borders.
    - **Red:** Opaque Wall Occlusion mask blocking all floor/clutter beyond the borders.
- **Race Recorder (`src/recorder/`):** Saves synchronized files per run inside `recordings/`:
  - `original_<timestamp>.mp4` (raw camera video)
  - `overlay_<timestamp>.mp4` (annotated AR HUD video)
  - `telemetry_<timestamp>.csv` (`time, frame, wheel, speed`)
  - `diagnostics_<timestamp>.csv` (`time, frame, e_near, e_far, bend_metric, confidence, drive_state, steering, speed`)

---

## 7. Formula 1 Racing Game Simulator & Track Themes (`src/simulation/`)

Implements the exact same `CarInterface` contract as the physical RC car and runs the identical Vision + Control loop:
1. **`F1 Grand Prix Circuit` (Default GUI Theme):**
   - Deep charcoal F1 tarmac, crisp white limits & dashes (`AUTO LIGHT/DARK`), **alternating red-and-white F1 apex rumble kerbs** outside both borders, emerald circuit grass, twilight stadium skybox with grandstands, floodlight towers, and red/white F1 start gantry.
   - **F1 TV Broadcast Bottom-Center Telemetry Pod:** 15-LED RPM shift-light bar (Green → Red → Blue), digital `0–328 KM/H` speedometer, Gear `N / G1–G8`, glowing green **`DRS`** indicator, live **`G-Force`** readout, sector (`S1/S2/S3`), and F1 Purple Personal Best (`PB`).
   - **Sector-Colored 2D Mini-Map:** `S1` (Red), `S2` (Cyan), `S3` (Yellow) with live sector and purple best-lap readout.
   - **Verified Performance:** `11.37 s/lap` (**`5.23 laps/min`**), **`0` off-track violations**.
2. **`White Mat / Black Lines`**, **`Dark Asphalt / White Lines`**, **`High-Contrast Gray`**, **`Pink Mat / Black Lines`** — prove 100% color-agnostic invariance (`0` off-track, `5+` laps/min).
3. **`Pink Track #4 (Real Mini-RC)`:** Real-scale physical digital twin (`4.61 m` perimeter, `11 cm` pink mat, `4.0 cm` wheelbase, `17.8°` steering, `30%` tire scrub, off-road warning sign, and `170 ms` latency).

---

## 8. Setup, Field Calibration & Run Commands (From Scratch)

### Virtual Environment Setup (`.venv`)
```bash
python -m venv .venv
source .venv/Scripts/activate          # Windows (Git Bash)
# .\.venv\Scripts\Activate.ps1         # Windows (PowerShell)
# .venv\Scripts\activate.bat           # Windows (CMD)
# source .venv/bin/activate            # macOS / Linux
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Launch, Calibration, Benchmarks & Tests
```bash
# 1. Launch Mission Control GUI (F1 Simulator / Video File / Live RC Car)
python main.py

# 2. Physical RC Car Field Calibration Wizard (horizon, motor/steer bounds, stopwatch latency)
python scripts/track_setup.py --horizon
python scripts/track_setup.py --hardware
python scripts/track_setup.py --stopwatch

# 3. Run Autonomous Multi-Theme Simulation Benchmark
python scripts/verify_sim_laps.py

# 4. Run Offline Real-Video Evaluation on data/
python scripts/evaluate_video.py

# 5. Run Full Automated Test Suite (249 tests)
pytest -v
```
