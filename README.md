# Autonomous FPV RC Racer — Ex4: The Amazing Race

> **Real-Time Autonomous Control of a Mini WiFi FPV RC Car (No Human in the Loop)**  
> Ariel University — Introduction to Software Engineering (Assignment 4)  
> Authors: **Ilay** & **Roie**

---

## What Is This Project? (KISS & Fun)

Imagine shrinking a self-driving Tesla down to the size of your hand and putting it on a racing mat!  
Our mini WiFi RC car streams live First-Person View (FPV) video from a tiny bumper-level camera directly to a laptop over WiFi. Our Python autopilot watches that live video, figures out where the road is **regardless of the mat color**, calculates how sharp the next turn is, and sends steering & speed commands back to the car **20 times per second** — completing as many laps as possible in **60 seconds** without ever leaving the track.

And if you don't have the physical car on your desk right now? No problem! You can launch the built-in **Interactive FPV Track Simulator** (with white, dark asphalt, and gray tracks) or replay **real RC car FPV videos** from `data/` using the exact same Tesla-style Autopilot Dashboard.

---

## Key Highlights

- **Process-Isolated Zero-Lag Video Acquisition (`IsolatedStreamGrabber`) & Frame Freshness Gate**: Decouples live RTSP/UDP H.264/MJPEG decoding into a Windows `spawn`-safe background OS process (`multiprocessing`, bounded `Queue(maxsize=1)`, `atexit` zero-orphan cleanup) so video decoding NEVER holds the main Python GIL. Pairs `OPENCV_FFMPEG_CAPTURE_OPTIONS` (`rtsp_transport;udp|fflags;nobuffer|flags;low_delay|max_delay;0` + automatic TCP fallback) and `CAP_PROP_BUFFERSIZE=1` with an explicit **Frame Freshness Gate** (`max_frame_age_ms = 350 ms`, `read_fresh()`, `stale_frames_dropped`) so the autopilot never steers on stale video.
- **Dedicated Real-Time Driving Engine (`AutonomousEngineLoop`) Decoupled from PyQt6 GUI**: Runs the full `Grab Fresh Frame -> Vision -> Autopilot -> UDP -> Async Recording` pipeline in its own background thread off the PyQt6 main event loop, publishing immutable `EngineDisplaySnapshot` frames behind a microsecond lock. PyQt6 repaints lightly (~25 Hz), and manual `W/A/S/D` & `EMERGENCY STOP` dispatch UDP directly in **`< 1 ms`** (`0.058 ms` mean) with zero Windows key auto-repeat `STOP` spam and zero duplicate packet flooding.
- **Full-Resolution 640px Color-Agnostic Vision for Neutral & Colored Mats (White, Dark, Gray, Pink Track #4) (`src/vision/`)**: Runs at **`5.84–7.63 ms` (`131–171 FPS` headless)** with separated `sim_roi_top_ratio` (`0.52`) vs. `real_roi_top_ratio` (`0.583`) horizons so field-calibrating the real camera never blinds simulator lookahead:
  - **Background-Color-Agnostic `(H, S, V)` Reference-Patch Isolation (`ColorAgnosticPreprocessor`)**: Segments neutral mats (White/Dark/Gray) AND saturated colored mats (e.g., Pink Track #4 with circular `179 ↔ 0` hue wraparound, skipping saturation-deviation glare artifacts on colored mats) while failing closed off-mat and rejecting warm wood/beige floors (`H ∈ [10, 55]`).
  - **Curved Hairpin Polyline Tracking, Glare-Sealed Collinear Bridging & Opaque Wall Occlusion (`RoadBoundaryObserver`)**: Replaces straight-line rejection with row-by-row curved polyline `x(y)` tracing + 2nd-order quadratic smoothness validation so 90°/180° hairpins never drop out; bridges specular glare gaps across off-center borders and erases everything beyond solid borders (`#2`, corner numbers `20`, off-road camel warning signs) strictly BEFORE dash extraction.
  - **Strict Corridor-Gated Bottom-Up Dash Chaining & Bounded Dual-Border Lane Width (`BottomUpLaneTracker`)**: Rejects any candidate blob outside tracked left/right solid borders or beyond lateral corridor limits, preserves curved-chain slope hints across brief 1-frame inter-dash blinks, and updates dynamic lane-width EMA strictly within `[0.65×, 1.50×]` only when BOTH solid borders are simultaneously visible.
- **Real-Car vs. Simulator `ChassisKinematicsProfile` Separation & Smooth Asymmetric Knee Calibration**: Strictly separates measured physical mini-car dimensions (`REAL_CHASSIS_PROFILE`: `4.0 cm` wheelbase, `17.8°` max steer from `28 cm` left / `32 cm` right turning diameters, `3.0 cm` lens height, `10.0 cm` average lane width with dynamic EMA adaptation, piecewise nonlinear speed curve anchored at `0.27 m/s @ 30%`, and grip-safe `48% / 35% / 20% / 28%` default speeds) from simulator scale (`SIM_CHASSIS_PROFILE`), reduces `STEERING_HARDWARE_DEADZONE_JUMP` to `±2` with a smooth `3.0%` center deadband, and calibrates balanced asymmetric knee steering (`steering_trim = -8`, `steering_normal_left = 64`, `steering_normal_right = 64`, expanding to `127 / 115` past `90%`) + measured traction throttle (`0x85..0xA6` fwd, `0x7B` rev floor).
- **Unified Image-Space PD+FF Core, Corner Inner-Edge Protection & Hardened 3-Tier Control**:
  1. **Priority 1 — `DASHED_TRACK` (`near_dashed_valid == True`)**: Single unified Image-Space Normalized PD + speed-adaptive Feedforward core with Corner Inner-Edge Protection (anti-swing-out hold + inner-apex cap), single-layer kinematic `170 ms` latency compensation (no double gain damping), 3-frame trusted (`conf >= 0.50`) temporal relock with velocity decay on reject, derivative reset on every state/tier transition, and trusted-only anti-stall floor.
  2. **Priority 2 — `BOUNDARY_GUIDED_TURN` (`near_dashed_valid == False` & `boundary_visible == True`)**: Dual-border corridor centering or hairpin wall-follow with proportional inside-overshoot recovery and **TRUE `0.0%`/`100.0%` full lock**.
  3. **Priority 3 — `REVERSE_COUNTER_STEER` (opt-in for live racing, active in simulation)**: Brisk counter-steered recovery exiting cleanly once solid borders or near dashes reappear.
- **Sim-to-Real Fidelity Simulator (`realistic_mode=True`)**: Injects `170 ms` FIFO command latency + deterministic overhead glare, sensor noise, and `±2 px` camera vibration jitter — proving **2 full laps (`23.37 s` best, `0.168 m` CTE, `0` off-track)** under real-world hardware degradation.
- **Field Calibration Wizard (`scripts/track_setup.py`), Game-Style AR HUD & Full Race Recorder**: Calibrate horizon (`--horizon`) and asymmetric knee/motor floors (`--hardware`) directly into `config/default_profile.json`, render glowing checkpoint circles + `STATE`/`NEXT` badges on a responsive 72%/28% PyQt6 dashboard, and capture `original_<ts>.mp4`, `overlay_<ts>.mp4`, `telemetry_<ts>.csv` (`time,frame,wheel,speed`), and `diagnostics_<ts>.csv`.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Sources["Input Sources (Unified Pipeline)"]
        SIM["Interactive FPV Simulator<br/>(White / Dark / Gray Mats)"]
        VID["Recorded FPV Videos<br/>(data/*.mp4)"]
        RTSP["Live RC Car Camera<br/>(LatestFrameGrabber RTSP)"]
    end

    subgraph Vision["Color-Agnostic Vision (src/vision)"]
        PRE["ROI Crop + CLAHE +<br/>Auto Polarity + Road Mask"]
        TRK["Pure Dashed-Line Tracker<br/>(Blob Filter + Bottom-Up Chain)"]
        SLP["Near/Far Segment Slope &<br/>Curvature Estimator"]
    end

    subgraph Control["Autopilot Control (src/control)"]
        PID["Near-Slope Dominant +<br/>Turn Commitment (Wheel 0-100%)"]
        SPD["Slow-In / Fast-Out 3-Phase<br/>Speed & Recovery FSM"]
    end

    subgraph Actuators["CarInterface (Strategy Pattern)"]
        SIM_ACT["SimCarInterface<br/>(Bicycle Kinematics)"]
        UDP_ACT["RCCarDriver<br/>(16-byte UDP @ 20Hz + XOR)"]
    end

    subgraph UI["Mission Control & Recording"]
        GUI["Tesla Autopilot GUI<br/>(PyQt6 + AR Overlay)"]
        REC["Race Recorder<br/>(Raw + Overlay MP4 + CSV)"]
    end

    Sources --> PRE --> TRK --> SLP --> PID
    SLP --> SPD
    PID --> Actuators
    SPD --> Actuators
    SLP --> GUI
    PID --> GUI
    SPD --> GUI
    GUI --> REC
```

---

## Quick Start & Setup (`.venv` Virtual Environment)

### 1. Prerequisites
- **Python 3.10+** (verified on Python 3.15)
- **Git**

### 2. Clone & Set Up a Virtual Environment (`.venv`)

Always install dependencies inside an isolated `.venv` virtual environment so your system Python stays clean.

**a. Clone the repository and enter the project folder:**
```bash
git clone https://github.com/IlayOr-Chen/autonomous-fpv-rc-racer.git
cd autonomous-fpv-rc-racer
```

**b. Create the virtual environment:**
```bash
python -m venv .venv
```

**c. Activate `.venv` (pick the command for your terminal):**

| Platform / Terminal | Activation Command |
| :--- | :--- |
| **Windows — Git Bash** | `source .venv/Scripts/activate` |
| **Windows — PowerShell** | `.\.venv\Scripts\Activate.ps1` |
| **Windows — Command Prompt (CMD)** | `.venv\Scripts\activate.bat` |
| **macOS / Linux** | `source .venv/bin/activate` |

> **PowerShell tip:** If Windows PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and retry `.\.venv\Scripts\Activate.ps1`.

*(You should now see `(.venv)` at the start of your terminal prompt.)*

**d. Upgrade `pip` and install project dependencies:**
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**e. Exit the virtual environment when finished:**
```bash
deactivate
```

---

## How to Run (By Use Case)

Make sure your `.venv` is activated before running any command below.

### 1. Launch Mission Control GUI (Simulator, Video Replay & Live RC)
```bash
python main.py
```
Starts directly in the **Interactive Multi-Theme FPV Simulator** (`White Mat / Black Lines`, `Dark Asphalt / White Lines`, `High-Contrast Gray`, `Pink Mat / Black Lines`, `Pink Track #4 (Real Mini-RC)` digital twin, and `F1 Grand Prix Circuit`) with a responsive 72%/28% layout, live Tesla-style AR overlay, **Control** tab (2D mini-map, steering/speed gauges, Master `DRIVE SPEED` slider + 4 presets), **Advanced Tuning** tab (hover-tooltip PID & vision sliders), and one-click Race Recording.

### 2. Live RC Car Mode (Physical Mini WiFi FPV Car)
Before driving the physical car, follow this 3-step pre-flight checklist:
1. **Power on** the mini WiFi FPV RC car and place it centered inside the track lane.
2. **Connect your laptop** to the RC car's WiFi access point (`172.16.11.1`).
3. Run `python main.py`, choose **`Live RC Car (RTSP/UDP)`** in the top **SOURCE** dropdown (starts safely in **`MANUAL`** mode), and press **`M`** (or click **MODE**) when ready for hands-free **`AUTONOMOUS`** driving.

### 3. Keyboard Controls (Simulation & Live RC Car)
| Key | Action |
| :--- | :--- |
| `W` / `Up` | Accelerate forward (Manual Mode) |
| `S` / `Down` | Reverse / slow down (Manual Mode) |
| `A` / `Left` | Steer Left (Manual Mode) |
| `D` / `Right` | Steer Right (Manual Mode) |
| `M` | Toggle **AUTONOMOUS** / **MANUAL** mode |
| `SPACE` / `ESC` | **EMERGENCY STOP** (immediate 10x stop+center UDP safety packets) |

### 4. Offline Real Video Evaluation (`data/`)
Place recorded FPV videos (`.mp4`, `.avi`, `.mov`, or `.mkv`) inside `data/` (see [data/README.md](data/README.md)), then either replay them inside `python main.py` (**SOURCE → `Video File (data/)`**) or run headless batch evaluation:
```bash
# Evaluate all videos in data/ and save diagnostic overlays to tmp_debug/eval/
python scripts/evaluate_video.py

# Evaluate a single specific video file
python scripts/evaluate_video.py --path data/4.mp4

# Customize how many diagnostic overlay frames are exported per video (default: 6)
python scripts/evaluate_video.py --samples 4
```

### 5. Autonomous Simulation Benchmark (Default, Turbo 100% & Sim-to-Real `170 ms + Noise`)
Runs full 60-second headless autonomous races on all **4 standard color themes** (`White Mat / Black Lines`, `Dark Asphalt / White Lines`, `High-Contrast Gray`, and `Pink Mat / Black Lines`) at **Default** and **Turbo (100%)** speeds, plus a **Sim-to-Real (`170 ms` actuation latency + glare + noise + vibration)** race (verifying `>= 1` full lap `< 60s` with `0` off-track violations across all **9 races**), and an automated off-track reverse recovery check, saving snapshots to `tmp_debug/sim/`:
```bash
python scripts/verify_sim_laps.py
```

### 6. Field Calibration Wizard (`scripts/track_setup.py`)
Calibrate the useless-height horizon cutoff from `data/` videos or run the ~2-minute live RC car asymmetric knee steering, traction floor/ceiling (`0x8E..0xA6`), trim, and RTSP latency probe (persisting directly to `config/default_profile.json`):
```bash
# Auto-calibrate horizon cutoff row y & roi_horizon_ratio from data/ recordings
python scripts/track_setup.py --horizon

# Interactive live RC car calibration (motor floors/cap, asymmetric knee & trim, RTSP latency; 10x stop safety)
python scripts/track_setup.py --hardware

# Side-by-side millisecond stopwatch + live RC camera feed to measure exact glass-to-glass latency
python scripts/track_setup.py --stopwatch
```

### 7. Automated Test Suite (`pytest`)
Runs all **258** unit, Ex1 fault-injection/data-validation (`RaceRecorder` OOB/NaN/negative-speed/monotonicity sanitization, `TeslaOverlayRenderer` & `ColorAgnosticVisionPipeline` malformed/NaN frame resilience, `ProfileManager` corrupted-JSON fallback), pluggable zero-buffer RTSP (`pyav`/`yuv420p` `ffmpeg_pipe`/`opencv` + SharedMemory double-buffer + `150 ms` freshness gate), real-vs-sim `ChassisKinematicsProfile` & horizon separation (`sim_roi_top_ratio=0.52` vs `real_roi_top_ratio=0.50`), decoupled driving engine, 640px colored-mat / curved-hairpin / F1 4-phase racing-line cornering, smooth deadzone asymmetric knee UDP protocol, Sim-to-Real `170 ms + Noise` & `F1 Grand Prix Circuit` simulation, async recorder, offscreen GUI, and integration tests across **11** test modules:
```bash
pytest -v
```

---

## Hardware Protocol Summary

- **Live Video**: `rtsp://172.16.11.1/live/ch00_1` (process-isolated `IsolatedStreamGrabber` with zero-copy SharedMemory double-buffer seqlock, pluggable single-threaded `pyav` / `ffmpeg_pipe` / hardened `opencv` RTSP backends (`rtsp_backend: "auto"`), and `350 ms` freshness gate)
- **UDP Control Target**: `172.16.11.1:23458`
- **16-Byte Base Packet**: `ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99`
  - **Byte 9 (Steering)**: Asymmetric two-stage **knee curve** around `0x80 + steering_trim` (`trim = -8`, center `120`) with smooth `±2`-byte deadzone offset outside `±3.0%` center deadband (eliminating harsh straightaway center-step zig-zags): balanced normal range `64` Left / `64` Right up to `90%` deflection (`steering_knee_threshold = 0.90`), sharply expanding to `127` Left / `115` Right (`120 + 115 = 235 <= 255`) in the final `10%` for tight hairpins (safely clamped `[0, 255]`, optional `invert_steering`).
  - **Byte 10 (Throttle)**: `0x80` = instant neutral braking/stop (`0%`), measured traction-calibrated `[0x85, 0xA6]` = forward `(0%, 100%]` (`0x85 = 133` breakaway floor, `0xA6 = 166` ceiling), `[0x7B, 0x5C]` = brisk reverse `[-1%, -100%]`.
  - **Byte 14 (Checksum)**: `packet[9] ^ packet[10] ^ packet[11]`.
- **Heartbeat & Deduplication**: Dedicated 20 Hz (`0.05 s`) UDP heartbeat thread maintains steady state while immediate dispatch fires `< 1 ms` ONLY on packet changes (eliminating UDP flooding).
- **Safety Shutdown**: Sends 10 consecutive stop+center packets on exit, error, or emergency stop.

---

## Repository Structure

```text
autonomous-fpv-rc-racer/
├── config/default_profile.json   # Tunable vision & PID preset
├── data/                         # Local FPV test videos (gitignored; see data/README.md)
├── docs/
│   ├── SRS.md                    # Formal Software Requirements Specification
│   ├── SIMULATION_REVIEW.md      # Technical comparison of FPV simulators
│   ├── BENCHMARK.md              # Tuning methodology & benchmark metrics
│   ├── TESTING.md                # Separate Testing Strategy & Test Plan
│   └── RESULTS.md                # Final performance results & lessons learned
├── scripts/                      # Headless real-video & simulator verification scripts
├── src/
│   ├── config/                   # Centralized settings (ZERO magic numbers) & JSON profiles
│   ├── hardware/                 # CarInterface, 16-byte UDP protocol, LatestFrameGrabber
│   ├── vision/                   # Color-agnostic preprocessing, strip tracker, slope & AR HUD
│   ├── control/                  # Hybrid Stanley + Pure Pursuit, Slow-In/Fast-Out & Recovery FSM
│   ├── simulation/               # Multi-theme FPV track simulator + 2D mini-map
│   ├── recorder/                 # Synchronized raw/overlay MP4 + CSV race recorder
│   └── gui/                      # PyQt6 Tesla-style Mission Control Dashboard
└── tests/                        # Automated pytest suite
```

---

## Documentation Index

| Document | Purpose |
| :--- | :--- |
| [docs/SRS.md](docs/SRS.md) | Formal Software Requirements Specification (FR, NFR, Architecture, Interfaces) |
| [docs/SIMULATION_REVIEW.md](docs/SIMULATION_REVIEW.md) | Technical comparison of 5 RC/FPV simulation platforms |
| [docs/BENCHMARK.md](docs/BENCHMARK.md) | Parameter calibration workflow & quantitative benchmark metrics |
| [docs/TESTING.md](docs/TESTING.md) | Formal testing strategy, automated coverage matrix & manual demo checklist |
| [docs/RESULTS.md](docs/RESULTS.md) | Final race performance, lap statistics & lessons learned |
| [docs/CAR_MASTER_SPEC_AND_FEATURES.md](docs/CAR_MASTER_SPEC_AND_FEATURES.md) | Complete end-to-end car tuning specification & feature reference |

---

## Verified Performance & Results Summary

All **11 Ex4 assignment requirements** are implemented, documented, and programmatically verified (**258/258 `pytest` tests passing**, **0 docstring errors**, **0 unused imports**, **0 nested imports**, **0 missing type hints**, and **0 magic numbers** across **66** Python files).

### Multi-Theme Autonomous Simulation (60-Second Races — Default, Turbo 100% & Sim-to-Real `170 ms + Noise`)
*(Theoretical flat-out physics lower bound: `22.90 m / 2.40 m/s = 9.54 s/lap` = `6.29 laps/min`. Our F1 curvature-limited + kinematic-braking + friction-circle controller achieves **5.31–5.64 laps/min** with strictly **`0` off-track violations** across all 9 benchmark races!)*

| Track Theme (Profile) | Auto Polarity | Laps in 60s | Best Lap (LPM) | Mean CTE | Off-Track | Avg FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `White Mat / Black Lines [Default]` | `DARK_LINES_ON_LIGHT_ROAD` | **5** | **11.07 s (`5.42 LPM`)** | **0.112 m** | **0** | **32.6** |
| `Dark Asphalt / White Lines [Default]` | `LIGHT_LINES_ON_DARK_ROAD` | **5** | **11.30 s (`5.31 LPM`)** | **0.115 m** | **0** | **33.9** |
| `High-Contrast Gray [Default]` | `DARK_LINES_ON_LIGHT_ROAD` | **5** | **11.10 s (`5.41 LPM`)** | **0.110 m** | **0** | **37.6** |
| `Pink Mat / Black Lines [Default]` | `DARK_LINES_ON_LIGHT_ROAD` | **5** | **11.03 s (`5.44 LPM`)** | **0.110 m** | **0** | **41.9** |
| `White Mat / Black Lines [Turbo 100%]` | `DARK_LINES_ON_LIGHT_ROAD` | **5** | **10.67 s (`5.62 LPM`)** | **0.114 m** | **0** | **42.3** |
| `Dark Asphalt / White Lines [Turbo 100%]` | `LIGHT_LINES_ON_DARK_ROAD` | **5** | **10.70 s (`5.61 LPM`)** | **0.113 m** | **0** | **42.1** |
| `High-Contrast Gray [Turbo 100%]` | `DARK_LINES_ON_LIGHT_ROAD` | **5** | **10.63 s (`5.64 LPM`)** | **0.113 m** | **0** | **41.9** |
| `Pink Mat / Black Lines [Turbo 100%]` | `DARK_LINES_ON_LIGHT_ROAD` | **5** | **10.77 s (`5.57 LPM`)** | **0.110 m** | **0** | **42.2** |
| `White Mat [Sim-to-Real 170ms+Noise]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **17.63 s (`3.40 LPM`)** | **0.108 m** | **0** | **12.2** |

- **Off-Track & Tier-3 `REVERSE_COUNTER_STEER` Recovery**: **PASS** (verified in `scripts/verify_sim_laps.py`, `tests/test_control_loop.py`, and `tests/test_simulation.py`).
- **Sim-to-Real Fidelity (`170 ms` Actuation Delay + Glare/Noise/Jitter) & Turbo (100%) Proof**: **PASS** (`0` off-track violations across all **9** races, plus `F1 Grand Prix Circuit` & `Pink Track #4 (Real Mini-RC)` verified in `tests/test_simulation.py`).

### 640px Vision, Curved Borders, Colored Mats & Zero-Lag RTSP Benchmarks
| Metric | Before Overhaul | After Unified Curved-Border, Colored-Mat & Zero-Lag Upgrade |
| :--- | :---: | :---: |
| **Manual Keypress → UDP Dispatch** | Multi-second lag + auto-repeat STOP spam | **`0.058 ms` mean (`0.958 ms` max), 0 spam** |
| **Hairpin Recording (`154419`, 1,067 frames)** | `78.4%` dual borders / `83.3%` near dash / `0.7%` low-conf | **`90.4%` dual borders (+12.0%) / `95.1%` near dash (+11.8%) / `0.0%` low-conf (`5.84 ms`)** |
| **1280×720 Live Footage (`3,083` frames)** | `9.96 ms` (`100.4 FPS`) + jagged borders | **`7.63 ms` (`131.1 FPS`)** (`-46.1%` weird borders, `-48.9%` border jumps) |
| **Colored Mat + Off-Road Sign (`Pink Track #4`)** | Neutral-only isolation / glare-split border leaks | **Circular `(H,S,V)` isolation + glare-sealed collinear walls + strict corridor bound** |
| **Zero-Buffer Live RTSP Backend (`auto`)** | OpenCV multi-thread H.264 buffer (~1 s) | **Single-threaded `PYAV-UDP` (`thread_count=1`) + SharedMemory + `--stopwatch`** |
| **Sim-to-Real (`170 ms` Delay + Glare + Noise)** | Untested / clipped corners | **2 clean laps (`23.03 s`, `0.170 m` CTE, `0` off-track, `33.1 FPS`)** |

See [docs/BENCHMARK.md](docs/BENCHMARK.md), [docs/TESTING.md](docs/TESTING.md), and [docs/RESULTS.md](docs/RESULTS.md) for complete tables, calibration methodology, traceability matrix, and lessons learned.
