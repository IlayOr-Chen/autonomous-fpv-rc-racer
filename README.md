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
- **Dual-Layer Color-Agnostic Vision with HSV Saturation Deviation, Collinear Wall Merging & Solid-Border Opaque Wall Occlusion**: Works on *white mats with black lines*, *dark asphalt mats with white lines*, or *gray tracks* (**64.3–82.6 FPS / 12.11–15.56 ms** on `data/4.mp4`–`8.mp4`):
  - **Luminance + Color-Agnostic Saturation Deviation (`ColorAgnosticPreprocessor`)**: Fuses CLAHE local luminance contrast with band-median HSV saturation deviation (zero hardcoded hues) to detect washed-out/glared markings on glossy floors.
  - **Collinear Glare-Gap Wall Merging, Thin Horizontal Corner-Wall Preservation & Vectorized Opaque Wall Mask (`RoadBoundaryObserver`)**: Preserves foreshortened `1–2 px` horizontal solid outer borders (`19×1` horizontal open-then-close in upper/mid ROI) without merging discrete dashes, bridges glare-fractured outer borders, and applies a sub-millisecond (`0.64 ms`) vectorized `drivable_corridor_mask` that erases everything beyond solid walls (`#2`, classroom clutter, adjacent loops) strictly BEFORE dash extraction.
  - **Lowered Live-RC Red Horizon (`real_car_roi_top_ratio = 0.61`) & Sequential Dash-Chain Continuity (`BottomUpLaneTracker`)**: Automatically lowers the red ROI horizon when connected to the upward-pitched physical RC camera to chop off stairs, backpacks, blue mat edges, and upper `#2`, while enforcing perspective area consistency, previous-slope continuity, and strict Near-PID gating (`NEAR_PID_ZONE_RATIO = 0.54`).
- **Asymmetric Two-Stage "Knee" Steering & Traction-Capped Hardware Calibration**: Calibrated independently for real RC asymmetry (`steering_normal_left = 62`, `steering_normal_right = 64` for calm straightaways up to `90%` deflection, snapping sharply to `steering_max_left = 127` / `steering_max_right = 96` past the `0.90` knee to unlock tight ~14 cm hairpins), paired with traction-aware throttle (`0x8E..0xA6`), instant `0% -> 0x80` neutral braking, and race-smart `enable_auto_reverse_recovery = False` default.
- **Active `170 ms` Latency Compensation, Streamlined 3-Tier Control & Fast S-Turn Reversal**:
  1. **Priority 1 — `DASHED_TRACK` (`near_dashed_valid == True`)**: Source-aware `LatencyCompensator` (`170 ms` auto-enabled on Live RC, `0 ms` on ideal sim), normalized image-space PD blended with speed-adaptive lookahead, 2-frame S-turn lock reversal, 3-frame straight-line dropout grace, and proactive front-wall slowdown.
  2. **Priority 2 — `BOUNDARY_GUIDED_TURN` (`near_dashed_valid == False` & `boundary_visible == True`)**: Dual-border corridor centering or hairpin wall-follow with inside-cut/wall-collision guard releasing stale turn-commitment latches up to **TRUE `0.0%`/`100.0%` full lock**.
  3. **Priority 3 — `REVERSE_COUNTER_STEER` (opt-in for live racing, active in simulation)**: Brisk counter-steered recovery exiting immediately once solid borders or near dashes reappear.
- **Sim-to-Real Fidelity Simulator (`realistic_mode=True`)**: Injects `170 ms` FIFO command latency + deterministic overhead glare, sensor noise, and `±2 px` camera vibration jitter — proving **2 full laps (`23.33 s` best, `0.127 m` CTE, `0` off-track)** under real-world hardware degradation.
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
Starts directly in the **Interactive Multi-Theme FPV Simulator** (`White Mat / Black Lines`, `Dark Asphalt / White Lines`, `High-Contrast Gray`) with a responsive 72%/28% layout, live Tesla-style AR overlay, **Control** tab (2D mini-map, steering/speed gauges, Master `DRIVE SPEED` slider + 4 presets), **Advanced Tuning** tab (hover-tooltip PID & vision sliders), and one-click Race Recording.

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
Runs full 60-second headless autonomous races on `White Mat / Black Lines`, `Dark Asphalt / White Lines`, and `High-Contrast Gray` at **Default** and **Turbo (100%)** speeds, plus a **Sim-to-Real (`170 ms` actuation latency + glare + noise + vibration)** race (verifying `>= 1` full lap `< 60s` with `0` off-track violations across all 7 races), and an automated off-track reverse recovery check, saving snapshots to `tmp_debug/sim/`:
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
```

### 7. Automated Test Suite (`pytest`)
Runs all **175** unit, process-isolated grabber & freshness gate, decoupled driving engine, dual-layer vision (HSV saturation deviation + thin horizontal corner-wall preservation + lowered Live-RC red horizon + collinear broken-border merging + vectorized Solid-Border Opaque Wall Occlusion + Near-PID Gate), 3-tier control (active `170 ms` latency compensation, fast S-turn reversal, straight dropout grace, wall-collision/inside-cut guard), asymmetric two-stage knee UDP protocol, Sim-to-Real `170 ms + Noise` simulation, async recorder, offscreen GUI, and integration tests across 10 test modules:
```bash
pytest -v
```

---

## Hardware Protocol Summary

- **Live Video**: `rtsp://172.16.11.1/live/ch00_1` (process-isolated `IsolatedStreamGrabber` + `350 ms` freshness gate)
- **UDP Control Target**: `172.16.11.1:23458`
- **16-Byte Base Packet**: `ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99`
  - **Byte 9 (Steering)**: Asymmetric two-stage **knee curve** around `0x80 + steering_trim` (`±12`-byte deadzone jump outside `±1%` center deadband): normal range `62` Left / `64` Right up to `90%` deflection (`steering_knee_threshold = 0.90`), sharply expanding to `127` Left (`0x01`) / `96` Right (`0xE0`) in the final `10%` for ~14 cm hairpins (safely clamped `[0, 255]`, optional `invert_steering`).
  - **Byte 10 (Throttle)**: `0x80` = instant neutral braking/stop (`0%`), traction-calibrated `[0x8E, 0xA6]` = forward `(0%, 100%]` (no corner stall, no wheel slip), `[0x75, 0x5C]` = brisk reverse `[-1%, -100%]`.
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

---

## Verified Performance & Results Summary

All **11 Ex4 assignment requirements** are implemented, documented, and programmatically verified (**175/175 `pytest` tests passing**, **0 docstring errors**, **0 unused imports**, **0 magic numbers** across **62** Python files).

### Multi-Theme Autonomous Simulation (60-Second Races — Default, Turbo 100% & Sim-to-Real `170 ms + Noise`)
| Track Theme (Profile) | Auto Polarity | Laps in 60s | Best Lap | Mean CTE | Off-Track | Avg FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `White Mat / Black Lines [Default]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **18.23 s** | **0.139 m** | **0** | **47.7** |
| `Dark Asphalt / White Lines [Default]` | `LIGHT_LINES_ON_DARK_ROAD` | **3** | **18.10 s** | **0.136 m** | **0** | **50.4** |
| `High-Contrast Gray [Default]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **18.07 s** | **0.132 m** | **0** | **51.4** |
| `White Mat / Black Lines [Turbo 100%]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **17.53 s** | **0.136 m** | **0** | **51.7** |
| `Dark Asphalt / White Lines [Turbo 100%]` | `LIGHT_LINES_ON_DARK_ROAD` | **3** | **17.73 s** | **0.141 m** | **0** | **53.3** |
| `High-Contrast Gray [Turbo 100%]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **17.53 s** | **0.137 m** | **0** | **52.9** |
| `White Mat [Sim-to-Real 170ms+Noise]` | `DARK_LINES_ON_LIGHT_ROAD` | **2** | **23.33 s** | **0.127 m** | **0** | **14.3** |

- **Off-Track & Tier-3 `REVERSE_COUNTER_STEER` Recovery**: **PASS** (verified in `scripts/verify_sim_laps.py`, `tests/test_control_loop.py`, and `tests/test_simulation.py`).
- **Sim-to-Real Fidelity (`170 ms` Actuation Delay + Glare/Noise/Jitter) & Turbo (100%) Proof**: **PASS** (`0` off-track violations across all 7 races).

### Real RC Car FPV Evaluation (`data/4.mp4`–`8.mp4`) & Latency Benchmarks
| Metric | Before Overhaul | After Full 7-Pillar Overhaul |
| :--- | :---: | :---: |
| **Manual Keypress → UDP Dispatch** | Multi-second lag + auto-repeat STOP spam | **`0.058 ms` mean (`0.958 ms` max), 0 spam** |
| **720p Solid-Border Wall Mask Runtime** | Python loop bottleneck | **`0.64 ms` mean (`1.62 ms` full observer)** |
| **Real FPV Videos (`data/4–8.mp4`, 5,268 frames)** | 38 mid-turn flips, ~61 FPS | **`12.11–15.56 ms` (`64.3–82.6 FPS`), `0` flips, `90.1%–98.2%` track** |
| **Beyond-Wall / Far-Only Locks (`recordings/`)** | 95 / 118 false locks | **30 (-68.4%) / 19 (-83.9%) false locks** |
| **Sim-to-Real (`170 ms` Delay + Glare + Noise)** | Untested / clipped corners | **2 clean laps (`23.33 s`, `0.127 m` CTE, `0` off-track)** |

See [docs/BENCHMARK.md](docs/BENCHMARK.md), [docs/TESTING.md](docs/TESTING.md), and [docs/RESULTS.md](docs/RESULTS.md) for complete tables, calibration methodology, traceability matrix, and lessons learned.
