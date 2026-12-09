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

- **Dual-Layer Color-Agnostic Vision (Pure Dashed Center + `RoadBoundaryObserver`)**: Works on *white mats with black lines*, *dark asphalt mats with white lines*, or *gray tracks*. Runs at `320px` working width (**10.07–14.24 ms latency, 70.2–99.3 FPS** on CPU):
  - **Primary Layer**: Pure bottom-up dashed center-line tracker rejecting solid outer borders, horizontal track-end edges, handwritten `#2` mat text (Pick's-theorem solidity & solid-border wall blocking), bare-floor smudges (peak local contrast), tile grout, and shoes, mapped to flat 2D ground meters via `GroundPlaneProjector` + `TemporalLaneFilter`.
  - **Secondary Layer (`RoadBoundaryObserver`)**: Observes solid outer road borders strictly separately (`boundary_visible`, `boundary_side`, `boundary_x_norm`, `boundary_slope`, `boundary_margin`) without ever pulling the bright **YELLOW** center trajectory, rendering them lightly as distinct guardrail wall indicators.
- **Ultra-Low-Latency RTSP Grabber & 58+ FPS Decoupled Control Loop**: `LatestFrameGrabber` configures `OPENCV_FFMPEG_CAPTURE_OPTIONS` (`rtsp_transport;udp|fflags;nobuffer|flags;low_delay|max_delay;0`, with automatic TCP fallback) strictly before opening `VideoCapture`, sets `CAP_PROP_BUFFERSIZE=1`, drains via `cap.grab()`/`cap.retrieve()`, exposes live `frame_age_ms` to HUD and `LatencyCompensator`, and pairs with a `16 ms` (`~60 Hz`) control loop decoupled from `40 ms` (`~25 Hz`) GUI repaints + threaded async `RaceRecorder` (**58.2 FPS** live `1280×720` replay with active dual-MP4 recording).
- **3-Tier Autonomous Control Strategy (`DASHED_TRACK` → `BOUNDARY_GUIDED_TURN` → `REVERSE_COUNTER_STEER`)**:
  1. **Tier 1 — `DASHED_TRACK`**: Near-Field PID + curvature-adaptive Pure Pursuit blend (`0%` on dead-straights, smoothly ramping on curves), straight-line anti-drift EMA lock with 2-frame outlier confirmation, and continuous `TurnMemoryPlanner` turn queuing.
  2. **Tier 2 — `BOUNDARY_GUIDED_TURN`**: When dashes exit the narrow FOV mid-corner, combines the remembered turn direction with the visible solid outer border guardrail — steering decisively up to **TRUE `0.0%`/`100.0%` full lock** without crossing the wall or flipping opposite, and releasing smoothly back to `DASHED_TRACK` when `>= 2` centered dashes return.
  3. **Tier 3 — `REVERSE_COUNTER_STEER`**: Extreme fallback ONLY when neither dashes nor solid borders are visible; pauses 1–2 ticks, reverses briskly with counter-steering, and exits forward immediately once **EITHER** a solid border OR dashes reappear (with anti-oscillation cooldown).
- **Field Calibration Wizard (`scripts/track_setup.py`), Hardware Deadzone Calibration & Emergency Stop**: Calibrate horizon cutoff (`--horizon`) and live RC motor floors (`throttle_min_move_fwd`/`rev`), steering trim, expandable **Hardware Max Turn Range** (`±32..±127`), and RTSP latency (`--hardware`) directly into `config/default_profile.json`. Global **EMERGENCY STOP** (`SPACE` / `ESC` / Big Red Button) sends 10x stop-and-center UDP safety packets.
- **Game-Style Glowing Checkpoint Circles HUD & Responsive Mission Control GUI**: Zero-clipping 72%/28% layout with perspective-scaled glowing concentric neon checkpoint circles (`1, 2, 3...`) on every chained dash, pulsing golden lookahead target ring, bright **YELLOW** trajectory + slope arrows, optional dim-gray rejected-border contours ONLY in `CV Debug Mask` mode, and live `STATE` + `NEXT: >> RIGHT / << LEFT` indicators alongside synchronized `telemetry_<ts>.csv` + companion `diagnostics_<ts>.csv` recording.
- **Full Race Recorder**: Captures raw video (`original_<ts>.mp4`), annotated AI overlay video (`overlay_<ts>.mp4`), and frame-accurate CSV telemetry (`telemetry_<ts>.csv` with `time,frame,wheel,speed`).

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

### 5. Autonomous Simulation Benchmark (Default & Turbo 100% Across All 3 Themes + Off-Track Recovery)
Runs full 60-second headless autonomous races on `White Mat / Black Lines`, `Dark Asphalt / White Lines`, and `High-Contrast Gray` at **BOTH Default and Turbo (100%)** speeds (verifying `>= 1` full lap `< 60s` with `0` off-track violations), plus an automated off-track reverse recovery check (`RECOVERY_REVERSE -> REACQUIRE -> NORMAL_DRIVE`), saving snapshots to `tmp_debug/sim/`:
```bash
python scripts/verify_sim_laps.py
```

### 6. Field Calibration Wizard (`scripts/track_setup.py`)
Calibrate the useless-height horizon cutoff from `data/` videos or run the ~2-minute live RC car motor-floor, steering trim/max-lock, and RTSP latency probe (persisting directly to `config/default_profile.json`):
```bash
# Auto-calibrate horizon cutoff row y & roi_horizon_ratio from data/ recordings
python scripts/track_setup.py --horizon

# Interactive live RC car calibration (motor floors, trim/max-lock, RTSP latency; 10x stop safety)
python scripts/track_setup.py --hardware
```

### 7. Automated Test Suite (`pytest`)
Runs all 155 unit, dual-layer vision (`RoadBoundaryObserver` + pure dashed-line + `#2`/smudge rejection + homography), 3-tier control (`DASHED_TRACK` / `BOUNDARY_GUIDED_TURN` / `REVERSE_COUNTER_STEER`), `TurnMemoryPlanner`, `LatencyCompensator`, ultra-low-latency `LatestFrameGrabber` (`frame_age_ms`), `track_setup.py` horizon calibration, hardware UDP protocol, simulation, async recorder, offscreen GUI, and integration tests across 10 test modules:
```bash
pytest -v
```

---

## Hardware Protocol Summary

- **Live Video**: `rtsp://172.16.11.1/live/ch00_1`
- **UDP Control Target**: `172.16.11.1:23458`
- **16-Byte Base Packet**: `ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99`
  - **Byte 9 (Steering)**: Default `0x40` (left) to `0xC0` (right), expandable via **Hardware Max Turn Range** (`±32..±127`, up to `0x01..0xFF`), `0x80 + steering_trim` = center; applies mechanical deadzone jump (`±12` bytes) outside `±1%` center deadband and supports optional `invert_steering`.
  - **Byte 10 (Throttle)**: `0x80` = stop (`0%`), deadzone-compensated `[0x89, 0xA4]` = forward `(0%, 100%]`, `[0x75, 0x5C]` = brisk reverse `[-1%, -100%]`.
  - **Byte 14 (Checksum)**: `packet[9] ^ packet[10] ^ packet[11]`.
- **Heartbeat**: Continuous 20 Hz (`0.05 s`) packet transmission prevents motor watchdog timeout.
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

All **11 Ex4 assignment requirements** are implemented, documented, and programmatically verified (**155/155 `pytest` tests passing**, **0 docstring errors**, **0 unused imports**, **0 magic numbers** across 60 Python files).

### Multi-Theme Autonomous Simulation (60-Second Races — Default & Turbo 100%)
| Track Theme (Speed Profile) | Auto Polarity | Laps in 60s | Best Lap | Mean CTE | Off-Track | Avg FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `White Mat / Black Lines [Default]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **17.77 s** | **0.131 m** | **0** | **39.6** |
| `Dark Asphalt / White Lines [Default]` | `LIGHT_LINES_ON_DARK_ROAD` | **3** | **17.77 s** | **0.131 m** | **0** | **39.5** |
| `High-Contrast Gray [Default]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **17.63 s** | **0.133 m** | **0** | **40.0** |
| `White Mat / Black Lines [Turbo 100%]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **17.40 s** | **0.133 m** | **0** | **55.1** |
| `Dark Asphalt / White Lines [Turbo 100%]` | `LIGHT_LINES_ON_DARK_ROAD` | **3** | **17.27 s** | **0.134 m** | **0** | **56.1** |
| `High-Contrast Gray [Turbo 100%]` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **17.33 s** | **0.127 m** | **0** | **58.0** |

- **Off-Track & Tier-3 `REVERSE_COUNTER_STEER` Recovery**: **PASS** (verified in `scripts/verify_sim_laps.py`, `tests/test_control_loop.py`, and `tests/test_simulation.py`).
- **Outer-Border Rejection & Turbo (100%) High-Speed Proof**: **PASS** (car placed on left/right solid border returns cleanly to dashed center with `< 0.16 m` CTE; **Turbo 100%** completes 3 full laps on ALL 3 themes with `0` off-track violations).

### Real RC Car FPV Video Evaluation (`data/4.mp4`–`8.mp4` + Live `1280x720` Replay)
| Metric | Before (Border-Based / Sync Loop) | After (Dual-Layer Vision + 3-Tier Control + Low-Latency Loop) |
| :--- | :---: | :---: |
| **Live `1280x720` Loop + Recording FPS** | 11.6 – 14.7 FPS | **58.2 FPS (4.0× speedup)** |
| **Mid-Turn Steering Sign Flips (`data/`)** | 38 catastrophic flips | **0 flips (100% eliminated)** |
| **Effective Tracking Rate (`data/4–8.mp4`)** | 100.0% | **100.0%** (`92.2%–99.4%` direct dash lock) |
| **Mean Dual-Layer Vision Latency (`848x478`)** | 15.63 ms – 16.36 ms | **10.07 ms – 14.24 ms (<15 ms target)** |
| **Vision Throughput (`848x478` CPU)** | 61.1 – 64.0 FPS | **70.2 – 99.3 FPS** |
| **Steering Stability (Mean Delta %)** | 3.45% – 5.73% | **2.88% – 4.57%** (with true `0%/100%` 90° lock) |

See [docs/BENCHMARK.md](docs/BENCHMARK.md), [docs/TESTING.md](docs/TESTING.md), and [docs/RESULTS.md](docs/RESULTS.md) for complete tables, calibration methodology, traceability matrix, and lessons learned.
