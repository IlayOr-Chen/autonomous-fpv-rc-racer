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

- **Color-Agnostic Near-Field Vision Engine**: Works on *white mats with black lines*, *dark asphalt mats with white lines*, or *gray tracks* without changing a single line of code. Runs at an optimized `320px` working width (**< 8.1 ms latency, 125–132 FPS** on CPU), focuses strictly on the near-to-mid road directly ahead of the car (masking distant curves/loops), and uses 70/30 proximity-weighted segment slope fusion to stay locked onto the active lane.
- **Zero-Lag Live Video Pipeline**: Dedicated background `LatestFrameGrabber` thread with non-blocking async RTSP open, auto-reconnect, and continuous buffer draining so the car reacts to *right now*, not 1 second ago.
- **Target Cruise Speed, Anti-Oscillation & Off-Track Recovery**: Dedicated **Target Cruise Speed** control + PID/feedforward steering with slew-rate limiting, an automatic oscillation detector (`STABILIZE` crawl & smooth re-centering), and a deterministic 4-state **Driving State Machine** (`NORMAL_DRIVE` → `STABILIZE` → `RECOVERY_REVERSE` → `REACQUIRE`) with bounded counter-steering reverse recovery.
- **Dual Control Modes + Emergency Stop**: Instant toggle between **AUTONOMOUS** (hands-free AI) and **MANUAL** (`WASD` / Arrow keys) for both the Simulator and the Real RC Car, an explicit **Auto-Recovery Reverse** safety toggle, plus instant **EMERGENCY STOP** (`SPACE` / `ESC` / Big Red Button) that sends 10x stop-and-center UDP safety packets.
- **Tesla-Style Mission Control GUI**: Live AR drivable lane carpet, bright **YELLOW** center trajectory line, slope vectors, toggleable CV debug mask, rotating steering wheel graphic, speedometer, 2D mini-map, 60-second race timer, lap counter, live `STATE:` badge, **Target Cruise Speed** slider, and live tuning sliders.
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
        TRK["Bottom-Up Strip Tracker<br/>(Adjacent-Lane Rejection)"]
        SLP["Segment Slope &<br/>Curvature Estimator"]
    end

    subgraph Control["Autopilot Control (src/control)"]
        PID["PID + Curvature<br/>Feedforward (Wheel 0-100%)"]
        SPD["Adaptive Speed<br/>Scheduler (Speed 0-100%)"]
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
Starts directly in the **Interactive Multi-Theme FPV Simulator** (`White Mat / Black Lines`, `Dark Asphalt / White Lines`, `High-Contrast Gray`) with live Tesla-style AR overlay, rotating steering wheel, speedometer, 2D mini-map, 60-second timer, live tuning sliders, and one-click Race Recording.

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

### 5. Autonomous Simulation Benchmark (All 3 Track Color Themes + Off-Track Recovery)
Runs a full 60-second headless autonomous race on `White Mat / Black Lines`, `Dark Asphalt / White Lines`, and `High-Contrast Gray` (verifying `>= 1` full lap `< 60s` with `0` off-track violations), plus an automated off-track reverse recovery check (`RECOVERY_REVERSE -> REACQUIRE -> NORMAL_DRIVE`), saving snapshots to `tmp_debug/sim/`:
```bash
python scripts/verify_sim_laps.py
```

### 6. Automated Test Suite (`pytest`)
Runs all 105 unit, vision, hardware protocol, control state-machine, simulation, recorder, offscreen GUI, and integration tests across 10 test modules:
```bash
pytest -v
```

---

## Hardware Protocol Summary

- **Live Video**: `rtsp://172.16.11.1/live/ch00_1`
- **UDP Control Target**: `172.16.11.1:23458`
- **16-Byte Base Packet**: `ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99`
  - **Byte 9 (Steering)**: `0x40` (left) to `0xC0` (right), `0x80` = center.
  - **Byte 10 (Throttle)**: `0x80` = stop, `>0x80` = forward, `<0x80` = reverse.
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
│   ├── control/                  # PID + feedforward steering & adaptive speed controller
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

All **11 Ex4 assignment requirements** are implemented, documented, and programmatically verified (**105/105 `pytest` tests passing**, **0 docstring errors**, **0 unused imports**, **0 magic numbers** across 53 Python files).

### Multi-Theme Autonomous Simulation (60-Second Races — Identical Code)
| Track Theme | Auto Polarity | Laps in 60s | Best Lap | Mean CTE | Off-Track | Avg FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `White Mat / Black Lines` | `DARK_LINES_ON_LIGHT_ROAD` | **4** | **13.23 s** | **0.065 m** | **0** | **69.2** |
| `Dark Asphalt / White Lines` | `LIGHT_LINES_ON_DARK_ROAD` | **4** | **13.27 s** | **0.065 m** | **0** | **70.2** |
| `High-Contrast Gray` | `DARK_LINES_ON_LIGHT_ROAD` | **4** | **13.27 s** | **0.064 m** | **0** | **72.0** |

- **Off-Track Autonomous Recovery (`RECOVERY_REVERSE -> REACQUIRE -> NORMAL_DRIVE`)**: **PASS** (verified in `scripts/verify_sim_laps.py` and `tests/test_simulation.py`).

### Real RC Car FPV Video Evaluation (`data/4.mp4`–`8.mp4`, 5,268 Frames)
| Metric | Measured Range Across All 5 Real Videos |
| :--- | :--- |
| **Direct Lane Lock Rate** | **99.6% – 100.0%** |
| **Effective Tracking Rate** | **100.0%** (every video) |
| **Mean Per-Frame Latency** | **7.53 ms – 7.78 ms** |
| **Throughput** | **128.5 – 132.8 FPS** (`848x478` on laptop CPU via `320px` working width) |
| **Steering Stability (Mean Delta %)** | **1.48% – 2.85%** |

See [docs/BENCHMARK.md](docs/BENCHMARK.md), [docs/TESTING.md](docs/TESTING.md), and [docs/RESULTS.md](docs/RESULTS.md) for complete tables, calibration methodology, traceability matrix, and lessons learned.
