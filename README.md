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

- **Color-Agnostic Pure Dashed-Center-Line Vision & Near-Slope Extraction**: Works on *white mats with black lines*, *dark asphalt mats with white lines*, or *gray tracks* without changing a single line of code. Runs at an optimized `320px` working width (**4.41–4.82 ms latency, 207.6–226.8 FPS** on CPU), isolates genuine discrete **center dashes** via perspective-scaled blob geometry + bilateral road-surface flank verification (completely rejecting solid outer road borders, horizontal mat edges, classroom tile grout, and shoes), chains dashes bottom-up ($P_0 \to P_1 \to \dots \to P_k$), and projects consecutive dashes onto the ground plane to compute exact `near_slope` ($\psi_{\text{near}}$ from closest 1–3 dashes), `far_slope` ($\psi_{\text{far}}$), and `curvature_delta` ($\Delta\psi = \psi_{\text{far}} - \psi_{\text{near}}$).
- **Zero-Lag Live Video Pipeline**: Dedicated background `LatestFrameGrabber` thread with non-blocking async RTSP open, auto-reconnect, and continuous buffer draining so the car reacts to *right now*, not 1 second ago.
- **Near-Slope Dominant Steering, Anti-Drift Deadband, Hard Turn Commitment & "Slow In, Fast Out"**: Drives primarily from the closest chained dashes ($k_{\text{near}} \psi_{\text{near}} + k_{\text{far}} \psi_{\text{far}} + k_{\text{lat}} e_{\text{lat}}$ blended with Pure Pursuit arc geometry), applies a smooth straight-line anti-drift deadband (`< 3%` lateral / `< 3°` slope) plus configurable `camera_center_offset_pct`, and enforces **Hard Turn Commitment** (`committed_turn_dir`) so losing dashes mid-90° turn holds strong lock (`96%`/`4%`) with **0 mid-turn sign flips** (down from 38!). A 3-phase speed scheduler (`STRAIGHT` → `BRAKE_ENTRY` before corners → `APEX_ACCEL` out of the apex) scales proportionally from the single **DRIVE SPEED** slider (`Slow 40%` | `Normal 65%` | `Fast 85%` | `Turbo 100%`).
- **Real RC Hardware Deadzone Calibration, Brisk Reverse & Emergency Stop**: Deadzone-compensated throttle (`Speed > 0%` jumps cleanly into `[0x89, 0xA4]` forward / `[0x75, 0x5C]` reverse to eliminate motor stall; `Speed == 0%` sends exact `0x80`), steering mechanical deadzone compensation (`±12` byte jump outside `1%` center deadband), live **Steering Trim** (`-20..+20`), **Camera Center Offset** (`-15%..+15%`), and **Invert Hardware Steering** calibration in Tab 2 (`Advanced Tuning`). Includes a 4-state `DrivingStateMachine` (`NORMAL_DRIVE` → `STABILIZE` → brisk counter-steer `RECOVERY_REVERSE` → `REACQUIRE`) plus instant **EMERGENCY STOP** (`SPACE` / `ESC` / Big Red Button) sending 10x stop-and-center UDP safety packets.
- **Responsive Tesla-Style Mission Control GUI**: Zero-clipping full-screen layout engineered for standard laptops (including Windows 125%–150% DPI scaling) with a 72% FPV AR viewport (neon ringed beacons highlighting primary near dashes $P_0, P_1, P_2$, near/far color-coded slope vectors, bright **YELLOW** center trajectory, `PHASE:` HUD badge, toggleable CV debug mask) and a clean **2-tab sidebar**: **`Control`** (2D mini-map, telemetry, rotating steering wheel, speedometer, and Master `DRIVE SPEED`) + **`Advanced Tuning`** (hover-tooltip engineering & real-RC hardware calibration controls + profile Save/Load).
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

### 5. Autonomous Simulation Benchmark (All 3 Track Color Themes + Off-Track Recovery)
Runs a full 60-second headless autonomous race on `White Mat / Black Lines`, `Dark Asphalt / White Lines`, and `High-Contrast Gray` (verifying `>= 1` full lap `< 60s` with `0` off-track violations), plus an automated off-track reverse recovery check (`RECOVERY_REVERSE -> REACQUIRE -> NORMAL_DRIVE`), saving snapshots to `tmp_debug/sim/`:
```bash
python scripts/verify_sim_laps.py
```

### 6. Automated Test Suite (`pytest`)
Runs all 130 unit, pure dashed-line vision, hardware deadzone/trim/invert protocol, Near-Slope Dominant + Turn Commitment, Slow-In/Fast-Out, recovery state-machine, simulation, recorder, offscreen GUI, and integration tests across 10 test modules:
```bash
pytest -v
```

---

## Hardware Protocol Summary

- **Live Video**: `rtsp://172.16.11.1/live/ch00_1`
- **UDP Control Target**: `172.16.11.1:23458`
- **16-Byte Base Packet**: `ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99`
  - **Byte 9 (Steering)**: `0x40` (left) to `0xC0` (right), `0x80 + steering_trim` = center; applies mechanical deadzone jump (`±12` bytes) outside `±1%` center deadband and supports optional `invert_steering`.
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

All **11 Ex4 assignment requirements** are implemented, documented, and programmatically verified (**130/130 `pytest` tests passing**, **0 docstring errors**, **0 unused imports**, **0 magic numbers** across 54 Python files).

### Multi-Theme Autonomous Simulation (60-Second Races — Identical Code)
| Track Theme | Auto Polarity | Laps in 60s | Best Lap | Mean CTE | Off-Track | Avg FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `White Mat / Black Lines` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **15.47 s** | **0.120 m** | **0** | **109.0** |
| `Dark Asphalt / White Lines` | `LIGHT_LINES_ON_DARK_ROAD` | **3** | **15.40 s** | **0.121 m** | **0** | **125.9** |
| `High-Contrast Gray` | `DARK_LINES_ON_LIGHT_ROAD` | **3** | **15.27 s** | **0.118 m** | **0** | **118.6** |

- **Brisk Counter-Steer Off-Track Recovery (`RECOVERY_REVERSE -> REACQUIRE -> NORMAL_DRIVE`)**: **PASS** (verified from both left and right off-track exits in `scripts/verify_sim_laps.py` and `tests/test_simulation.py`).
- **Outer-Border Rejection & Turbo (100%) Zero-Understeer Proof**: **PASS** (car placed on left/right solid border returns cleanly to dashed center; **Turbo 100%** preset completes full laps with `0` off-track violations and all 3 racing phases active).

### Real RC Car FPV Video Evaluation (`data/4.mp4`–`8.mp4`, 5,268 Frames — Before vs. After Overhaul)
| Metric | Before (Border-Based Tracker) | After (Pure Dashed-Line + Turn Commitment) |
| :--- | :---: | :---: |
| **Mid-Turn Steering Sign Flips** | 38 catastrophic flips | **0 flips (100% eliminated)** |
| **Effective Tracking Rate** | 100.0% | **100.0%** (`94.3%–99.9%` direct dash lock) |
| **Mean Per-Frame Latency** | 15.63 ms – 16.36 ms | **4.41 ms – 4.82 ms (3.4x faster)** |
| **Throughput (`848x478` CPU)** | 61.1 – 64.0 FPS | **207.6 – 226.8 FPS** |
| **Steering Stability (Mean Delta %)** | 3.45% – 5.73% | **3.11% – 4.78%** (with full `0%–100%` corner lock) |

See [docs/BENCHMARK.md](docs/BENCHMARK.md), [docs/TESTING.md](docs/TESTING.md), and [docs/RESULTS.md](docs/RESULTS.md) for complete tables, calibration methodology, traceability matrix, and lessons learned.
