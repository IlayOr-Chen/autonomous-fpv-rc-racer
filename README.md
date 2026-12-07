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

- **Color-Agnostic Vision Engine**: Works on *white mats with black lines*, *dark asphalt mats with white lines*, or *gray tracks* without changing a single line of code. Automatically detects line polarity and filters out classroom clutter (desks, floor glare, shoes, and neighboring lanes).
- **Zero-Lag Live Video Pipeline**: Dedicated background `LatestFrameGrabber` thread discards stale RTSP buffers so the car reacts to *right now*, not 1 second ago.
- **Smart Speed & Smooth Steering**: PID + curvature feedforward controller outputs `Wheel: 0–100%` (50% = straight) and `Speed: 0–100%` — accelerating on straights and braking smoothly before tight 90° corners and U-turn hairpins.
- **Dual Control Modes + Emergency Stop**: Instant toggle between **AUTONOMOUS** (hands-free AI) and **MANUAL** (`WASD` / Arrow keys) for both the Simulator and the Real RC Car, plus instant **EMERGENCY STOP** (`SPACE` / `ESC` / Big Red Button) that sends 10x stop-and-center UDP safety packets.
- **Tesla-Style Mission Control GUI**: Live AR drivable lane carpet, bright **YELLOW** center trajectory line, slope vectors, toggleable CV debug mask, rotating steering wheel graphic, 2D mini-map, 60-second race timer, lap counter, and live tuning sliders.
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

## Quick Start

### 1. Prerequisites
- Python **3.10+** (verified on Python 3.15)
- Git

### 2. Installation
```bash
git clone https://github.com/IlayOr-Chen/autonomous-fpv-rc-racer.git
cd autonomous-fpv-rc-racer
pip install -r requirements.txt
```

### 3. Launch the Mission Control Dashboard
```bash
python main.py
```

### 4. Keyboard Controls (Simulation & Live RC Car)
| Key | Action |
| :--- | :--- |
| `W` / `Up` | Accelerate forward (Manual Mode) |
| `S` / `Down` | Slow down / stop (Manual Mode) |
| `A` / `Left` | Steer Left (Manual Mode) |
| `D` / `Right` | Steer Right (Manual Mode) |
| `M` | Toggle **AUTONOMOUS** / **MANUAL** mode |
| `SPACE` / `ESC` | **EMERGENCY STOP** (immediate 10x stop+center safety packets) |

### 5. Run Automated Verification & Tests
```bash
# Run full unit & integration test suite
pytest

# Evaluate vision pipeline headlessly on all real FPV videos in data/
python scripts/evaluate_video.py

# Verify autonomous lap completion across all simulator track color themes
python scripts/verify_sim_laps.py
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

## Current Milestone Progress & Results Summary

- **Milestone 1 (`docs/setup-and-srs`)**: Repository hygiene (`.gitignore` protects local `data/*.mp4`), centralized zero-magic-numbers configuration (`src/config/`), formal SRS, Simulation Technical Review, Testing Strategy, and Benchmark framework completed.
- **Milestone 2 (`feature/car-comms`)**: Abstract `CarInterface`, exact 16-byte UDP protocol with XOR checksum, threaded 20 Hz `RCCarDriver` with 10x stop+center emergency shutdown, zero-lag `LatestFrameGrabber`, and `VideoFilePlayer` implemented & verified (**54/54 tests passing**).
- **Milestone 3 (`feature/vision-pipeline`)**: Complete color-agnostic 6-stage vision pipeline (ROI crop, CLAHE, auto polarity, bottom-anchored road-mat isolation, symmetric triplet bottom-up strip tracker, segment-by-segment `dx/dy` slope/curvature, bright yellow Tesla AR overlay) + headless evaluator verified across **all 5 real FPV videos (`data/4.mp4`–`8.mp4`)**: **99.1%–100% direct lock, 100.0% effective tracking, 42–48 FPS (~21–23 ms latency)**, **67/67 tests passing**.
- **Milestone 4 (`feature/controller-pid`)**: `PIDSteeringController` (0–100% with anti-windup + curvature feedforward), `AdaptiveSpeedController` (fast on straights, smooth corner braking), and unified `AutopilotController` (Autonomous / Manual WASD / Emergency Stop latch) implemented & verified (**77/77 tests passing**).
- **Milestone 5 (`feature/simulator`)**: Interactive Multi-Theme FPV Racing Track Simulator (`White Mat`, `Dark Asphalt`, `High-Contrast Gray`), low-angle perspective projector + 2D mini-map, Ackermann kinematics, 60s timer & lap counter verified headlessly: **3 full laps in 60s (`16.53–16.63 s` best lap), `0.089–0.090 m` mean CTE, ZERO off-track violations, and 43.9–48.5 FPS across ALL 3 color themes** (**83/83 tests passing**).
- **Milestone 6 (`feature/recording-and-csv`)**: Thread-safe `RaceRecorder` producing synchronized `original_<ts>.mp4`, `overlay_<ts>.mp4`, exact `telemetry_<ts>.csv` (`time,frame,wheel,speed`), and PNG screenshots implemented & verified (**86/86 tests passing**).
- **Milestone 7 (`feature/gui-dashboard`)**: Futuristic dark PyQt6 **Tesla Autopilot Mission Control Dashboard** (`main.py` + `src/gui/`) with live AR HUD, animated rotating steering wheel, radial speedometer, 2D mini-map, 60s countdown + lap counter, instant source/theme switching, Play/Pause/Step/Replay, global `WASD` + `M` + `SPACE`/`ESC` Emergency Stop hotkeys, live tuning sliders with Save/Load, and synchronized Race Recording (**87/87 tests passing**).
- **Upcoming Final Milestone**: Full Integration Test Suite, Final Benchmark/Results Polish & Release (`dev` → `main`).
