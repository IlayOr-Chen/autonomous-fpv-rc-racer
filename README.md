# Autonomous FPV RC Racer

> **Real-Time Vision-Based Autonomous Control for a Mini WiFi FPV RC Car — Zero Human in the Loop**

[![CI — Tests & Code Hygiene](https://github.com/IlayOr-Chen/autonomous-fpv-rc-racer/actions/workflows/ci.yml/badge.svg)](https://github.com/IlayOr-Chen/autonomous-fpv-rc-racer/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/Vision-OpenCV%20%2B%20NumPy-5C3EE8?logo=opencv&logoColor=white)
![PyQt6](https://img.shields.io/badge/GUI-PyQt6%20Mission%20Control-41CD52?logo=qt&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-258%20Passing-22C55E)
![Live Track](https://img.shields.io/badge/Live%20Track-4%20Laps%20%2F%2056.8s%20(4.2%20LPM)-F59E0B)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An end-to-end real-time autonomous driving stack that ingests live First-Person View (FPV) camera video from a hand-sized WiFi RC car, performs color-agnostic lane & boundary perception on CPU, computes Formula 1-inspired cornering trajectories with latency compensation, and streams 16-byte UDP steering & throttle commands at 20 Hz — completing **4 consecutive autonomous laps in 56.8 seconds (4.2 laps/min)** on a physical indoor track, plus **5+ laps/min** inside the built-in multi-theme FPV simulator.

---

## Live Autonomous Race Showcase (Synchronized POV + Overhead View)

![Live Autonomous FPV AR Autopilot & Synchronized Overhead Track View](docs/assets/live_demo_side_by_side.gif)

- **Watch Full 60-Second Synchronized Race Package (Google Drive):**  
  **[Open Full HD Videos + Raw FPV + AR Overlay + Telemetry CSV](https://drive.google.com/drive/folders/1syovAvZaD7WvYvCmNZNtvEuqC527xTry?usp=drive_link)**
- **Live Run Highlights:** **4 complete autonomous laps in 56.8 s (`4.2 LPM`)** | **`1,704` frame-synchronized telemetry rows** | **`~11–15 ms` vision latency (`26.5+ FPS` live RTSP)** | **`0` human interventions**.

![Live Autonomous Race Telemetry Chart — 4 Laps in 56.8s](docs/assets/live_telemetry_4laps.png)

<details>
<summary><b>Preview: Built-In Formula 1 Grand Prix FPV Simulator (5.23 Laps/Min, 0 Off-Track)</b></summary>
<br/>

![F1 Grand Prix Circuit Autonomous Simulator with AR HUD & Sector Mini-Map](docs/assets/sim_f1_showcase.png)

</details>

---

## System Architecture

The exact same Perception (`src/vision/`) and Control (`src/control/`) pipeline runs identically across the **physical WiFi RC car**, **offline recorded FPV videos (`data/`)**, and the **6-theme FPV simulator** through a unified `CarInterface` adapter.

```mermaid
flowchart LR
    subgraph Input["1. Zero-Lag Video Input"]
        RTSP["Live RC Camera<br/>(ffmpeg_pipe UDP ~170ms)"]
        SIM["6-Theme FPV Simulator<br/>(F1 / White / Dark / Pink)"]
        VID["Offline Video Replay<br/>(data/*.mp4)"]
    end

    subgraph Vision["2. Color-Agnostic Vision (640px)"]
        PRE["Horizon ROI + CLAHE +<br/>Auto Polarity + HSV Surface"]
        WALL["Curved Solid-Border<br/>Opaque Wall Mask"]
        DASH["Bottom-Up Dash Chain +<br/>Near/Far Slope & Homography"]
    end

    subgraph Brain["3. Memory & F1 Control"]
        MEM["Turn Queue + 7-Frame Voter +<br/>170ms Latency Compensator"]
        CTRL["4-Phase F1 Racing Line +<br/>3-Tier Steering & Speed"]
    end

    subgraph Output["4. Actuation & Mission Control"]
        UDP["RCCarDriver<br/>(16-Byte UDP @ 20Hz + E-Stop)"]
        SIMC["SimCarInterface<br/>(Ackermann Kinematics)"]
        GUI["PyQt6 AR HUD &<br/>Async Race Recorder"]
    end

    Input --> PRE --> WALL --> DASH --> MEM --> CTRL
    CTRL --> UDP
    CTRL --> SIMC
    DASH --> GUI
    CTRL --> GUI
```

### Core Subsystems
- **Zero-Buffer Video Acquisition (`src/hardware/`):** Direct `ffmpeg_pipe` subprocess (`nobuffer`, `yuv420p` `640×360` double-buffer, single-slot overwrite, `stderr=DEVNULL`) with automatic fallback (`pyav` → `opencv`, `UDP` → `TCP`), `150 ms` frame freshness gate, and `1.0 s` stream watchdog.
- **Color-Agnostic 640px Vision (`src/vision/`):** Auto-polarity (`DARK_ON_LIGHT` / `LIGHT_ON_DARK` via perceptual brightness), circular HSV surface fingerprinting (neutral & colored mats), **Solid-Border Opaque Wall Occlusion Mask** erasing everything beyond solid road borders before dash extraction, and strict `≥ 2`-dash bottom-up chaining with Near/Far preview zones.
- **3-Tier F1 Autonomous Control (`src/control/`):**
  1. **`DASHED_TRACK`:** Hybrid Stanley + Pure Pursuit + PD/FF with a 4-phase **F1 Racing Line Planner** (`STRAIGHT` → `APPROACH_OUTSIDE` → `LATE_APEX_TURN` → `EXIT_OR_CHAIN` / S-Curve sacrifice), curvature-limited speed law ($v_{\max}(\kappa)=\sqrt{a_{\text{lat,max}}/|\kappa|}$), kinematic braking + latency lead, brake pulse, friction-circle coupling, and `+7%` full-lock tire-scrub boost.
  2. **`BOUNDARY_GUIDED_TURN`:** Predictive turn queue, 7-frame `NavigationIntentVoter`, continuous `100% / 0%` full-lock hairpin hold with wrong-way immunity, latency-anticipated release, and inner-wall escape guard.
  3. **`REVERSE_COUNTER_STEER`:** Micro K-Turn wall escape (`0.27 s` counter-steer reverse), anti-loop escalation (`×1.4`), and off-mat `SAFE_STOP`.
- **Decoupled Mission Control GUI & Async Recorder (`src/gui/`, `src/recorder/`):** Real-time driving loop runs off the PyQt6 UI thread (`AutonomousEngineLoop`); captures synchronized `original_*.mp4`, `overlay_*.mp4`, strictly validated `telemetry_*.csv` (`time,frame,wheel,speed`), and `diagnostics_*.csv`.

---

## Key Engineering Challenges & Solutions

| Real-World Challenge | Root Cause Observed on Physical Car | Engineered Solution |
| :--- | :--- | :--- |
| **~1–3 s RTSP Video Lag** | OpenCV/FFmpeg multi-threaded H.264 decoder queues frames internally, causing blind late turns. | Direct `ffmpeg_pipe` subprocess with `nobuffer`, `yuv420p` double-buffer & single-slot latest-frame overwrite — cut glass-to-glass latency to **`~170–200 ms`**. |
| **Off-Road Clutter & Glare** | Low 3 cm camera sees shoes, desks, ceiling glare, track `#2` labels, and off-road signs behind corners. | Separated `real_roi_top_ratio` (`0.50`) + glare-bridged curved border tracer + **Opaque Wall Occlusion Mask** zeroing all pixels beyond solid borders before dash detection. |
| **Tight Hairpins vs. Turn Radius** | Physical mini-RC car (`4.0 cm` wheelbase, `17.8°` max steer) has `14–16 cm` minimum turning radius vs. `~11.5 cm` hand-drawn hairpins. | Asymmetric two-stage **knee steering** (`trim=-8`, `64/64` normal → `127/115` full lock past `90%`), outside wide-in setup, late-apex clipping, and uninterrupted `100%/0%` full-lock hold. |
| **High-Speed Latency Oscillation** | `170 ms` actuation delay on a `4 cm` wheelbase causes straightaway zig-zagging and late corner turn-in at `60–100%` speed. | **Nyquist High-Speed Damping** (scales `Kp` down to `0.42×` on fast straights) + **Speed × Latency Lead** (boosts far feedforward up to `+45%` to initiate turns ~0.2 s early). |
| **Real vs. Simulator Scale Gap** | Using simulator scale (`0.24 m` WB, `2.4 m/s`) on a `4 cm` car overestimates latency motion by ~6–15×. | Strict `ChassisKinematicsProfile` separation (`REAL_CHASSIS_PROFILE` vs. `SIM_CHASSIS_PROFILE`) with empirical speed curve (`30% = 0.27 m/s`) and a real-scale `Pink Track #4` digital twin. |

---

## Quick Start & Setup (`.venv`)

### 1. Prerequisites
- **Python 3.10+** (verified on Python 3.11–3.15)
- **Git** & **FFmpeg** (optional on PATH for zero-lag `ffmpeg_pipe` live RTSP; falls back cleanly to PyAV/OpenCV)

### 2. Clone & Activate Virtual Environment

```bash
git clone https://github.com/IlayOr-Chen/autonomous-fpv-rc-racer.git
cd autonomous-fpv-rc-racer
python -m venv .venv
```

| Platform / Terminal | Activation Command |
| :--- | :--- |
| **Windows — Git Bash** | `source .venv/Scripts/activate` |
| **Windows — PowerShell** | `.\.venv\Scripts\Activate.ps1` |
| **Windows — CMD** | `.venv\Scripts\activate.bat` |
| **macOS / Linux** | `source .venv/bin/activate` |

> **PowerShell note:** If script execution is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and retry.

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(Run `deactivate` when finished.)*

---

## How to Run

### 1. Launch Mission Control Dashboard (Simulator, Video Replay & Live RC)
```bash
python main.py
```
Starts in the **Interactive 6-Theme FPV Simulator** (`F1 Grand Prix Circuit`, `White Mat`, `Dark Asphalt`, `High-Contrast Gray`, `Pink Mat`, and `Pink Track #4 (Real Mini-RC)`), with one-click source switching, live AR HUD, `Control` + `Advanced Tuning` sidebar, Master `DRIVE SPEED` slider + 4 presets, and synchronized Race Recording.

### 2. Live RC Car Pre-Flight Checklist
1. Power on the mini WiFi FPV RC car and place it centered inside the lane.
2. Connect your laptop to the car's WiFi access point (`172.16.11.1`).
3. Run `python main.py`, select **`Live RC Car (RTSP/UDP)`** (starts safely in **`MANUAL`**), and press **`M`** for hands-free **`AUTONOMOUS`** mode.

| Key | Action (Hardware Scan-Code Layout-Independent) |
| :--- | :--- |
| `W / A / S / D` or Arrows | Manual Forward / Left / Reverse / Right |
| `M` | Toggle **AUTONOMOUS** / **MANUAL** |
| `SPACE` / `ESC` | **EMERGENCY STOP** (10× immediate stop+center UDP burst) |

### 3. Calibration, Benchmarks & Automated Tests
```bash
# Field calibration wizard (horizon cutoff, motor/steer bounds, stopwatch latency)
python scripts/track_setup.py --horizon
python scripts/track_setup.py --hardware
python scripts/track_setup.py --stopwatch

# Autonomous multi-theme 60s simulation benchmark (9 races + off-track recovery)
python scripts/verify_sim_laps.py

# Offline real FPV video evaluation (place videos in data/)
python scripts/evaluate_video.py --samples 4

# Complete automated unit, GUI, fault-injection & integration test suite (258 tests)
pytest -v
```

---

## Verified Performance Summary

### Live Physical Track vs. Multi-Theme Autonomous Simulation
| Environment / Mode | Auto Polarity | Result (60s Window) | Best Lap (LPM) | Mean CTE / Metrics | Off-Track |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Physical Mini-RC Car (Live RTSP/UDP)** | `DARK_ON_LIGHT` | **4 laps in 56.8 s** | **~14.2 s (`4.2 LPM`)** | `1,704` synced frames, `~11–15 ms` CV | **0** |
| `F1 Grand Prix Circuit [Sim]` | `LIGHT_ON_DARK` | **5 laps** | **11.37 s (`5.23 LPM`)** | `0.11 m` CTE | **0** |
| `White Mat / Black Lines [Default / Turbo]` | `DARK_ON_LIGHT` | **5 / 5 laps** | **11.07 / 10.67 s (`5.62 LPM`)** | `0.112 / 0.114 m` | **0** |
| `Dark Asphalt / White Lines [Default / Turbo]` | `LIGHT_ON_DARK` | **5 / 5 laps** | **11.30 / 10.70 s (`5.61 LPM`)** | `0.115 / 0.113 m` | **0** |
| `High-Contrast Gray [Default / Turbo]` | `DARK_ON_LIGHT` | **5 / 5 laps** | **11.10 / 10.63 s (`5.64 LPM`)** | `0.110 / 0.113 m` | **0** |
| `Pink Mat / Black Lines [Default / Turbo]` | `DARK_ON_LIGHT` | **5 / 5 laps** | **11.03 / 10.77 s (`5.57 LPM`)** | `0.110 / 0.110 m` | **0** |
| `White Mat [Sim-to-Real 170ms + Noise]` | `DARK_ON_LIGHT` | **3 laps** | **17.63 s (`3.40 LPM`)** | `0.108 m` | **0** |

- **Automated Test Suite:** **258 / 258 `pytest` tests passing** across 11 modules (`0` failures, `0` nested imports, `0` magic numbers, full Ex1 fault-injection coverage).

---

## Repository Structure & Documentation

```text
autonomous-fpv-rc-racer/
├── .github/workflows/ci.yml        # GitHub Actions CI (offscreen PyQt6 + pytest)
├── config/default_profile.json     # Calibrated physical car & vision profile
├── docs/                           # Technical specs, benchmarks, testing & visual assets
├── scripts/                        # Calibration wizard & headless benchmarks
├── src/
│   ├── config/                     # Centralized settings (zero magic numbers) & JSON manager
│   ├── hardware/                   # CarInterface, 16-byte UDP @ 20Hz, zero-lag RTSP backends
│   ├── vision/                     # Color-agnostic preprocessor, wall mask, dash tracker, AR HUD
│   ├── control/                    # F1 racing line, Hybrid Stanley/PP, turn memory, speed physics
│   ├── simulation/                 # 6-theme FPV simulator (F1 GP + Real Mini-RC Digital Twin)
│   ├── recorder/                   # Synchronized raw/overlay MP4 + hardened CSV recorder
│   └── gui/                        # Responsive 2-tab PyQt6 Mission Control Dashboard
└── tests/                          # 258 automated unit, GUI, Sim-to-Real & integration tests
```

| Document | Purpose |
| :--- | :--- |
| [docs/SRS.md](docs/SRS.md) | Formal Software Requirements Specification (FR, NFR, Architecture, Interfaces) |
| [docs/SIMULATION_REVIEW.md](docs/SIMULATION_REVIEW.md) | Technical comparison of 5 RC/FPV simulation platforms |
| [docs/BENCHMARK.md](docs/BENCHMARK.md) | Calibration workflow, F1 speed physics & quantitative benchmarks |
| [docs/TESTING.md](docs/TESTING.md) | Dedicated testing strategy, traceability matrix & test execution log |
| [docs/RESULTS.md](docs/RESULTS.md) | Final live & simulation performance results and lessons learned |
| [docs/CAR_MASTER_SPEC_AND_FEATURES.md](docs/CAR_MASTER_SPEC_AND_FEATURES.md) | Complete physical calibration & feature reference |

---

<p align="center">
  <sub>Developed by <b>Ilay</b> &amp; <b>Roie</b> &bull; Software Engineering, Ariel University</sub>
</p>
