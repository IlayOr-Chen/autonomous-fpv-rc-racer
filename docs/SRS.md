# Software Requirements Specification (SRS)

**Project**: Autonomous FPV RC Racer — Ex4: *The Amazing Race*  
**Course**: Introduction to Software Engineering, Ariel University  
**Version**: 1.0  
**Authors**: Ilay & Roie  

---

## 1. Introduction

### 1.1 Purpose
This Software Requirements Specification (SRS) defines the functional requirements, non-functional requirements, system architecture, external interfaces, and operational constraints for the **Autonomous FPV RC Racer** real-time autonomous driving framework.

### 1.2 Scope
The system ingests a live First-Person View (FPV) camera feed from a low-mounted, wide-angle camera on a mini WiFi RC car (or identically formatted video frames from a recorded file or interactive simulator), detects the drivable lane without relying on hardcoded track colors, estimates upcoming curvature via segment-by-segment slopes, computes real-time steering (`0–100%`) and throttle (`0–100%`) commands with **no human in the loop**, and transmits control packets over UDP to maximize completed racing laps in **60 seconds** without leaving the track.

### 1.3 Definitions & Acronyms
| Term | Meaning |
| :--- | :--- |
| **FPV** | First-Person View (camera mounted on the front bumper of the RC car). |
| **RTSP** | Real-Time Streaming Protocol (`rtsp://172.16.11.1/live/ch00_1`). |
| **UDP** | User Datagram Protocol used for 16-byte RC actuator packets (`172.16.11.1:23458`). |
| **ROI** | Region of Interest — cropped lower portion of the frame excluding room clutter. |
| **CLAHE** | Contrast Limited Adaptive Histogram Equalization for glare/shadow resilience. |
| **PID** | Proportional-Integral-Derivative closed-loop feedback controller. |
| **HUD** | Heads-Up Display (Tesla-style Augmented Reality telemetry overlay). |

---

## 2. Overall Description

### 2.1 Real-World Operating Environment
Observations from actual RC car FPV videos dictate strict environmental requirements:
1. **Low Wide-Angle Forward Camera**: Mounted centimeters above the track pointing straight ahead (not top-down).
2. **Heavy Upper-Frame Clutter**: The top ~50–55% of every frame contains classroom walls, desks, projector screens, glossy dark floors with overhead light glare, and spectators' shoes/legs near the track boundary.
3. **Unknown / Changing Track Colors**: Competition tracks vary across runs (e.g., white mat with black borders/dashes, dark mat with white lines, gray/colored surfaces). The vision pipeline **must be color-agnostic**.
4. **Adjacent Lanes & Tight Hairpins**: Flat perspective exposes neighboring track loops in the mid-upper ROI, and sharp 90° corners / U-turn hairpins temporarily push one border or the center dashes outside the field of view.

### 2.2 User Roles & Modes
- **Autonomous Race Mode**: Zero human intervention; the computer drives from live video to maximize laps in 60 seconds.
- **Manual Test Mode**: Human operator drives with `W/A/S/D` or Arrow keys while observing the live AI vision overlay, telemetry, and steering predictions.
- **Offline Analysis & Simulation Mode**: Engineers replay recorded FPV videos from `data/` or run the multi-theme FPV simulator to tune parameters and run automated benchmarks.

---

## 3. Functional Requirements

| ID | Category | Requirement Description | Assignment Mapping |
| :--- | :--- | :--- | :--- |
| **FR-01** | Video Acquisition | Acquire frames from live RTSP (`rtsp://172.16.11.1/live/ch00_1`), local video files (`data/`), or the built-in FPV simulator through a unified frame interface. Live RTSP MUST use a background `LatestFrameGrabber` thread with non-blocking async open, automatic reconnect, and continuous buffer draining to guarantee zero lag and zero UI freezes. | REQ 6, REQ 10, Tech A |
| **FR-02** | Horizon ROI Filtering | Crop incoming frames to a configurable lower Region of Interest (default bottom 45% / top crop 55%, `roi_top_ratio = 0.55`) to discard classroom clutter above the track horizon. | REQ 6, Tech B |
| **FR-03** | Color-Agnostic Polarity & Road Isolation | Convert ROI to grayscale luminance, apply Gaussian blur and CLAHE illumination normalization, automatically detect marking polarity (`DARK_LINES_ON_LIGHT_ROAD` vs. `LIGHT_LINES_ON_DARK_ROAD`, with optional manual GUI override), combine adaptive local thresholding with gradient magnitude (Sobel/Canny), and isolate the bottom-anchored road surface so floor reflections and shoes outside the mat are excluded. | REQ 4, REQ 6, Tech B |
| **FR-04** | Bottom-Up Lane Tracking & Slope Estimation | Track left/right solid borders and dashed center markings via a bottom-up horizontal strip/sliding-window tracker anchored to the car's current lane, rejecting horizontal outlier jumps caused by adjacent track loops. Compute segment-by-segment slopes (`dx/dy`) and curvature, render the lane center in **BRIGHT YELLOW**, and maintain turn-memory / single-border fallback during sharp hairpins. | REQ 6, Tech B |
| **FR-05** | Autonomous Steering & Adaptive Speed | Run a PID + curvature feedforward controller outputting `wheel` in `[0.0, 100.0]%` (`50%` = straight, `<50%` = left, `>50%` = right) and adaptive `speed` in `[0.0, 100.0]%` (faster on straightaways, slower on sharp turns; no reverse in autonomous mode). | REQ 5, REQ 6, Tech C |
| **FR-06** | UDP Hardware Communication & Safety | Build 16-byte UDP packets matching the hardware protocol (`ca 47 d5 ... 99`) with Byte 9 steering (`0x40`–`0xC0`), Byte 10 throttle (`0x80` stop, `>0x80` forward), and Byte 14 XOR checksum (`packet[9] ^ packet[10] ^ packet[11]`). Transmit at 20 Hz (`0.05 s` heartbeat). On exit, exception, or emergency stop, transmit 10 consecutive stop+center packets. | Hardware Spec, REQ 10 |
| **FR-07** | Interactive Multi-Theme FPV Simulator | Provide a playable Python FPV simulator with straights, 90° turns, U-turn hairpins, solid borders, dashed center line, room horizon, Ackermann/bicycle kinematics, automatic lap counter, 60-second race timer, off-track detection, 2D top-down mini-map, and selectable themes (`White Mat / Black Lines`, `Dark Asphalt / White Lines`, `High-Contrast Gray`). | REQ 4, REQ 5 |
| **FR-08** | Dual Control Modes & Emergency Stop | Support instant switching between `AUTONOMOUS` and `MANUAL` (`WASD`/Arrows) in both Simulation and Live RC Car modes, plus an immediate Emergency Stop (`SPACE`, `ESC`, and Big Red GUI button). | REQ 10 |
| **FR-09** | Video Playback Controls | Allow loading any video from `data/` with Play, Pause, Loop, Step-Frame, and Replay controls, feeding frames through the exact same Vision + Control pipeline. | REQ 6 |
| **FR-10** | Tesla-Style Mission Control GUI | Display live FPV feed with AR overlay (cyan drivable carpet, lane borders, dashed markings, slope vectors, bright yellow center line, target reticle, toggleable ROI line & CV debug mask, HUD metrics), rotating steering wheel graphic, digital speedometer, 2D mini-map, 60s timer, lap counter, status badges, source/theme selectors, and live tuning sliders with Save/Load JSON profile. | REQ 6, REQ 10, Tech D |
| **FR-11** | Synchronized Race Recording | Record any run into `recordings/` producing three synchronized artifacts: raw video (`original_<ts>.mp4`), annotated overlay video (`overlay_<ts>.mp4`), and CSV telemetry (`telemetry_<ts>.csv`) containing exact columns `time,frame,wheel,speed` at the source frame rate. | REQ 9 |
| **FR-12** | Headless Self-Verification & Benchmarking | Provide CLI scripts (`scripts/evaluate_video.py`, `scripts/verify_sim_laps.py`) that verify vision tracking across local `data/` videos (saving diagnostic frames to `tmp_debug/`) and prove autonomous lap completion (<60s, 0 off-track violations) across all simulator themes. | REQ 5, REQ 6, REQ 7 |

---

## 4. Non-Functional Requirements

| ID | Attribute | Specification & Target |
| :--- | :--- | :--- |
| **NFR-01** | Real-Time Performance | Vision + Control pipeline MUST achieve **≥ 25 FPS** (target **≥ 30 FPS**) and per-frame processing latency **≤ 35 ms** on standard laptop CPU at `640x480`. |
| **NFR-02** | Video Freshness (Zero Lag) | Live RTSP display and control decisions MUST operate on the latest available frame; frame buffer queuing delay MUST NOT grow over time. |
| **NFR-03** | Reliability & Safety | Unhandled exceptions, abrupt exits, or stalled live RTSP streams (`> 1.0 s` watchdog timeout) MUST never leave the RC car moving; context-manager `__exit__`, weakref-safe `atexit` hooks, and Emergency Stop MUST transmit the 10-packet stop+center sequence, and non-finite (`NaN`/`Inf`) inputs MUST clamp safely to neutral stop/center. |
| **NFR-04** | Color-Agnostic Generalization | The identical vision algorithm and codebase MUST complete full laps across light, dark, and gray track themes without modifying code or color thresholds. |
| **NFR-05** | Maintainability & OOP Standards | Strict package separation (`src/config`, `hardware`, `vision`, `control`, `simulation`, `recorder`, `gui`), Single Responsibility Principle, Python type hints everywhere, **zero magic numbers**, and structured docstrings (`Description`, `Args`, `Returns`) on every module/class/method. |
| **NFR-06** | Testability | Every non-GUI module MUST be covered by automated `pytest` unit and integration tests with 100% pass rate prior to merging. |
| **NFR-07** | Repository Hygiene | Heavy media files (`data/*.mp4`, `recordings/`, `tmp_debug/`) MUST be excluded via `.gitignore` and never committed to version control. |

---

## 5. System Architecture & Design Patterns

- **Strategy / Adapter Pattern (`CarInterface`)**: Both `RCCarDriver` (real UDP hardware) and `SimCarInterface` (virtual simulator) implement the same abstract `CarInterface` (`connect`, `send_control(wheel_pct, speed_pct)`, `emergency_stop`, `disconnect`). The autopilot and GUI remain completely agnostic to whether they are controlling a physical RC car or the simulator.
- **Producer-Consumer Threading (`LatestFrameGrabber`)**: A dedicated daemon thread reads from OpenCV `VideoCapture` as fast as the stream produces frames, overwriting a single lock-protected latest frame slot so consumers always read the freshest image.
- **Pipeline Pattern (`ColorAgnosticVisionPipeline`)**: Clean sequential stages (`ColorAgnosticPreprocessor` → `BottomUpLaneTracker` → `SlopeAnalyzer` → `TeslaOverlayRenderer`) exchanging strongly typed immutable/structured dataclasses (`VisionResult`).
- **Centralized Configuration (`src/config/settings.py` + `ProfileManager`)**: Single source of truth for all constants and JSON-backed runtime tuning profiles.

---

## 6. External Interfaces

### 6.1 Hardware UDP Control Interface
- **Transport**: UDP over IPv4 (`172.16.11.1:23458`), 16 bytes per datagram, 20 Hz cadence.
- **Byte Map**:
  - Bytes `0..8`: Header `ca 47 d5 00 00 00 00 00 66`
  - Byte `9`: Steering byte (`0x40` = 0% full left, `0x80` = 50% center, `0xC0` = 100% full right)
  - Byte `10`: Throttle byte (`0x80` = 0% stop, `0x84`..`0xB8` = forward speed 1–100%)
  - Byte `11`: Auxiliary byte (`0x80`)
  - Bytes `12..13`: Reserved (`0x00 0x00`)
  - Byte `14`: Checksum = `packet[9] ^ packet[10] ^ packet[11]`
  - Byte `15`: Footer (`0x99`)

### 6.2 Video Stream Interface
- **Live RTSP**: `rtsp://172.16.11.1/live/ch00_1` decoded via OpenCV/FFmpeg.
- **Recorded Video**: `.mp4`, `.avi`, `.mov`, `.mkv` files placed locally in `data/`.

### 6.3 Telemetry CSV File Interface
- **Location**: `recordings/telemetry_<YYYYMMDD_HHMMSS>.csv`
- **Header**: `time,frame,wheel,speed`
- **Row Format**: Elapsed seconds (`float`, 3 decimals), 0-indexed frame integer, wheel percentage (`0.0`–`100.0`), speed percentage (`0.0`–`100.0`).

### 6.4 User Interface (PyQt6 Mission Control)
- Dark-themed responsive desktop window (`>= 1280x780`) with non-blocking frame timer, live AR canvas, animated steering wheel widget, speedometer, 2D mini-map, race timer/lap HUD, mode/source/theme selectors, recording button, emergency stop button, and live parameter sliders.

---

## 7. Constraints & Assumptions
1. The laptop connects directly to the RC car's onboard WiFi access point (`172.16.11.1`) during live hardware runs.
2. Autonomous driving does not require reverse gear (`speed` ∈ `[0, 100]%`); reverse is reserved strictly for optional manual maneuvering.
3. All computer vision and simulation rendering must run comfortably in real time on a standard Windows/Linux laptop CPU without requiring a dedicated GPU.
