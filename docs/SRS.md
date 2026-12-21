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
| **FR-01** | Process-Isolated Video Acquisition & Freshness Gate | Acquire frames from live RTSP (`rtsp://172.16.11.1/live/ch00_1`), local video files (`data/`), or the built-in FPV simulator through a unified interface. `IsolatedStreamGrabber` runs live RTSP/UDP capture & decode in a Windows `spawn`-safe background OS process (`multiprocessing` + bounded `Queue(maxsize=1)` + `atexit` zero-orphan cleanup) eliminating main-process Python GIL contention, configures `OPENCV_FFMPEG_CAPTURE_OPTIONS` (`rtsp_transport;udp|fflags;nobuffer|flags;low_delay|max_delay;0` + TCP fallback) and `CAP_PROP_BUFFERSIZE=1`, and enforces an explicit **Frame Freshness Gate** (`max_frame_age_ms = 350 ms`, `read_fresh()`, `stale_frames_dropped`) while exposing live `frame_age_ms` to HUD and `LatencyCompensator`. | REQ 6, REQ 10, Tech A |
| **FR-02** | Separated Horizon ROI & 640px Working Width | Crop incoming frames to a configurable lower Region of Interest with strictly separated horizons (`sim_roi_top_ratio = 0.52` for simulator vs. `real_roi_top_ratio = 0.50` for physical RC camera), mask the distant top 8% far-field band (`FAR_FIELD_IGNORE_TOP_RATIO = 0.08`) to ignore horizon clutter/loops, and run internal CV at full `640px` working width (`VISION_WORKING_WIDTH_PX`) with a compact `3x3` morphological close kernel (`MORPH_CLOSE_KERNEL_SIZE = 3`) so adjacent far dashes stay distinct. | REQ 6, Tech B |
| **FR-03** | Color-Agnostic Polarity, HSV Saturation Deviation & Road Isolation | Convert working ROI to grayscale luminance + CLAHE illumination normalization, fuse a **color-agnostic HSV saturation-deviation channel** (band-median deviation via uint8 SIMD `cv2.absdiff`, zero hardcoded hues) to recover glare-washed markings, automatically detect marking polarity (`DARK_LINES_ON_LIGHT_ROAD` vs. `LIGHT_LINES_ON_DARK_ROAD`, with optional GUI override), and isolate the bottom-anchored road surface. | REQ 4, REQ 6, Tech B |
| **FR-04** | Dual-Layer Vision (Collinear Wall Merging + Vectorized Opaque Wall Mask + Near-PID Pure Dashed Center) | Detect solid borders FIRST via `RoadBoundaryObserver`, bridge glare-fractured outer borders via collinear segment merging (`_bridge_collinear_wall_gaps`), and apply a vectorized sub-millisecond (`0.64 ms`) `drivable_corridor_mask` that blocks all beyond-wall clutter (`#2`, shoes, adjacent loops) strictly BEFORE dash extraction. Enforce `NEAR_PID_ZONE_RATIO = 0.54` (`near_dashed_valid`) so far-only dashes never pull steering, project valid bottom-up dash chains via `GroundPlaneProjector`, and render glowing checkpoint circles, guardrail lines, 3-tier state badge, queued turn, and `Age: X.X ms`. | REQ 6, Tech B |
| **FR-05** | Source-Aware Latency-Compensated 3-Tier Autonomous Control | Tier 1 (`DASHED_TRACK`): Active `170 ms` real-car latency compensation (`configure_source_latency`, `0 ms` in ideal sim), normalized image-space PD + speed-adaptive lookahead blend, fast 2-frame S-turn lock reversal, 3-frame straight-line dropout grace, and proactive front-wall slowdown. Tier 2 (`BOUNDARY_GUIDED_TURN`): Corridor centering between dual borders or hairpin wall-follow with inside-cut & wall-collision guard releasing stale turn commitments up to **TRUE `0.0%`/`100.0%` full lock**. Tier 3 (`REVERSE_COUNTER_STEER`): Opt-in (`enable_auto_reverse_recovery = False` default for live racing, enabled in simulation) brisk counter-steered recovery exiting once borders or dashes reappear. | REQ 5, REQ 6, Tech C |
| **FR-06** | Asymmetric Two-Stage "Knee" Steering, Traction-Capped Throttle & Safety | Build 16-byte UDP packets (`ca 47 d5 ... 99`) with Byte 9 **asymmetric two-stage knee steering** (`steering_normal_left=64` / `steering_normal_right=64` up to `steering_knee_threshold=0.90`, snapping to `steering_max_left=127` / `steering_max_right=115` past `90%`, `0x80 + steering_trim` center with `trim=-8`, smooth ±2-byte deadzone jump outside `±3.0%` center deadband, optional `invert_steering`), Byte 10 traction-capped throttle (`0x80` instant neutral stop, `[0x85, 0xA6]` measured forward, `[0x7B, 0x5C]` reverse), and Byte 14 XOR checksum. Maintain 20 Hz heartbeat on a dedicated thread, deduplicate immediate UDP writes (`< 1 ms` latency, zero flooding), and send 10x stop+center packets on exit, error, or E-Stop. | Hardware Spec, REQ 10 |
| **FR-07** | Interactive Multi-Theme FPV Simulator + Digital Twin & F1 Circuit | Provide a playable Python FPV simulator with straights, 90° turns, U-turn hairpins, solid borders, dashed center line, room horizon, Ackermann/bicycle kinematics, lap counter, 60-second race timer, off-track detection, 2D mini-map, **6 selectable themes** (`White Mat / Black Lines`, `Dark Asphalt / White Lines`, `High-Contrast Gray`, `Pink Mat / Black Lines`, `Pink Track #4 (Real Mini-RC)` digital twin, and `F1 Grand Prix Circuit`), AND an optional **Sim-to-Real `realistic_mode=True`** injecting `170 ms` FIFO command delay + seeded overhead glare, Gaussian readout noise, and `±2 px` vibration jitter. | REQ 4, REQ 5 |
| **FR-08** | Dual Control Modes & Zero-Lag Emergency Stop | Support instant switching between `AUTONOMOUS` and `MANUAL` (`WASD`/Arrows with Windows key auto-repeat filtering so holding keys never injects `STOP`) in Simulation and Live RC modes, plus `< 1 ms` Emergency Stop (`SPACE`, `ESC`, Big Red GUI button). | REQ 10 |
| **FR-09** | Video Playback Controls | Allow loading any video from `data/` with Play, Pause, Loop, Step-Frame, and Replay controls, feeding frames through the exact same Vision + Control pipeline. | REQ 6 |
| **FR-10** | Decoupled Background Driving Engine (`AutonomousEngineLoop`) & Responsive 2-Tab PyQt6 GUI | Execute the real-time `Grab -> Vision -> Autopilot -> UDP -> Async Recording` cycle in a dedicated `AutonomousEngineLoop` worker thread publishing immutable `EngineDisplaySnapshot` frames behind a microsecond lock so heavy PyQt6 UI repaints (~25 Hz) NEVER delay control or UDP output. Present a responsive 72%/28% zero-clipping layout with **`Control`** (2D mini-map, race metrics, steering wheel, speedometer, Master `DRIVE SPEED` slider + 4 presets) and **`Advanced Tuning`** (hover-tooltip sliders including Asymmetric Knee Steering, Traction Floor/Ceiling, Trim, Camera Offset, Latency Comp, and Auto-Recovery Reverse toggle). | REQ 6, REQ 10, Tech D |
| **FR-11** | Synchronized Async Race Recording | Record any run into `recordings/` using a non-blocking background writer queue (`RECORDER_QUEUE_MAX_FRAMES = 90`) producing raw video (`original_<ts>.mp4`), annotated overlay video (`overlay_<ts>.mp4`), CSV telemetry (`telemetry_<ts>.csv` with exact columns `time,frame,wheel,speed`), and companion `diagnostics_<ts>.csv`. | REQ 9 |
| **FR-12** | Headless Self-Verification & Field Calibration Wizard | Provide CLI utilities (`scripts/evaluate_video.py`, `scripts/verify_sim_laps.py`, and `scripts/track_setup.py --horizon` / `--hardware`) that calibrate horizon cutoff & live RC asymmetric knee/traction parameters directly into `config/default_profile.json`, evaluate local `data/` videos, and prove autonomous Default, Turbo 100%, and Sim-to-Real `170 ms + Noise` lap completion (<60s, 0 off-track). | REQ 5, REQ 6, REQ 7 |

---

## 4. Non-Functional Requirements

| ID | Attribute | Specification & Target |
| :--- | :--- | :--- |
| **NFR-01** | Real-Time Performance | Dual-layer Vision (with HSV saturation deviation + collinear wall merging + vectorized wall occlusion) + 3-Tier Control MUST achieve **≥ 30 FPS** (achieved **64.3–82.6 FPS / 12.11–15.56 ms** on `848x478` real videos, **`0.64 ms`** 720p wall mask, and **`0.058 ms`** manual UDP dispatch) on standard laptop CPU without GPU. |
| **NFR-02** | Video Freshness (Zero Lag) | Live RTSP capture runs in a separate OS process (`IsolatedStreamGrabber`) with bounded `Queue(maxsize=1)` and an explicit `max_frame_age_ms = 350 ms` freshness gate; frame buffer queuing delay MUST NOT grow over time and stale frames are dropped rather than steered upon. |
| **NFR-03** | Reliability & Safety | Unhandled exceptions, abrupt exits, or stalled live RTSP streams (`> 1.0 s` watchdog timeout) MUST never leave the RC car moving; context-manager `__exit__`, weakref-safe `atexit` hooks, and Emergency Stop MUST transmit the 10-packet stop+center sequence, clean up child decoder processes with zero orphans, and clamp non-finite (`NaN`/`Inf`) inputs safely to neutral stop/center. |
| **NFR-04** | Color-Agnostic Generalization | The identical vision algorithm and codebase MUST complete full laps across light, dark, and gray track themes without modifying code or hardcoding RGB/HSV hue masks. |
| **NFR-05** | Maintainability & OOP Standards | Strict package separation (`src/config`, `hardware`, `vision`, `control`, `simulation`, `recorder`, `gui`), Single Responsibility Principle, Python type hints everywhere, **zero magic numbers**, top-level imports only, and structured docstrings (one-sentence summary + `input:` + `output:`) on every module/class/method across all **66** Python files. |
| **NFR-06** | Testability & Input Validation | Every non-GUI module, offscreen GUI workflow, and Ex1 malformed-input/fault-injection edge case (`NaN`/`Inf`, negative/OOB CSV & HUD clamping, non-monotonic timestamps, corrupt JSON fallback, invalid frame shapes) MUST be covered by automated `pytest` tests (**258/258 passing**) prior to merging. |
| **NFR-07** | Repository Hygiene | Heavy media files (`data/*.mp4`, `recordings/`, `tmp_debug/`) MUST be excluded via `.gitignore` and never committed to version control. |

---

## 5. System Architecture & Design Patterns

- **Strategy / Adapter Pattern (`CarInterface`)**: Both `RCCarDriver` (real UDP hardware) and `SimCarInterface` (virtual simulator) implement the same abstract `CarInterface` (`connect`, `send_control(wheel_pct, speed_pct)`, `emergency_stop`, `disconnect`). The autopilot and GUI remain completely agnostic to whether they are controlling a physical RC car or the simulator.
- **Process Isolation & Decoupled Real-Time Worker (`IsolatedStreamGrabber` + `AutonomousEngineLoop`)**: Live RTSP decoding runs in a Windows `spawn`-safe child process (`Queue(maxsize=1)` + freshness gate), feeding a dedicated background `AutonomousEngineLoop` worker thread that executes Vision + Autopilot + UDP + Async Recording independently of PyQt6 UI repaints.
- **Pipeline Pattern (`ColorAgnosticVisionPipeline`)**: Clean sequential stages (`ColorAgnosticPreprocessor` with HSV saturation deviation → `RoadBoundaryObserver` with collinear wall-gap merging & vectorized opaque wall occlusion → `BottomUpLaneTracker` with Near-PID gate → `SlopeAnalyzer` → `TeslaOverlayRenderer`) exchanging strongly typed dataclasses (`VisionResult`).
- **State Machine Pattern (`DrivingStateMachine`)**: Explicit 4-state supervisor (`NORMAL_DRIVE`, `STABILIZE`, `RECOVERY_REVERSE`, `REACQUIRE`) wrapping `HybridStanleyPurePursuitController`, `PIDSteeringController` (integral/derivative trim), and 3-phase Slow-In/Fast-Out `AdaptiveSpeedController` inside `AutopilotController` with adaptive corner steering authority, anti-oscillation guard, and brisk counter-steer reverse recovery.
- **Centralized Configuration (`src/config/settings.py` + `ProfileManager`)**: Single source of truth for all constants and JSON-backed runtime tuning profiles.

---

## 6. External Interfaces

### 6.1 Hardware UDP Control Interface
- **Transport**: UDP over IPv4 (`172.16.11.1:23458`), 16 bytes per datagram, 20 Hz cadence.
- **Byte Map**:
  - Bytes `0..8`: Header `ca 47 d5 00 00 00 00 00 66`
  - Byte `9`: Steering byte (asymmetric two-stage knee curve around `0x80 + steering_trim` with `trim=-8`: normal `64` Left / `64` Right up to `90%` deflection, sharply expanding to `127` Left / `115` Right past `steering_knee_threshold = 0.90`, safely clamped `[0, 255]`, smooth `±2`-byte mechanical deadzone jump outside `±3.0%` deadband, optional `invert_steering`)
  - Byte `10`: Throttle byte (`0x80` = 0% instant neutral braking/stop, `0x85`..`0xA6` = measured traction-calibrated forward 1–100%, `0x7B`..`0x5C` = deadzone-compensated brisk reverse -1%..-100% when enabled)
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
- Dark-themed responsive desktop window (`min 1024x620`, default `1280x720`, zero clipping on 125%–150% DPI Windows laptops) with a 72% `KeepAspectRatio` FPV AR canvas, always-visible top source bar & bottom `RECORD RACE` / `EMERGENCY STOP` deck, and a 28% **2-tab sidebar** (`Control` default tab with zero scrollbar: 2D mini-map, compact telemetry, rotating steering wheel, speedometer, Master `DRIVE SPEED` slider + 4 presets; `Advanced Tuning` tab with hover tooltips on every engineering slider & Save/Load JSON controls).

---

## 7. Constraints & Assumptions
1. The laptop connects directly to the RC car's onboard WiFi access point (`172.16.11.1`) during live hardware runs.
2. Normal autonomous racing operates strictly in forward gear (`speed` ∈ `[0, 100]%`); brisk deadzone-compensated reverse (`0x75`..`0x5C`) is gated explicitly to Manual mode (`S`/Down) and opt-in `RECOVERY_REVERSE` off-track recovery.
3. All computer vision and simulation rendering must run comfortably in real time on a standard Windows/Linux laptop CPU without requiring a dedicated GPU.
