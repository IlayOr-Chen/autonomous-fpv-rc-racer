# Testing Strategy & Verification Plan (`docs/TESTING.md`)

**Project**: Autonomous FPV RC Racer — Ex4: *The Amazing Race*  
**Course**: Introduction to Software Engineering, Ariel University  
**Version**: 1.0 (Living Document — Updated Every Milestone)  
**Authors**: Ilay & Roie  

---

## 1. Testing Philosophy & Zero-Tolerance Policy

In a previous assignment, omitting a dedicated testing document and leaving algorithmic verification incomplete resulted in a 12-point penalty. For Ex4, we enforce a **Zero-Tolerance Quality Policy**:

1. Every software subsystem has dedicated automated `pytest` unit tests.
2. End-to-end integration tests verify the full pipeline (`Frame -> Vision -> Control -> CarInterface -> Recorder`).
3. Color-agnostic vision invariants are tested across **both light-mat and dark-mat synthetic frames** AND evaluated headlessly on **all real FPV videos in `data/`**.
4. Closed-loop autonomous driving is mathematically verified inside the simulator across **all 3 track color themes** (`>= 1` full lap in `< 60 s` with `0` off-track violations).
5. Manual live-demo acceptance tests validate GUI responsiveness, keyboard controls (`WASD`/Arrows), Emergency Stop (`SPACE`/`ESC`), and physical RC car safety.

---

## 2. Test Pyramid & Module Coverage Plan

| Layer | Test Module(s) | Scope & Key Assertions | Status |
| :--- | :--- | :--- | :--- |
| **Config & Hygiene** | `tests/test_config.py` | Named constants sanity, UDP base packet & bounds, `REAL_CHASSIS_PROFILE` vs `SIM_CHASSIS_PROFILE` & piecewise speed curve interpolation, `TunableProfile` validation (odd block size, real/sim speed bounds, `real_wheelbase_m`, `steering_trim`, `camera_center_offset_pct`, `invert_steering`, unknown keys), `ProfileManager` JSON save/load round-trip. | **Implemented & Passing** |
| **Hardware Comms** | `tests/test_udp_protocol.py`, `tests/test_frame_grabber.py` | 16-byte packet layout, **smooth deadzone (`±2` bytes, `3.0%` deadband)** & **asymmetric two-stage knee steering** (`64/61` normal -> `127/96` hairpin max past `90%`), **traction-capped throttle** (`0x80` instant stop, `0x8E..0xA6` fwd, `0x75..0x5C` rev), `steering_trim` & `invert_steering`, `RCCarDriver.update_calibration()`, `< 10 ms` (`0.058 ms`) manual UDP latency & duplicate-packet suppression, `NaN`/`Inf` fail-safe neutral mapping, exact XOR checksum, 20 Hz heartbeat, 10x stop+center burst, **process-isolated `IsolatedStreamGrabber`** (zero-orphan shutdown & `read_fresh()` / `stale_frames_dropped` freshness gate), non-blocking `LatestFrameGrabber` & `VideoFilePlayer` controls. | **Implemented & Passing** |
| **Vision Pipeline** | `tests/test_vision_pipeline.py`, `tests/test_slope_analyzer.py` | Horizon ROI cropping, **640px working-width latency (`9.54–11.45 ms` headless / `< 20 ms` w/ debug)**, **fail-closed road surface isolation**, **warm-floor hue rejection (`H ∈ [8, 55]`)** + color-agnostic HSV saturation-deviation channel, **polarity-aware mat surface validation** (light & dark mats), **3-line dual-border center reconstruction & non-straightening fallback**, **dynamic lane-width EMA adaptation**, **collinear glare-broken outer border merging**, vectorized **Solid-Border Opaque Wall Occlusion Mask**, strict **Near-PID Zone Gate**, `RoadBoundaryObserver`, tight bottom-up dash chaining, verified OpenCV slope signs, ground-plane `near_slope`/`far_slope`/`curvature_delta`, and Tesla AR HUD. | **Implemented & Passing** |
| **Control Loop** | `tests/test_control_loop.py` | **Decoupled `AutonomousEngineLoop`** background worker & `EngineDisplaySnapshot` isolation, **Real vs. Sim `ChassisKinematicsProfile` latency compensation & live-RC speed envelope (`30/28/16/24%`)**, **3-frame trusted temporal outlier relock + velocity decay on reject**, **unified Image-Space PD+FF Core + Corner Inner-Edge Protection (no double latency gain damping)**, **trusted-only anti-stall floor**, fast S-turn reversal, straight-line dropout grace, proportional inside-overshoot recovery, strict 3-tier hierarchy (`DASHED_TRACK`, `BOUNDARY_GUIDED_TURN`, opt-in `REVERSE_COUNTER_STEER`), Slow-In/Fast-Out speed scheduling, Master Speed preset scaling, and emergency stop override. | **Implemented & Passing** |
| **FPV Simulation** | `tests/test_simulation.py` | Bicycle/Ackermann kinematics, off-track detection, lap counter & 60s timer, autonomous lap completion (`2–3` laps `< 60 s`, `18.10–25.10 s` best, `0.074–0.181 m` CTE, `0` off-track) across `White Mat`, `Dark Asphalt`, and `High-Contrast Gray` at **Default & Turbo 100%**, **Sim-to-Real `realistic_mode=True`** (`170 ms` FIFO delay queue + glare/noise/jitter completing **2 laps, `23.37 s`, `0.168 m` CTE, `0` off-track**), closed-loop brisk counter-steer reverse recovery from BOTH sides, and left/right solid-border recovery back to dashed center line (`< 0.16 m` CTE). | **Implemented & Passing** |
| **Race Recorder** | `tests/test_recorder.py` | Synchronized creation of `original_<ts>.mp4`, `overlay_<ts>.mp4`, and `telemetry_<ts>.csv`; verifies readable video frames, exact `time,frame,wheel,speed` header, matching frame count, resize resilience, rapid same-second collision avoidance, and PNG screenshots. | **Implemented & Passing** |
| **Mission Control GUI** | `tests/test_gui.py` | Offscreen PyQt6 verification across Simulation (3 themes), Video File playback (Play/Pause/Step/Replay), non-blocking offline Live RC Car switch, autonomous RTSP stale-frame watchdog stop, paused-simulation duplicate-frame suppression, responsive `1280x680` zero-clipping layout (`EMERGENCY STOP` strictly inside viewport), 2-tab sidebar (`Control` + `Advanced Tuning` with hover tooltips + **Steering Trim**, **Camera Center Offset**, **Invert Hardware Steering** controls), Master `DRIVE SPEED` slider & 4 presets, `Auto-Recovery Reverse` toggle, `TuningPanel` block-size preservation, global `WASD` + `M` + `SPACE` hotkeys, synchronized Race Recording, and PNG screenshots. | **Implemented & Passing** |
| **System Integration** | `tests/test_integration.py` | Full end-to-end closed-loop tick from simulated FPV frame through `ColorAgnosticVisionPipeline`, `AutopilotController`, `SimCarInterface`, `TeslaOverlayRenderer`, and `RaceRecorder`; live stack `LatestFrameGrabber` → Vision → Autopilot → `RCCarDriver` 16-byte XOR UDP + 10x Emergency Stop; JSON profile persistence propagation. | **Implemented & Passing** |

---

## 3. Running Automated Tests & Headless Verification (`.venv`)

Activate the project's virtual environment first (see root [README.md](../README.md) for Windows Git Bash, PowerShell, CMD, and macOS/Linux activation commands):

```bash
# 1. Run the complete unit, GUI & integration test suite (184 tests across 10 test modules)
pytest -v

# 2. Verify 60-second autonomous lap completion across Default, Turbo 100% & Sim-to-Real 170ms+Noise (7 races + recovery)
python scripts/verify_sim_laps.py

# 3. Evaluate the dual-layer color-agnostic vision pipeline across all local FPV videos in data/
python scripts/evaluate_video.py
# Optional flags: --path data/4.mp4  --samples 4

# 4. Field horizon & live RC hardware calibration wizard
python scripts/track_setup.py --horizon
python scripts/track_setup.py --hardware
```

**Real-Video Verification Pass Criteria**:
- Processes every video in `data/` without runtime exceptions.
- Exports annotated diagnostic frames into `tmp_debug/eval/` (gitignored) for visual inspection of straightaways and tight hairpins.
- Reports per-video detection rate (%), steering smoothness (mean frame-to-frame delta %), average latency (ms), and FPS (`>= 25 FPS` target).
- Yellow center line tracks the active lane smoothly without jumping to classroom shoes, floor reflections, or neighboring track loops.

---

## 4. Manual Live-Demo Acceptance Checklist (Pre-Demo Gate)

Before any live demonstration or final submission, verify every item manually:

- [ ] **AC-01 — Instant Source Switching**: Switch smoothly between `Simulation`, `Video File (data/)`, and `Live RC Car (RTSP/UDP)` without UI freezes or crashes.
- [ ] **AC-02 — Manual Driving**: In `MANUAL` mode, drive the simulated car and physical RC car smoothly with `W/A/S/D` and Arrow keys while live AI overlay & telemetry remain active.
- [ ] **AC-03 — Autonomous Mode**: Toggle to `AUTONOMOUS` mode (`M` or GUI button); verify hands-free lane tracking, adaptive corner deceleration, and animated steering wheel alignment.
- [ ] **AC-04 — Emergency Stop Safety**: Press `SPACE`, `ESC`, or click the Big Red Emergency Stop button; confirm immediate `STOPPED` badge, `Speed: 0%`, `Wheel: 50%`, and 10x stop+center UDP packets dispatched on hardware.
- [ ] **AC-05 — Simulator Multi-Theme Invariance**: Switch between `White Mat / Black Lines`, `Dark Asphalt / White Lines`, and `High-Contrast Gray`; verify automatic polarity switches and the car completes laps cleanly on all 3 themes.
- [ ] **AC-06 — Video Playback Controls**: Open a video from `data/` and verify Play, Pause, Loop, Step-Frame, and Replay controls update the yellow lane overlay and `Wheel`/`Speed` HUD cleanly.
- [ ] **AC-07 — Race Recording Output**: Click `RECORD RACE`, run for 10+ seconds, stop recording, and confirm `recordings/` contains valid `original_<ts>.mp4`, `overlay_<ts>.mp4`, and `telemetry_<ts>.csv` (`time,frame,wheel,speed`).
- [ ] **AC-08 — Live Parameter Persistence**: Adjust ROI and PID sliders in the sidebar, click Save Config, restart the app, and confirm values reload identically.

---

## 5. Requirement-to-Test Traceability Matrix

| Requirement | Verification Method | Automated Test / Script | Status |
| :--- | :--- | :--- | :---: |
| **REQ 1** (Repo, README, `.gitignore`) | Automated + Hygiene Audit | `git status --untracked-files=all`, `tests/test_config.py` | **PASS** |
| **REQ 2** (`docs/SRS.md`) | Formal Review & Cross-Check | `docs/SRS.md` (`FR-01`–`FR-12`, `NFR-01`–`NFR-07`) | **PASS** |
| **REQ 3** (`docs/SIMULATION_REVIEW.md`) | Comparative Technical Review | `docs/SIMULATION_REVIEW.md` (5 simulators, weighted matrix) | **PASS** |
| **REQ 4** (Interactive Multi-Theme Sim) | Unit + Offscreen GUI | `tests/test_simulation.py`, `tests/test_gui.py` | **PASS** |
| **REQ 5** (Autonomous Sim Lap <60s, 0 Off-Track) | Closed-Loop Automated Proof | `tests/test_simulation.py`, `scripts/verify_sim_laps.py` | **PASS** |
| **REQ 6** (Real FPV Videos + Yellow Centerline) | Unit + Real-Video Headless | `tests/test_vision_pipeline.py`, `tests/test_slope_analyzer.py`, `scripts/evaluate_video.py` | **PASS** |
| **REQ 7** (Tuning & Benchmark) | Multi-Stage Calibration + CLI | `docs/BENCHMARK.md`, `tests/test_config.py`, `scripts/` | **PASS** |
| **REQ 8** (Separate Test Doc + Pytest) | Dedicated Document + 184 Tests | `docs/TESTING.md`, `pytest` (`184 passed`) | **PASS** |
| **REQ 9** (Synchronized Recorder + CSV) | Unit + Integration + GUI | `tests/test_recorder.py`, `tests/test_integration.py`, `tests/test_gui.py` | **PASS** |
| **REQ 10** (Demo GUI, Manual/Auto, E-Stop) | Hardware + Control + GUI | `tests/test_udp_protocol.py`, `tests/test_control_loop.py`, `tests/test_gui.py` | **PASS** |
| **REQ 11** (Results & Conclusion) | Final Synthesis Report | `docs/RESULTS.md`, `README.md` | **PASS** |

---

## 6. Automated Test Execution Log

| Milestone | Command | Tests Passed | Failures | Notes |
| :--- | :--- | :---: | :---: | :--- |
| Milestone 1 (`docs/setup-and-srs`) | `pytest` | **19 passed** | 0 | Config constants, UDP spec invariants & `ProfileManager` validation/JSON round-trip |
| Milestone 2 (`feature/car-comms`) | `pytest` | **54 passed** | 0 | Added 35 tests for 16-byte UDP protocol, XOR checksum, 20 Hz heartbeat, 10x safety stop, `LatestFrameGrabber` & `VideoFilePlayer` |
| Milestone 3 (`feature/vision-pipeline`) | `pytest` + `scripts/evaluate_video.py` | **67 passed** | 0 | Added 13 color-agnostic vision, slope, polarity, clutter/adjacent-lane & AR renderer tests + evaluated all 5 real FPV videos (`data/4.mp4`–`8.mp4`) |
| Milestone 4 (`feature/controller-pid`) | `pytest` | **77 passed** | 0 | Added 10 PID, curvature feedforward, adaptive speed, manual WASD & emergency stop tests; integrated `AutopilotController` into `scripts/evaluate_video.py` |
| Milestone 5 (`feature/simulator`) | `pytest` + `scripts/verify_sim_laps.py` | **83 passed** | 0 | Added 6 simulator & multi-theme autonomous lap tests proving >= 1 lap < 60s with 0 off-track violations across all 3 track color themes |
| Milestone 6 (`feature/recording-and-csv`) | `pytest` | **86 passed** | 0 | Added 3 synchronized recorder tests verifying raw MP4, overlay MP4, exact `time,frame,wheel,speed` CSV schema, exception finalization, and PNG screenshots |
| Milestone 7 (`feature/gui-dashboard`) | `pytest` | **87 passed** | 0 | Added offscreen PyQt6 Mission Control GUI test verifying Simulation themes, Video File controls, WASD/Mode/Emergency-Stop hotkeys, Recording & Screenshots |
| Milestone 8 (`test/full-suite`) | `pytest` + `scripts/evaluate_video.py` + `scripts/verify_sim_laps.py` | **90 passed** | 0 | Added 3 full-stack end-to-end integration tests (Sim+Recorder, Live Grabber+UDP+E-Stop, Profile Persistence); re-verified all 5 real videos & all 3 sim themes with final calibrated profile |
| Final Audit (`audit/tough-grader-fixes`) | `pytest -v` + AST audit + `scripts/verify_sim_laps.py` + `scripts/evaluate_video.py` | **97 passed** | 0 | Added 7 hardening/regression tests (`NaN` safety, non-blocking RTSP open & auto-reconnect, live watchdog stop, paused recording dedup, collision-free filenames, `TuningPanel` block-size preservation); verified 0 errors & 0 magic numbers across 52 Python files |
| Performance & Recovery Upgrade (`feat/near-field-cruise-recovery`) | `pytest -v` + AST audit + `scripts/verify_sim_laps.py` + `scripts/evaluate_video.py` | **105 passed** | 0 | Added 8 tests for `320px` near-field vision far-band rejection, Target Cruise Speed & slope-rate scaling, steering slew-rate limiter, oscillation `STABILIZE`, bounded `RECOVERY_REVERSE` retry cap, closed-loop simulator off-track recovery, and GUI cruise/recovery controls; verified **4 laps/60s (`0` off-track)** on all 3 sim themes, **7.6–8.0 ms (`125–132 FPS`)** on all 5 real videos, and **0 syntax/import/docstring/type-hint/magic-number issues** across all 53 Python files |
| UX & Dashed-Line Lock Upgrade (`fix/gui-layout-master-speed-dash-lock`) | `pytest -v` + AST audit + `scripts/verify_sim_laps.py` + `scripts/evaluate_video.py` | **111 passed** | 0 | Added 6 tests for color-agnostic dashed-vs-solid border rejection (White Mat & Dark Asphalt) and closed-loop left/right border recovery back to dashed center, plus extended GUI tests for responsive `1280x680` zero-clipping layout, 2-tab sidebar (`Control` / `Advanced Tuning` + hover tooltips), and Master `DRIVE SPEED` 4-preset scaling; verified **4 laps/60s (`13.50–13.53 s`, `0.072–0.074 m` CTE, `0` off-track)** on all 3 sim themes, **99.5%–99.9% direct lock / 100% track (`9.20–9.69 ms`, `103.2–108.7 FPS`)** on all 5 real videos, and **0 AST/magic-number issues** across 53 Python files |
| Hybrid Racing Control Upgrade (`feat/stanley-pure-pursuit-racing`) | `pytest -v` + AST audit + `scripts/verify_sim_laps.py` + `scripts/evaluate_video.py` | **121 passed** | 0 | Added 10 tests for ground-plane dashed-line `near_slope`/`far_slope`/`curvature_delta` (corner entry, apex exit & vanishing-point invariance), Hybrid Stanley + Pure Pursuit full steering lock & speed-adaptive lookahead, 3-phase Slow-In/Fast-Out speed scheduling (`STRAIGHT`/`BRAKE_ENTRY`/`APEX_ACCEL`), adaptive corner slew unlocking, upgraded brisk reverse speed (Manual, Recovery & UDP), bilateral left/right counter-steer recovery, and Turbo 100% zero-off-track laps; verified **4 laps/60s (`12.37–12.50 s`, `0.098–0.099 m` CTE, `0` off-track, `104–136 FPS`)** on all 3 sim themes, **99.5%–99.9% direct lock / 100% track (`6.18–7.25 ms`, `137.9–161.8 FPS`)** on all 5 real videos, and **0 AST/magic-number issues** across 54 Python files |
| Real-Car Vision & Hardware Overhaul (`fix/pure-dashed-near-slope-rc-cal`) | `pytest -v` + AST audit + `scripts/verify_sim_laps.py` + `scripts/evaluate_video.py` | **130 passed** | 0 | Added 9 tests for Pure Dashed-Center-Line rejection of solid borders, horizontal mat edges & floor tile grout (White & Dark mats), Near-Slope Dominance + straight-line anti-drift deadband + slope-sign invariants, Hard Turn Commitment holding `> 80%` lock across 10 blank mid-turn frames without flipping opposite, real-RC throttle/steering deadzone + trim + invert + `RCCarDriver.update_calibration()`, and Tab 2 real-RC calibration widgets; verified **0 mid-turn sign flips across all 5,268 real frames (down from 38)**, **4.41–4.82 ms (`207.6–226.8 FPS`)**, **3 laps/60s (`15.27–15.47 s`, `0.118–0.121 m` CTE, `0` off-track)** across all 3 sim themes + off-track recovery PASS, and **0 AST/magic-number issues** across 54 Python files |
| Advanced Racing Upgrade (`feat/homography-turn-memory-latency-hud`) | `pytest -v` + AST audit + `scripts/verify_sim_laps.py` + `scripts/evaluate_video.py` | **140 passed** | 0 | Added 10 tests for shaded white-mat contrast-tail polarity invariance, multi-zone `bend_metric` + `TemporalLaneFilter` outlier gate & `dt` confidence decay, `GroundPlaneProjector` homography + periodicity, `TurnMemoryPlanner` upcoming-turn buffering & blind-turn execution, `LatencyCompensator` bicycle forward pose prediction, preview speed hysteresis/asymmetric slew/anti-stall/brief-gap crawl, `SHORT_REVERSE_REACQUIRE`, companion `diagnostics_<ts>.csv`, and Game-Style Glowing Checkpoint Circles HUD; verified **0 mid-turn sign flips (`2.54–4.50%` steering delta, `11.88–13.22 ms` / `75.7–84.2 FPS`)**, **3 laps/60s (`0.120–0.123 m` CTE, `0` off-track)** on all 3 sim themes + off-track recovery PASS, and **0 AST/magic-number issues** across 58 Python files |
| Live-Run 90°-Lock, Clutter Rejection & 58-FPS Decoupled Upgrade (`fix/live-90-lock-corridor-58fps`) | `pytest -v` + AST audit + `scripts/verify_sim_laps.py` + `scripts/evaluate_video.py` | **146 passed** | 0 | Added 6 tests for 90° left/right Turn Queue true `0%/100%` full-lock hold on dash dropout, straight-line anti-drift EMA lock (`47%–53%` under jitter), Turbo 100% early braking + brake pulse + independent safe corner speed cap, handwritten `#2` & bare-floor smudge rejection (Pick's-theorem solidity, peak local contrast & solid-border bridge blocking), and expandable **Hardware Max Turn Range** UDP bounds (`±96`, `±127`); upgraded `scripts/verify_sim_laps.py` to verify BOTH Default and Turbo 100% across all 3 themes (**3 laps/60s, `17.27–17.70 s`, `0.130–0.135 m` CTE, `0` off-track** + recovery PASS), `data/4–8.mp4` (**100% track, `5.84–7.17 ms` / `139.5–171.3 FPS`**), `1280x720` live replay (**58.2 FPS** with active async dual-MP4 recording, up from `11.6–14.7 FPS`), and **0 AST/magic-number issues** across 58 Python files |
| Dual-Layer Vision, 3-Tier Control, Ultra-Low-Latency RTSP & Field Setup (`feat/homography-turn-memory-latency-hud`) | `pytest -v` + AST audit + `scripts/verify_sim_laps.py` + `scripts/evaluate_video.py` + `scripts/track_setup.py --horizon --dry-run` | **155 passed** | 0 | Added 9 tests covering `RoadBoundaryObserver` (White & Dark mat separation without pulling dashes), Tier-2 `BOUNDARY_GUIDED_TURN` (left/right full lock away from wall with 0 opposite flips), Tier-3 `REVERSE_COUNTER_STEER` (exiting cleanly on EITHER solid border OR dashes with anti-oscillation cooldown), 2-frame straight outlier resistance, ultra-low-latency `LatestFrameGrabber` (`grab()`/`retrieve()` + `frame_age_ms`), and `scripts/track_setup.py` horizon cutoff estimator (`y = 271px / 0.567` on `data/4–8.mp4`); verified **3 laps/60s (`17.27–17.77 s`, `0.127–0.134 m` CTE, `0` off-track)** across ALL 3 themes at Default & Turbo 100% + recovery PASS, `data/4–8.mp4` (**100% track, `10.07–14.24 ms` / `70.2–99.3 FPS`**), and **0 AST/magic-number issues** across all 60 Python files |
| Solid-Border Opaque Wall Occlusion Mask, Near-PID Gate & Wall-Follow Fallback (`feat/homography-turn-memory-latency-hud`) | `pytest -v` + AST audit + `scripts/verify_sim_laps.py` + `recordings/` forensics | **160 passed** | 0 | Added 5 tests covering opaque solid-wall occlusion masking beyond-wall dashes (White Mat & Dark Asphalt), Near-PID zone gating rejecting far-only dashes & triggering `BOUNDARY_GUIDED_TURN`, and hairpin front-wall follow commanding full `0%/100%` lock toward the open corridor; verified **3 laps/60s (`17.47–18.23 s`, `0.132–0.141 m` CTE, `0` off-track, `48.5–55.7 FPS`)** across ALL 3 themes at Default & Turbo 100% + recovery PASS, real `recordings/` beyond-wall locks cut **-68.4%** (`95→30`) & far-only locks cut **-83.9%** (`118→19`) at `47.0–48.1 FPS`, and **0 AST/magic-number issues** across all 60 Python files |
| Full Architectural & Real-Car Performance Overhaul (`feat/homography-turn-memory-latency-hud`) | `pytest -v` + AST audit + `scripts/verify_sim_laps.py` + `scripts/evaluate_video.py` | **173 passed** | 0 | Added 13 tests covering `< 10 ms` (`0.058 ms`) manual UDP latency & duplicate-packet suppression, vectorized `< 20 ms` (`0.64 ms` wall mask) vision, Windows `spawn`-safe process-isolated `IsolatedStreamGrabber` + `read_fresh()` freshness gate, decoupled `AutonomousEngineLoop` worker thread, asymmetric two-stage knee steering (`62/64 -> 127/96` past `90%`) + traction throttle cap (`0x8E..0xA6`) + `0% -> 0x80` braking, active `170 ms` latency compensation, fast 2-frame S-turn reversal, straight-line dropout grace, color-agnostic HSV saturation deviation, collinear glare-broken outer border merging, and **Sim-to-Real `realistic_mode=True` (`170 ms` delay + glare/noise/jitter)**; verified **7/7 sim races with `0` off-track** (3 laps Default `18.07–18.23 s`, 3 laps Turbo 100% `17.53–17.73 s`, **2 laps Sim-to-Real `23.33 s`, `0.127 m` CTE** + recovery PASS), `data/4–8.mp4` (**`12.11–15.56 ms` / `64.3–82.6 FPS`**, `0` flips), and **0 AST/magic-number issues** across all **62** Python files |
| Live-Run Clutter & Thin Corner-Wall Hardening (`feat/homography-turn-memory-latency-hud`) | `pytest -v` + AST audit + `scripts/verify_sim_laps.py` + `recordings/` (`15:36` & `15:19`) | **175 passed** | 0 | Added 2 tests verifying thin foreshortened horizontal corner solid borders (`19×1` open-then-close in upper/mid ROI) block beyond-wall `#2`/clutter and `configure_source_roi(is_live_rc=True)` lowers the red horizon (`real_car_roi_top_ratio = 0.61`) for the physical RC camera; added sequential dash-chain slope-prior, size-consistency & bottom-clip-safe perspective area gating + bare-floor polarity guard; verified **7/7 sim races with `0` off-track**, `15:36` & `15:19` live `1280x720` replays at `93–100 FPS` with `#2` & mid-turn flips eliminated, and **0 AST/magic-number issues** across all **62** Python files |
| Deep Algorithm, Physics & 640px Vision Fix (`feat/homography-turn-memory-latency-hud`) | `pytest -v` + AST audit + `scripts/verify_sim_laps.py` + 640px speed profiler | **184 passed** | 0 | Added 9 tests covering `REAL_CHASSIS_PROFILE` vs `SIM_CHASSIS_PROFILE` & piecewise speed curve, fail-closed road isolation + warm-floor hue rejection (`H ∈ [8, 55]`), polarity-aware mat surface validation (light & dark mats), 3-line dual-border center reconstruction + non-straightening fallback, dynamic lane-width EMA adaptation, 3-frame temporal relock + velocity decay on reject, unified Image-Space PD+FF + Corner Inner-Edge Protection (no double latency gain damping) + trusted-only anti-stall floor, and smooth `±2`-byte / `3.0%` center deadband steering; verified **640px vision at `9.54–11.45 ms` (`87.3–104.9 FPS` headless)**, **7/7 sim races with `0` off-track** (including Turbo 100% & Sim-to-Real `170 ms + Noise`: 2 laps, `23.37 s`, `0.168 m` CTE + recovery PASS), and **0 syntax/import/docstring/type-hint/magic-number issues** across all **62** Python files |
