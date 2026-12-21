# Technical Review of FPV RC Car Simulations

**Project**: Autonomous FPV RC Racer — Ex4: *The Amazing Race*  
**Course**: Introduction to Software Engineering, Ariel University  
**Authors**: Ilay & Roie  

---

## 1. Objective

Before committing to a simulation environment for developing, tuning, and verifying our real-time autonomous driving loop, we evaluated five leading robotics and autonomous-driving simulation platforms. Our goal was to select a simulator that:

1. Accurately mirrors our **low-mounted, wide-angle forward FPV camera** geometry on flat indoor racing mats.
2. Runs in **real time (≥ 30 FPS) on a standard laptop CPU** without heavy GPU or Linux-only dependencies.
3. Connects **directly in-process** to the exact same Python Vision + PID Control pipeline used on the physical RC car.
4. Supports **instant track color/theme switching** (White Mat / Dark Asphalt / High-Contrast Gray / Pink Mat / `Pink Track #4 (Real Mini-RC)` / `F1 Grand Prix Circuit`) to prove our color-agnostic vision algorithm works across unseen mats and racing circuits.
5. Provides **deterministic headless execution** inside `pytest` for automated lap-completion CI checks.

---

## 2. Candidate Platforms Evaluated

### 2.1 DonkeyCar Simulator (Unity / Gym-DonkeyCar)
- **Overview**: Popular Unity-based 3D RC car simulator designed for the DonkeyCar open-source self-driving platform, communicating over TCP/JSON with Python clients.
- **Pros**:
  - Realistic 3D RC tracks with shadows, lighting, and camera distortion.
  - Built specifically around small-scale RC cars and FPV vision workflows.
- **Cons**:
  - Requires downloading and running a large external Unity binary (~1+ GB) and managing TCP socket serialization latency.
  - Hard to customize into Ariel University's flat indoor mat geometry (tight 90° turns, hairpins, dashed center lines, classroom horizon) or switch mat polarity on the fly.
  - Difficult to run deterministically inside lightweight headless `pytest` suites on Windows.

### 2.2 Gazebo + ROS 2
- **Overview**: Industry-standard 3D physics engine (ODE/Bullet/DART) paired with ROS 2 sensor plugins (camera, Ackermann steering, LiDAR).
- **Pros**:
  - High-fidelity rigid-body dynamics, tire friction modeling, and accurate pinhole camera projection.
  - Standard in professional robotics research.
- **Cons**:
  - Heavyweight Linux-first toolchain (ROS 2 + Gazebo on Windows requires WSL2/Docker and complex GPU passthrough).
  - High setup overhead violates the project's **KISS & Fun** and rapid cross-platform demo goals.
  - Slow headless CI execution compared to pure Python.

### 2.3 Webots
- **Overview**: Cross-platform open-source 3D robot simulator (Cyberbotics) with Python controller APIs and built-in Ackermann vehicle models.
- **Pros**:
  - Cleaner cross-platform installer than Gazebo (native Windows support) with good Python bindings.
  - Supports custom floor textures and camera sensors.
- **Cons**:
  - Still requires installing a heavy external desktop simulator (~500 MB+) separate from the Python repository.
  - Integrating live interactive driving, instant track-theme toggling, and synchronized Mission Control GUI inside a single self-contained PyQt6 application requires awkward IPC bridges.

### 2.4 CARLA Simulator
- **Overview**: Unreal Engine 4/5 open-source autonomous driving simulator built for full-scale urban vehicles.
- **Pros**:
  - Photorealistic urban rendering, weather effects, traffic, and rich sensor suites.
- **Cons**:
  - Massively overpowered for a tabletop mini WiFi RC car; requires a dedicated high-end GPU (≥ 8 GB VRAM) and > 10 GB disk footprint.
  - Urban multi-lane roads do not match flat classroom track mats with tight RC hairpins.

### 2.5 Custom Python 2D-to-FPV Perspective Simulator (Chosen Solution)
- **Overview**: A dedicated, zero-external-dependency Python/NumPy/OpenCV simulator built directly inside `src/simulation/`. Models a closed indoor racing circuit (straights, 90° corners, U-turn hairpins, solid borders, dashed center lines) in 2D metric world space, integrates Ackermann/bicycle vehicle kinematics, projects the track into a realistic **low-angle wide-FOV FPV camera image** with a simulated room horizon above the mat, and simultaneously renders a **2D Top-Down Mini-Map**.
- **Pros**:
  - **100% Native Python & Cross-Platform**: Runs out of the box via `pip install -r requirements.txt` with zero external engines, zero GPU requirement, and > 60 FPS on CPU.
  - **Exact Hardware Geometry Match**: Virtual camera height (`0.48 m`), downward pitch (`0.03 rad`), wide horizontal FOV (`100°`) matched to the `1.05 m` metric lane width, flat mat perspective, tight hairpins, and adjacent-lane visibility replicate the real FPV RC car videos.
  - **Instant Multi-Theme Color-Agnostic & Real-Scale Testing**: One-click switching across **6 built-in themes** (`White Mat / Black Lines`, `Dark Asphalt / White Lines`, `High-Contrast Gray`, `Pink Mat / Black Lines`, `Pink Track #4 (Real Mini-RC)` digital twin matching the physical `4.0 cm` wheelbase / `11 cm` pink mat / `30%` tire scrub / off-road warning sign, and `F1 Grand Prix Circuit` with red/white apex kerbs, run-off tarmac, and racing start grid) validates color-agnostic lane detection and real-scale cornering immediately.
  - **Unified `CarInterface`**: Implements the exact same `CarInterface` adapter as `RCCarDriver`, guaranteeing that the simulator tests the *identical* Vision + Control loop used on hardware.
  - **Built-In Sim-to-Real Realism Fidelity Mode (`realistic_mode=True`)**: Injects a realistic **`170 ms` FIFO command-actuation delay queue** alongside deterministic seeded overhead lighting glare spots, Gaussian camera sensor readout noise, and `±2 px` chassis vibration jitter — proving our controller completes **3 full laps in 60s (`0` off-track)** even under real WiFi/camera degradation.
  - **Deterministic Automated Verification**: Headless execution lets `pytest` and `scripts/verify_sim_laps.py` verify full 60-second autonomous races across Default, Turbo 100%, and Sim-to-Real `170 ms + Noise` modes in seconds.
- **Cons**:
  - Simplified 2D-to-3D ground-plane perspective projection (does not simulate full 3D rigid-body suspension bounce or volumetric reflections).
  - *Mitigation*: Real-world wireless actuation delay, glare, sensor noise, and vibration jitter are simulated directly via `realistic_mode=True`, while authentic optical artifacts (classroom shoes, glossy tile reflections, lens distortion) are verified against our **real RC car FPV videos in `data/`** via `scripts/evaluate_video.py`.

---

## 3. Comparative Decision Matrix

| Criterion (Weight) | DonkeyCar (Unity) | Gazebo + ROS 2 | Webots | CARLA | **Custom Python FPV Sim** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Zero-Setup / KISS Portability (25%)** | 3/5 | 1/5 | 3/5 | 1/5 | **5/5** |
| **FPV Mat & Hairpin Fidelity (20%)** | 3/5 | 4/5 | 4/5 | 1/5 | **5/5** |
| **CPU Real-Time FPS ≥ 30 (20%)** | 4/5 | 3/5 | 4/5 | 1/5 | **5/5** |
| **Dynamic Track Color Polarity Switching (15%)** | 2/5 | 3/5 | 3/5 | 2/5 | **5/5** |
| **Direct In-Process Python + Pytest CI (20%)** | 2/5 | 2/5 | 3/5 | 1/5 | **5/5** |
| **Weighted Score** | **2.85 / 5** | **2.45 / 5** | **3.40 / 5** | **1.15 / 5** | **5.00 / 5** |

---

## 4. Final Engineering Decision

We selected the **Custom Python 2D-to-FPV Perspective Simulator** (`src/simulation/`) with built-in **Sim-to-Real `170 ms + Noise` Fidelity Mode** combined with **Real FPV Video Evaluation** (`data/` + `scripts/evaluate_video.py`). This hybrid validation strategy delivers the best of both worlds:
1. **Closed-loop autonomous control verification** (lap count, 60s race timer, off-track detection, multi-theme color invariance, `170 ms` actuation-latency + camera-degradation stress testing, and manual test driving) inside a fast, portable, self-contained Python simulator.
2. **Real-world visual robustness verification** (glare, shoes, classroom clutter, actual lens distortion, and tight real hairpins) directly on recorded RC car FPV videos.
