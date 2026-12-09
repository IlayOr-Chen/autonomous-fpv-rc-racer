# Training, Calibration & Benchmark Methodology (`docs/BENCHMARK.md`)

**Project**: Autonomous FPV RC Racer — Ex4: *The Amazing Race*  
**Course**: Introduction to Software Engineering, Ariel University  
**Version**: 1.0 (Final Release — Freshly Verified Across All Real Videos & Sim Themes)  
**Authors**: Ilay & Roie  

---

## 1. Parameter Tuning & Calibration Mechanism

Because the autonomous stack relies on deterministic, explainable classical computer vision paired with closed-loop PID + curvature feedforward control (rather than an opaque black-box neural network that overfits to one floor color), "training" takes the form of **structured multi-stage parameter calibration** persisted in `config/default_profile.json`.

### Stage 1 — Vision Horizon & Contrast Calibration (Real FPV Videos)
1. **Horizon ROI (`roi_top_ratio`)**: Sweep from `0.45` to `0.58` on real RC car videos (`data/*.mp4`) so the upper boundary sits just below classroom clutter (desks, shoes, overhead glare) while retaining sufficient lookahead distance for upcoming hairpins.
2. **Adaptive Contrast (`adaptive_block_size`, `adaptive_c_offset`)**: Tune local thresholding window and offset across both light-mat and dark-mat frames until solid lane edges and dashed center segments stay cleanly separated without picking up floor texture noise.
3. **Bottom-Up Corridor Margin**: Validate that the active corridor locks onto the current lane and rejects parallel adjacent loops in the upper ROI.

### Stage 2 — Closed-Loop Hybrid Stanley + Pure Pursuit & Slow-In/Fast-Out Calibration (FPV Simulator)
1. **Stanley Dashed-Line Heading & Cross-Track Gains (`stanley_heading_gain`, `stanley_cte_gain`)**:
   - Project consecutive bottom-up center dashes onto the flat ground plane to remove pinhole vanishing-point bias, obtaining true `near_slope` ($\psi_{\text{near}}$), `far_slope` ($\psi_{\text{far}}$), and `curvature_delta` ($\Delta\psi$).
   - Balance `stanley_heading_gain` (`0.44`) against `stanley_cte_gain` (`6.60`) and `STANLEY_SOFTENING_MPS` (`0.55 m/s`) so the car stays glued to the dashed center line without inside apex cutting or corner understeer.
2. **Pure Pursuit Speed-Adaptive Lookahead (`pure_pursuit_gain`)**:
   - Scale lookahead $L_d(v) \in [0.50, 1.05]\text{ m}$ dynamically with velocity and tune `pure_pursuit_gain` (`2.15`) so tight 90° turns and U-turn hairpins achieve smooth, full-lock geometric turn-in.
3. **Slow-In, Fast-Out 3-Phase Speed Envelope (`target_cruise_speed_pct`, `max_straight_speed_pct`, `min_curve_speed_pct`)**:
   - Calibrate pre-turn `BRAKE_ENTRY` thresholds (`BRAKE_ENTRY_FAR_SLOPE_RAD = 0.76`, `BRAKE_ENTRY_CURV_DELTA_RAD = 0.48`) to slow down BEFORE entering corners, and `APEX_ACCEL` (`|far_slope| < 0.94 * |near_slope|`, `|CTE| <= 0.45`) to accelerate cleanly out of the apex with `0` off-track violations across all 4 Master Speed presets (including **Turbo 100%**).

### Stage 3 — Live Hardware Fine-Tuning (2-Tab GUI Controls)
- Adjust the single prominent **DRIVE SPEED** slider (`20%–100%`) or one-click presets (`Slow 40% | Normal 65% | Fast 85% | Turbo 100%`) on the **`Control`** tab to scale cruise, straight, and cornering speeds proportionally for real RC battery voltage and floor grip; open **`Advanced Tuning`** (hover tooltips on every slider) for fine-grained PID/ROI adjustments and persist via `ProfileManager`.

---

## 2. Quantitative Benchmark Metrics

| Metric | Definition | Target |
| :--- | :--- | :--- |
| **Throughput (FPS)** | Frames processed per second (Vision + Control). | `>= 60 FPS` (achieved `137.9–161.8 FPS`) |
| **Latency (ms)** | Mean end-to-end per-frame vision processing duration. | `<= 15 ms` (achieved `6.18–7.25 ms`) |
| **Detection Rate (%)** | Percentage of frames with confident lane lock. | `>= 95%` |
| **Steering Stability (Delta %)** | Mean frame-to-frame absolute change in `wheel %`. | Smooth on straights, full corner authority (`3.45–5.73%`) |
| **Mean Cross-Track Error (m)** | Average lateral offset from simulated track centerline. | `<= 0.10 m` |
| **Lap Time (s)** | Seconds per full closed-circuit autonomous lap. | `< 60 s` (maximize laps/min) |
| **Laps Per Minute** | Completed valid laps within the 60-second race window. | `>= 1` (target `>= 3–4`) |
| **Off-Track Violations** | Count of frames where car leaves drivable lane width. | `0` |

---

## 3. Simulation Benchmark Results (Multi-Theme Color-Agnostic Proof)

*(Measured via `python scripts/verify_sim_laps.py` — 60-second autonomous race per theme + off-track recovery check, identical code — Final Upgraded Run)*

| Track Theme | Auto Polarity Detected | Laps in 60s | Best Lap (s) | Mean CTE (m) | Off-Track Count | Avg FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `White Mat / Black Lines` | `DARK_LINES_ON_LIGHT_ROAD` | **4** | **12.50 s** | **0.099 m** | **0** | **136.2** |
| `Dark Asphalt / White Lines` | `LIGHT_LINES_ON_DARK_ROAD` | **4** | **12.40 s** | **0.098 m** | **0** | **104.3** |
| `High-Contrast Gray` | `DARK_LINES_ON_LIGHT_ROAD` | **4** | **12.37 s** | **0.098 m** | **0** | **107.4** |

- **Brisk Counter-Steer Off-Track Recovery (`RECOVERY_REVERSE -> REACQUIRE -> NORMAL_DRIVE`)**: **PASS** (verified from both left & right off-track exits at `speed_mps < -0.6 m/s`)
- **Outer-Border Rejection & Turbo (100%) Zero-Understeer Proof**: **PASS** (White Mat & Dark Asphalt, `0` off-track)

---

## 4. Real FPV Video Benchmark Results (`data/`)

*(Final verification via `python scripts/evaluate_video.py` using fast `320px` near-field vision, calibrated `config/default_profile.json`, and full `AutopilotController` + `DrivingStateMachine`)*

| Video File | Frames | Resolution | Direct Lock (%) | Effective Track (%) | Mean Latency (ms) | Avg FPS | Steering Stability (d%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `data/4.mp4` | 818 | `848x478` | **99.5%** | **100.0%** | **6.78 ms** | **147.5** | **4.56%** |
| `data/5.mp4` | 1501 | `848x478` | **99.7%** | **100.0%** | **7.25 ms** | **137.9** | **5.73%** |
| `data/6.mp4` | 595 | `848x478` | **99.7%** | **100.0%** | **6.33 ms** | **158.0** | **4.85%** |
| `data/7.mp4` | 899 | `848x478` | **99.9%** | **100.0%** | **6.18 ms** | **161.8** | **3.45%** |
| `data/8.mp4` | 1455 | `848x478` | **99.9%** | **100.0%** | **6.31 ms** | **158.4** | **3.88%** |

---

## 5. Final Calibrated Production Profile (`config/default_profile.json`)

| Parameter | Calibrated Value | Engineering Rationale |
| :--- | :---: | :--- |
| `roi_top_ratio` | `0.55` | Excludes top 55% classroom clutter (desks, projector, spectators' shoes); top 14% of ROI is further masked to keep strict near-to-mid road focus. |
| `adaptive_block_size` | `31` | Scaled proportionally to `320px` working width to span center dashes cleanly without hollowing out markings. |
| `adaptive_c_offset` | `12.0` | Rejects mild floor shadows/glare while preserving crisp high-contrast lines on all mat polarities. |
| `polarity_mode` | `AUTO` | Automatically switches between `DARK_LINES_ON_LIGHT_ROAD` and `LIGHT_LINES_ON_DARK_ROAD` with hysteresis. |
| `stanley_heading_gain` / `stanley_cte_gain` | `0.44` / `6.60` | Ground-plane dashed-line Stanley heading alignment + strong metric cross-track centering (`0.098–0.099 m` mean CTE across all 3 themes). |
| `pure_pursuit_gain` | `2.15` | Speed-adaptive Pure Pursuit geometric arc tracking ($L_d \in [0.50, 1.05]\text{ m}$) eliminating corner understeer with full steering authority. |
| `pid_kp` / `pid_ki` / `pid_kd` / `curvature_ff_gain` | `58.0` / `0.2` / `3.5` / `8.0` | Light integral/derivative trim and live Tab 2 slider scaling for Stanley CTE & heading responsiveness. |
| `target_cruise_speed_pct` | `88.0%` | Master Drive Speed driving **4 blazing laps/minute (`12.37–12.50 s` best)** with `0` off-track violations. |
| `max_straight_speed_pct` / `min_curve_speed_pct` | `95.0%` / `42.0%` | Slow-In (`BRAKE_ENTRY`) before sharp turns, Fast-Out (`APEX_ACCEL`) past the apex, and full straightaway pace (`STRAIGHT`). |
