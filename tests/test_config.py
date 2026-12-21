"""Unit tests for centralized configuration settings and profile persistence.

Description:
    Validates hardware protocol invariants in ``src.config.settings`` and
    verifies validation, error handling, and JSON serialization round-trips
    for ``TunableProfile`` and ``ProfileManager``.
"""

import math
from pathlib import Path
import pytest

from src.config import ProfileManager, TunableProfile, settings


class TestSettingsInvariants:
    """Verifies critical hardware, vision, and control constant invariants.

    Description:
        Ensures safety-critical constants in ``src.config.settings`` match the
        official hardware specification and maintain valid numerical ordering.
    """

    def test_udp_base_packet_matches_hardware_spec(self) -> None:
        """Verify 16-byte UDP base packet header, neutral bytes, and XOR checksum.

        Description:
            Checks that ``UDP_BASE_PACKET`` has length 16, exact starter bytes,
            and valid XOR checksum at byte 14.

        Args:
            None.

        Returns:
            None.
        """
        packet = settings.UDP_BASE_PACKET
        assert len(packet) == settings.UDP_PACKET_LENGTH == 16
        assert packet[0] == 0xCA
        assert packet[1] == 0x47
        assert packet[2] == 0xD5
        assert packet[8] == 0x66
        assert packet[settings.UDP_STEERING_BYTE_INDEX] == settings.STEERING_BYTE_CENTER
        assert packet[settings.UDP_THROTTLE_BYTE_INDEX] == settings.THROTTLE_BYTE_STOP
        expected_checksum = (
            packet[settings.UDP_STEERING_BYTE_INDEX]
            ^ packet[settings.UDP_THROTTLE_BYTE_INDEX]
            ^ packet[settings.UDP_AUX_BYTE_INDEX]
        )
        assert packet[settings.UDP_CHECKSUM_BYTE_INDEX] == expected_checksum
        assert packet[15] == 0x99

    def test_heartbeat_and_safety_constants(self) -> None:
        """Verify 20 Hz heartbeat timing and 10x emergency stop packet count.

        Description:
            Confirms real-time watchdog interval equals 0.05 s and emergency
            stop sends at least 10 stop+center frames.

        Args:
            None.

        Returns:
            None.
        """
        assert settings.HEARTBEAT_FREQUENCY_HZ == pytest.approx(20.0)
        assert settings.HEARTBEAT_INTERVAL_SEC == pytest.approx(0.05)
        assert settings.SAFETY_STOP_PACKET_COUNT == 10
        assert settings.STEERING_BYTE_MIN < settings.STEERING_BYTE_CENTER < settings.STEERING_BYTE_MAX
        assert settings.THROTTLE_BYTE_MAX_REV < settings.THROTTLE_BYTE_MIN_REV < settings.THROTTLE_BYTE_STOP
        assert settings.THROTTLE_BYTE_STOP < settings.THROTTLE_BYTE_MIN_FWD < settings.THROTTLE_BYTE_MAX_FWD

    def test_recorder_csv_schema_exact_columns(self) -> None:
        """Verify CSV telemetry schema matches exact assignment column order.

        Description:
            Ensures ``RECORDER_CSV_COLUMNS`` is exactly ``(time, frame, wheel, speed)``.

        Args:
            None.

        Returns:
            None.
        """
        assert settings.RECORDER_CSV_COLUMNS == ("time", "frame", "wheel", "speed")


class TestTunableProfileAndManager:
    """Tests validation and JSON persistence of tunable parameter profiles.

    Description:
        Confirms ``TunableProfile`` enforces all safety/algorithm bounds and
        ``ProfileManager`` reliably saves and reloads JSON configurations.
    """

    def test_default_profile_loads_from_repo_config(self) -> None:
        """Verify the repository default_profile.json loads cleanly and matches defaults.

        Description:
            Loads ``config/default_profile.json`` and compares against a fresh
            ``TunableProfile()``.

        Args:
            None.

        Returns:
            None.
        """
        loaded = ProfileManager.load(settings.DEFAULT_PROFILE_PATH)
        assert loaded == TunableProfile()

    def test_profile_save_and_load_round_trip(self, tmp_path: Path) -> None:
        """Verify custom profile values survive JSON save and load identically.

        Description:
            Serializes a modified ``TunableProfile`` to a temporary JSON path
            and asserts the reloaded profile equals the original.

        Args:
            tmp_path (Path): Pytest temporary directory fixture.

        Returns:
            None.
        """
        custom = TunableProfile(
            roi_top_ratio=0.48,
            adaptive_block_size=25,
            adaptive_c_offset=12.5,
            polarity_mode=settings.POLARITY_DARK_ON_LIGHT,
            pid_kp=40.0,
            pid_ki=1.2,
            pid_kd=9.0,
            curvature_ff_gain=18.0,
            max_straight_speed_pct=85.0,
            min_curve_speed_pct=30.0,
        )
        saved_path = ProfileManager.save(custom, tmp_path / "custom.json")
        assert saved_path.exists()
        reloaded = ProfileManager.load(saved_path)
        assert reloaded == custom

    def test_load_missing_file_returns_defaults(self, tmp_path: Path) -> None:
        """Verify loading a nonexistent JSON file gracefully falls back to defaults.

        Description:
            Ensures ``ProfileManager.load`` returns a default ``TunableProfile``
            when the requested file does not exist.

        Args:
            tmp_path (Path): Pytest temporary directory fixture.

        Returns:
            None.
        """
        missing = tmp_path / "does_not_exist.json"
        assert ProfileManager.load(missing) == TunableProfile()

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"roi_top_ratio": 0.10},
            {"roi_top_ratio": 0.90},
            {"adaptive_block_size": 30},  # even block size invalid for OpenCV
            {"adaptive_block_size": 5},
            {"adaptive_c_offset": 0.5},
            {"polarity_mode": "INVALID_MODE"},
            {"pid_kp": -1.0},
            {"pid_ki": -0.1},
            {"pid_kd": -2.0},
            {"curvature_ff_gain": -5.0},
            {"stanley_heading_gain": -0.5},
            {"stanley_cte_gain": -1.0},
            {"pure_pursuit_gain": -0.2},
            {"target_cruise_speed_pct": 5.0},
            {"target_cruise_speed_pct": 120.0},
            {"max_straight_speed_pct": 120.0},
            {"min_curve_speed_pct": 90.0, "max_straight_speed_pct": 60.0},
            {"steering_trim": -25},
            {"steering_trim": 25},
            {"camera_center_offset_pct": -20.0},
            {"camera_center_offset_pct": 20.0},
        ],
    )
    def test_invalid_profile_parameters_raise_value_error(self, kwargs: dict) -> None:
        """Verify invalid parameter combinations raise ValueError.

        Description:
            Parametrized negative test confirming out-of-range ROI, even block
            size, invalid polarity, negative PID gains, and inverted speed
            limits are rejected.

        Args:
            kwargs (dict): Keyword arguments passed to ``TunableProfile``.

        Returns:
            None.
        """
        with pytest.raises(ValueError):
            TunableProfile(**kwargs)

    def test_from_dict_rejects_unknown_keys(self) -> None:
        """Verify unknown JSON configuration keys are rejected explicitly.

        Description:
            Prevents typos in JSON config files from silently being ignored.

        Args:
            None.

        Returns:
            None.
        """
        with pytest.raises(ValueError, match="Unknown profile keys"):
            TunableProfile.from_dict({"nonexistent_param": 123})

    def test_real_vs_sim_chassis_profiles_and_piecewise_speed_curve(self) -> None:
        """Verify REAL_CHASSIS_PROFILE separates mini-RC dimensions and nonlinear speed curve from simulator scale.

        input: none
        output: None
        """
        real = settings.REAL_CHASSIS_PROFILE
        sim = settings.SIM_CHASSIS_PROFILE

        assert real.wheelbase_m == pytest.approx(0.040)
        assert real.max_steer_rad == pytest.approx(math.radians(17.8))
        assert real.camera_height_m == pytest.approx(0.030)
        assert real.lane_width_m == pytest.approx(0.100)
        assert sim.wheelbase_m == pytest.approx(0.24)
        assert sim.max_speed_mps == pytest.approx(2.4)

        # Piecewise nonlinear real-car speed mapping anchored at measured (30%, 0.27 m/s)
        assert real.speed_pct_to_mps(0.0) == pytest.approx(0.0)
        assert real.speed_pct_to_mps(5.0) == pytest.approx(0.0)
        assert real.speed_pct_to_mps(30.0) == pytest.approx(0.27)
        assert real.speed_pct_to_mps(60.0) == pytest.approx(0.50)
        assert real.speed_pct_to_mps(100.0) == pytest.approx(0.68)
        # Real speed at 30% is dramatically slower than simulator speed at 30%
        assert real.speed_pct_to_mps(30.0) < sim.speed_pct_to_mps(30.0) * 0.45

        # Real-car default speed envelope, latency, and balanced right lock in TunableProfile
        prof = TunableProfile()
        assert prof.real_wheelbase_m == pytest.approx(0.040)
        assert prof.real_car_latency_ms == pytest.approx(settings.DEFAULT_REAL_CAR_LATENCY_MS)
        assert prof.real_car_latency_ms == pytest.approx(170.0)
        assert prof.sim_latency_ms == pytest.approx(0.0)
        assert prof.steering_normal_right == 64
        assert prof.steering_max_right == 115
        assert prof.real_max_straight_speed_pct == pytest.approx(48.0)
        assert prof.real_target_cruise_speed_pct == pytest.approx(35.0)
        assert prof.real_min_curve_speed_pct == pytest.approx(20.0)
        assert prof.real_max_safe_corner_speed_pct == pytest.approx(28.0)
        with pytest.raises(ValueError):
            TunableProfile(real_wheelbase_m=0.005)
        with pytest.raises(ValueError):
            TunableProfile(real_min_curve_speed_pct=40.0, real_max_straight_speed_pct=25.0)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"pid_kp": float("nan")},
            {"pid_ki": float("inf")},
            {"pid_kd": float("-inf")},
            {"curvature_ff_gain": float("nan")},
            {"roi_top_ratio": float("nan")},
            {"max_straight_speed_pct": float("nan")},
        ],
    )
    def test_nan_and_inf_profile_parameters_raise_value_error(self, kwargs: dict) -> None:
        """Verify NaN and Infinity numeric parameters are explicitly rejected by TunableProfile.

        input: kwargs (dict) invalid non-finite parameter overrides
        output: None
        """
        with pytest.raises(ValueError):
            TunableProfile(**kwargs)

    def test_load_corrupted_json_falls_back_gracefully_to_defaults(
        self,
        tmp_path: Path,
    ) -> None:
        """Verify ProfileManager.load never crashes on truncated or malformed JSON files.

        input: tmp_path (Path) temporary directory fixture
        output: None
        """
        corrupt = tmp_path / "corrupt_profile.json"
        corrupt.write_text("{invalid_json: [1, 2,", encoding="utf-8")
        loaded = ProfileManager.load(corrupt)
        assert loaded == TunableProfile()
