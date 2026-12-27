"""Unit tests for the 16-byte UDP protocol encoder and threaded RCCarDriver.

Description:
    Verifies exact packet hex layout matching ``beginner_car_control.py``,
    steering/throttle clamping, Byte 14 XOR checksum calculation, 20 Hz
    heartbeat transmission, 10x stop+center emergency stop burst, and safe
    context-manager exception handling.
"""

import threading
import time
from typing import List, Tuple

import pytest

from src.config import settings
from src.hardware import RCCarDriver, UDPProtocol


class MockUDPSocket:
    """Thread-safe in-memory UDP socket stub for deterministic driver tests.

    Description:
        Records every ``sendto`` datagram and destination address while
        supporting simulated ``OSError`` fault injection.
    """

    def __init__(self, fail_on_send: bool = False) -> None:
        """Initialize recorded datagram list and optional fault toggle.

        Description:
            Prepares thread-safe capture buffer for test assertions.

        Args:
            fail_on_send (bool): When True, ``sendto`` raises ``OSError``.

        Returns:
            None.
        """
        self.sent: List[Tuple[bytes, Tuple[str, int]]] = []
        self.fail_on_send: bool = fail_on_send
        self.closed: bool = False
        self._lock: threading.Lock = threading.Lock()

    def sendto(self, data: bytes, address: Tuple[str, int]) -> int:
        """Record an outgoing UDP datagram or raise OSError if fault injected.

        Description:
            Mimics ``socket.socket.sendto`` for unit testing without network I/O.

        Args:
            data (bytes): Datagram bytes to send.
            address (Tuple[str, int]): Target ``(ip, port)`` tuple.

        Returns:
            int: Number of bytes recorded.
        """
        if self.fail_on_send:
            raise OSError("Simulated WiFi drop")
        with self._lock:
            self.sent.append((bytes(data), address))
        return len(data)

    def close(self) -> None:
        """Mark the mock socket as closed.

        Description:
            Tracks socket lifecycle state.

        Args:
            None.

        Returns:
            None.
        """
        self.closed = True


class TestUDPProtocol:
    """Verifies 16-byte UDP packet encoding, clamping, and validation.

    Description:
        Tests every hardware protocol invariant required by the mini RC car.
    """

    def test_stop_packet_matches_starter_hex_exactly(self) -> None:
        """Verify stop+center packet equals exact base hex from starter code.

        Description:
            Compares ``build_stop_packet()`` byte-for-byte against
            ``ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99``.

        Args:
            None.

        Returns:
            None.
        """
        expected = bytes.fromhex("ca47d500000000006680808000008099")
        packet = UDPProtocol.build_stop_packet()
        assert packet == expected
        assert UDPProtocol.validate_packet(packet)

    def test_steering_percentage_mapping_and_clamping(self) -> None:
        """Verify wheel percentage maps cleanly to [0x40, 0xC0] with 50% = 0x80.

        Description:
            Confirms center, full left, full right, and out-of-range inputs
            clamp safely within hardware bounds.

        Args:
            None.

        Returns:
            None.
        """
        assert UDPProtocol.wheel_pct_to_byte(0.0) == settings.STEERING_BYTE_MIN
        assert UDPProtocol.wheel_pct_to_byte(50.0) == settings.STEERING_BYTE_CENTER
        assert UDPProtocol.wheel_pct_to_byte(100.0) == settings.STEERING_BYTE_MAX
        assert UDPProtocol.wheel_pct_to_byte(-40.0) == settings.STEERING_BYTE_MIN
        assert UDPProtocol.wheel_pct_to_byte(150.0) == settings.STEERING_BYTE_MAX
        assert UDPProtocol.wheel_pct_to_byte(55.0) > settings.STEERING_BYTE_CENTER
        assert UDPProtocol.wheel_pct_to_byte(45.0) < settings.STEERING_BYTE_CENTER

    def test_throttle_mapping_forward_stop_and_reverse_gating(self) -> None:
        """Verify speed percentage maps safely and blocks reverse by default.

        Description:
            Confirms 0% -> 0x80, positive speeds -> [0x84, 0xB8], negative
            speed clamps to 0x80 unless ``allow_reverse=True``.

        Args:
            None.

        Returns:
            None.
        """
        assert UDPProtocol.speed_pct_to_byte(0.0) == settings.THROTTLE_BYTE_STOP
        assert UDPProtocol.speed_pct_to_byte(100.0) == settings.THROTTLE_BYTE_MAX_FWD
        assert UDPProtocol.speed_pct_to_byte(1.0) >= settings.THROTTLE_BYTE_MIN_FWD
        assert UDPProtocol.speed_pct_to_byte(-50.0, allow_reverse=False) == settings.THROTTLE_BYTE_STOP
        rev_byte = UDPProtocol.speed_pct_to_byte(-100.0, allow_reverse=True)
        assert rev_byte == settings.THROTTLE_BYTE_MAX_REV
        assert rev_byte < settings.THROTTLE_BYTE_STOP

    @pytest.mark.parametrize("wheel_pct", [0.0, 25.0, 50.0, 55.0, 75.0, 100.0])
    @pytest.mark.parametrize("speed_pct", [0.0, 20.0, 60.0, 100.0])
    def test_xor_checksum_integrity_across_commands(
        self,
        wheel_pct: float,
        speed_pct: float,
    ) -> None:
        """Verify Byte 14 equals packet[9] ^ packet[10] ^ packet[11] for all inputs.

        Description:
            Sweeps steering and speed combinations and validates packet format
            and XOR checksum equality.

        Args:
            wheel_pct (float): Steering percentage test value.
            speed_pct (float): Speed percentage test value.

        Returns:
            None.
        """
        packet = UDPProtocol.build_packet(wheel_pct, speed_pct)
        assert len(packet) == settings.UDP_PACKET_LENGTH
        steer, throttle, aux, checksum = UDPProtocol.decode_bytes(packet)
        assert checksum == (steer ^ throttle ^ aux)
        assert UDPProtocol.validate_packet(packet)

    def test_validate_packet_rejects_corrupted_frames(self) -> None:
        """Verify corrupted length, header, bounds, or checksum fail validation.

        Description:
            Mutates valid packets in multiple ways to confirm ``validate_packet``
            detects every corruption class.

        Args:
            None.

        Returns:
            None.
        """
        valid = bytearray(UDPProtocol.build_packet(65.0, 50.0))
        assert UDPProtocol.validate_packet(bytes(valid))

        # Wrong length
        assert not UDPProtocol.validate_packet(bytes(valid[:-1]))

        # Bad checksum
        bad_crc = bytearray(valid)
        bad_crc[settings.UDP_CHECKSUM_BYTE_INDEX] ^= 0x01
        assert not UDPProtocol.validate_packet(bytes(bad_crc))

        # Bad header byte
        bad_hdr = bytearray(valid)
        bad_hdr[0] = 0x00
        assert not UDPProtocol.validate_packet(bytes(bad_hdr))

        # Out-of-bounds steering byte with matching checksum
        bad_steer = bytearray(valid)
        bad_steer[settings.UDP_STEERING_BYTE_INDEX] = 0xFF
        bad_steer[settings.UDP_CHECKSUM_BYTE_INDEX] = (
            bad_steer[9] ^ bad_steer[10] ^ bad_steer[11]
        )
        assert not UDPProtocol.validate_packet(bytes(bad_steer))

    def test_non_finite_nan_and_inf_inputs_fail_safely(self) -> None:
        """Verify NaN/Inf inputs map to safe neutral center/stop or safe bounds.

        Description:
            Guards against NaN steering biasing full right or NaN throttle
            commanding full speed if upstream math ever emits non-finite floats.

        Args:
            None.

        Returns:
            None.
        """
        assert UDPProtocol.wheel_pct_to_byte(float("nan")) == settings.STEERING_BYTE_CENTER
        assert UDPProtocol.speed_pct_to_byte(float("nan")) == settings.THROTTLE_BYTE_STOP
        assert UDPProtocol.wheel_pct_to_byte(float("inf")) == settings.STEERING_BYTE_MAX
        assert UDPProtocol.wheel_pct_to_byte(float("-inf")) == settings.STEERING_BYTE_MIN
        assert UDPProtocol.speed_pct_to_byte(float("inf")) == settings.THROTTLE_BYTE_MAX_FWD
        assert UDPProtocol.speed_pct_to_byte(float("-inf")) == settings.THROTTLE_BYTE_STOP
        pkt = UDPProtocol.build_packet(float("nan"), float("nan"))
        assert pkt == UDPProtocol.build_stop_packet()

    def test_real_rc_deadzone_trim_and_invert_calibration(self) -> None:
        """Verify motor deadzone jump, steering trim, and hardware steering inversion.

        Description:
            Confirms non-zero forward speed jumps immediately to >=
            ``THROTTLE_BYTE_MIN_FWD`` (overcoming real RC motor stall), 0% sends
            exact 0x80, steering trim shifts neutral center byte, steering
            deadzone jump overcomes mechanical slack, and ``invert_steering``
            mirrors left/right bytes with valid XOR checksums.

        Args:
            None.

        Returns:
            None.
        """
        # Throttle deadzone compensation
        assert UDPProtocol.speed_pct_to_byte(0.0) == settings.THROTTLE_BYTE_STOP
        assert UDPProtocol.speed_pct_to_byte(5.0) >= settings.THROTTLE_BYTE_MIN_FWD
        assert UDPProtocol.speed_pct_to_byte(-5.0, allow_reverse=True) <= settings.THROTTLE_BYTE_MIN_REV

        # Steering trim & mechanical slack jump
        assert UDPProtocol.wheel_pct_to_byte(50.0, steering_trim=8) == settings.STEERING_BYTE_CENTER + 8
        assert UDPProtocol.wheel_pct_to_byte(50.0, steering_trim=-6) == settings.STEERING_BYTE_CENTER - 6
        slight_right = UDPProtocol.wheel_pct_to_byte(55.0)
        assert slight_right >= settings.STEERING_BYTE_CENTER + settings.STEERING_HARDWARE_DEADZONE_JUMP

        # Hardware steering inversion with valid XOR checksum
        pkt_norm = UDPProtocol.build_packet(80.0, 40.0, steering_trim=0, invert_steering=False)
        pkt_inv = UDPProtocol.build_packet(80.0, 40.0, steering_trim=0, invert_steering=True)
        assert UDPProtocol.validate_packet(pkt_norm)
        assert UDPProtocol.validate_packet(pkt_inv)
        steer_norm, _, _, _ = UDPProtocol.decode_bytes(pkt_norm)
        steer_inv, _, _, _ = UDPProtocol.decode_bytes(pkt_inv)
        assert steer_norm > settings.STEERING_BYTE_CENTER
        assert steer_inv < settings.STEERING_BYTE_CENTER

        # RCCarDriver propagates live calibration into outgoing UDP packets
        sock = MockUDPSocket()
        driver = RCCarDriver(heartbeat_interval_sec=1.0, safety_stop_interval_sec=0.0, sock=sock)
        driver.update_calibration(steering_trim=5, invert_steering=True)
        driver.connect()
        try:
            sock.sent.clear()
            driver.send_control(50.0, 0.0)
            s_byte, _, _, _ = UDPProtocol.decode_bytes(sock.sent[-1][0])
            assert s_byte == settings.STEERING_BYTE_CENTER + 5
        finally:
            driver.disconnect()

    def test_steering_max_range_expands_udp_bounds_with_valid_checksum(self) -> None:
        """Verify Hardware Max Turn Range unlocks wider UDP steering bounds with valid XOR checksums.

        input: none
        output: None
        """
        # ±96 range -> 0x20 .. 0xE0
        left_96 = UDPProtocol.wheel_pct_to_byte(0.0, steering_max_range=96)
        right_96 = UDPProtocol.wheel_pct_to_byte(100.0, steering_max_range=96)
        assert left_96 == 0x20
        assert right_96 == 0xE0
        pkt_96 = UDPProtocol.build_packet(100.0, 50.0, steering_max_range=96)
        assert UDPProtocol.validate_packet(pkt_96, steering_max_range=96)

        # ±127 range -> 0x01 .. 0xFF (safely clamped in [0, 255])
        left_127 = UDPProtocol.wheel_pct_to_byte(0.0, steering_max_range=127)
        right_127 = UDPProtocol.wheel_pct_to_byte(100.0, steering_max_range=127)
        assert left_127 == 0x01
        assert right_127 == 0xFF
        pkt_127 = UDPProtocol.build_packet(0.0, 40.0, steering_max_range=127)
        assert UDPProtocol.validate_packet(pkt_127, steering_max_range=127)
        s_byte, t_byte, a_byte, c_byte = UDPProtocol.decode_bytes(pkt_127)
        assert s_byte == 0x01
        assert c_byte == (s_byte ^ t_byte ^ a_byte)


class TestRCCarDriver:
    """Verifies RCCarDriver heartbeat, immediate control, and 10x stop safety.

    Description:
        Uses ``MockUDPSocket`` to deterministically test threaded UDP behavior.
    """

    def test_heartbeat_transmits_continuously_and_updates_payload(self) -> None:
        """Verify heartbeat thread resends active command packets periodically.

        Description:
            Connects driver with a fast test heartbeat interval, updates control
            to right-turn forward, and verifies multiple valid packets arrive.

        Args:
            None.

        Returns:
            None.
        """
        sock = MockUDPSocket()
        driver = RCCarDriver(
            heartbeat_interval_sec=0.015,
            safety_stop_interval_sec=0.0,
            sock=sock,
        )
        driver.connect()
        try:
            driver.send_control(75.0, 60.0)
            time.sleep(0.08)
            assert driver.is_connected
            assert driver.get_last_command() == (75.0, 60.0)
            expected_pkt = UDPProtocol.build_packet(75.0, 60.0)
            matching = [pkt for pkt, _ in sock.sent if pkt == expected_pkt]
            assert len(matching) >= 3
            assert all(addr == (settings.DEFAULT_CAR_IP, settings.DEFAULT_CAR_UDP_PORT) for _, addr in sock.sent)
        finally:
            driver.disconnect()

        assert not driver.is_connected
        assert not sock.closed  # externally injected socket remains owned by caller

    def test_emergency_stop_sends_ten_consecutive_stop_packets(self) -> None:
        """Verify emergency_stop immediately resets state and transmits 10 stop packets.

        Description:
            Confirms safety requirement: 10 consecutive stop+center UDP packets
            are sent upon emergency stop.

        Args:
            None.

        Returns:
            None.
        """
        sock = MockUDPSocket()
        driver = RCCarDriver(
            heartbeat_interval_sec=1.0,
            safety_stop_interval_sec=0.0,
            sock=sock,
        )
        driver.connect()
        try:
            driver.send_control(85.0, 80.0)
            sock.sent.clear()
            driver.emergency_stop()
            stop_pkt = UDPProtocol.build_stop_packet()
            assert driver.get_last_command() == (
                settings.WHEEL_PERCENT_CENTER,
                settings.SPEED_PERCENT_MIN,
            )
            assert len(sock.sent) == settings.SAFETY_STOP_PACKET_COUNT == 10
            assert all(pkt == stop_pkt for pkt, _ in sock.sent)
        finally:
            driver.disconnect()

    def test_context_manager_sends_safety_stop_on_exception(self) -> None:
        """Verify exiting a ``with`` block on error still transmits 10x stop packets.

        Description:
            Simulates a runtime crash inside the autonomous driving loop and
            verifies the last 10 transmitted packets are stop+center packets.

        Args:
            None.

        Returns:
            None.
        """
        sock = MockUDPSocket()
        stop_pkt = UDPProtocol.build_stop_packet()

        with pytest.raises(RuntimeError, match="Simulated crash"):
            with RCCarDriver(
                heartbeat_interval_sec=1.0,
                safety_stop_interval_sec=0.0,
                sock=sock,
            ) as driver:
                driver.send_control(20.0, 90.0)
                raise RuntimeError("Simulated crash")

        assert len(sock.sent) >= settings.SAFETY_STOP_PACKET_COUNT
        tail = [pkt for pkt, _ in sock.sent[-settings.SAFETY_STOP_PACKET_COUNT :]]
        assert all(pkt == stop_pkt for pkt in tail)

    def test_socket_oserror_is_handled_gracefully(self) -> None:
        """Verify WiFi OSError is captured in last_error without crashing.

        Description:
            Injects a failing socket and confirms ``send_control`` survives and
            exposes the diagnostic error string.

        Args:
            None.

        Returns:
            None.
        """
        sock = MockUDPSocket(fail_on_send=True)
        driver = RCCarDriver(
            heartbeat_interval_sec=0.5,
            safety_stop_interval_sec=0.0,
            sock=sock,
        )
        driver.connect()
        try:
            driver.send_control(50.0, 40.0)
            assert driver.last_error is not None
            assert "Simulated WiFi drop" in driver.last_error
        finally:
            driver.disconnect()

    def test_unchanged_send_control_does_not_flood_duplicate_udp_packets(self) -> None:
        """Verify repeated identical send_control calls do not flood UDP beyond the 20 Hz heartbeat.

        input: none
        output: None
        """
        sock = MockUDPSocket()
        driver = RCCarDriver(
            heartbeat_interval_sec=1.0,
            safety_stop_interval_sec=0.0,
            sock=sock,
        )
        driver.connect()
        try:
            # Wait for the initial neutral heartbeat datagram before clearing so
            # the background thread is deterministically sleeping for 1.0 s.
            deadline = time.perf_counter() + 0.25
            while not sock.sent and time.perf_counter() < deadline:
                time.sleep(0.002)
            sock.sent.clear()
            # First change transmits immediately
            driver.send_control(50.0, 60.0)
            assert len(sock.sent) == 1
            # 20 identical calls must NOT flood extra UDP packets
            for _ in range(20):
                driver.send_control(50.0, 60.0)
            assert len(sock.sent) == 1
            # Next real change transmits immediately
            driver.send_control(80.0, 60.0)
            assert len(sock.sent) == 2
        finally:
            driver.disconnect()

    def test_asymmetric_knee_steering_and_traction_motor_bounds(self) -> None:
        """Verify two-stage asymmetric knee steering stays calm below 90% and unlocks hairpin lock past knee.

        input: none
        output: None
        """
        knee_kwargs = dict(
            steering_normal_left=62,
            steering_normal_right=64,
            steering_max_left=127,
            steering_max_right=96,
            steering_knee_threshold=0.90,
        )
        # Exactly at 90% deflection (wheel 5% left / 95% right) -> hits normal spans (62 left / 64 right)
        at_knee_left = UDPProtocol.wheel_pct_to_byte(5.0, **knee_kwargs)
        at_knee_right = UDPProtocol.wheel_pct_to_byte(95.0, **knee_kwargs)
        assert at_knee_left == settings.STEERING_BYTE_CENTER - 62
        assert at_knee_right == settings.STEERING_BYTE_CENTER + 64

        # Full lock (0% left / 100% right) jumps sharply past knee to asymmetric max bounds (127 / 96)
        full_left = UDPProtocol.wheel_pct_to_byte(0.0, **knee_kwargs)
        full_right = UDPProtocol.wheel_pct_to_byte(100.0, **knee_kwargs)
        assert full_left == settings.STEERING_BYTE_CENTER - 127 == 0x01
        assert full_right == settings.STEERING_BYTE_CENTER + 96 == 0xE0
        assert (at_knee_left - full_left) == (127 - 62)
        assert (full_right - at_knee_right) == (96 - 64)

        # Full packet preserves valid XOR checksum and calibrated traction floor/cap (0x8E..0xA6)
        pkt_full_left = UDPProtocol.build_packet(
            0.0,
            100.0,
            throttle_min_move_fwd=settings.THROTTLE_BYTE_MIN_FWD,
            throttle_max_fwd=settings.THROTTLE_BYTE_MAX_FWD,
            **knee_kwargs,
        )
        assert UDPProtocol.validate_packet(
            pkt_full_left,
            steering_max_range=127,
            throttle_max_fwd=settings.THROTTLE_BYTE_MAX_FWD,
        )
        s_b, t_b, a_b, c_b = UDPProtocol.decode_bytes(pkt_full_left)
        assert s_b == 0x01
        assert t_b == settings.THROTTLE_BYTE_MAX_FWD == 0xA6
        assert c_b == (s_b ^ t_b ^ a_b)
        assert UDPProtocol.speed_pct_to_byte(1.0) >= 0x8E
        assert UDPProtocol.speed_pct_to_byte(0.0) == settings.THROTTLE_BYTE_STOP

    def test_smooth_steering_deadzone_without_harsh_center_step(self) -> None:
        """Verify reduced STEERING_HARDWARE_DEADZONE_JUMP eliminates harsh 12-byte zig-zag steps near center.

        input: none
        output: None
        """
        assert settings.STEERING_HARDWARE_DEADZONE_JUMP <= 2
        # Inside 3.0% deadband stays strictly at neutral 0x80
        assert UDPProtocol.wheel_pct_to_byte(52.0) == settings.STEERING_BYTE_CENTER
        assert UDPProtocol.wheel_pct_to_byte(48.0) == settings.STEERING_BYTE_CENTER
        # Just outside deadband steps smoothly (no 12-byte cliff!)
        just_right = UDPProtocol.wheel_pct_to_byte(54.0)
        just_left = UDPProtocol.wheel_pct_to_byte(46.0)
        assert 0 < (just_right - settings.STEERING_BYTE_CENTER) <= 8
        assert 0 < (settings.STEERING_BYTE_CENTER - just_left) <= 8
