"""16-byte UDP control protocol encoder and validator for the mini WiFi RC car.

Description:
    Implements the hardware packet format from ``beginner_car_control.py``:
    base frame ``ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99``, Byte 9
    steering (0x40..0xC0, 0x80 center), Byte 10 throttle (0x80 stop, >0x80
    forward, <0x80 reverse), and Byte 14 XOR checksum of bytes 9, 10, and 11.
"""

import math
from typing import Optional, Tuple

from src.config import settings


class UDPProtocol:
    """Stateless utility for encoding, clamping, and validating 16-byte UDP packets.

    Description:
        Translates normalized control percentages (``wheel_pct`` in [0, 100]%
        and ``speed_pct`` in [0, 100]%) into safe hardware command bytes with
        exact XOR checksum verification.
    """

    @staticmethod
    def clamp_float(
        value: float,
        lower: float,
        upper: float,
        nan_default: Optional[float] = None,
    ) -> float:
        """Clamp a floating-point value to the inclusive range [lower, upper].

        Description:
            Prevents out-of-range or non-finite (NaN/Inf) control inputs from
            overflowing byte encoding or commanding unsafe actuator extremes.

        Args:
            value (float): Input numeric value.
            lower (float): Minimum allowed value.
            upper (float): Maximum allowed value.
            nan_default (Optional[float]): Safe fallback returned when ``value``
                is NaN (defaults to ``lower``).

        Returns:
            float: Clamped finite value within [lower, upper].
        """
        fval = float(value)
        if math.isnan(fval):
            fallback = lower if nan_default is None else float(nan_default)
            return max(lower, min(upper, fallback))
        return max(lower, min(upper, fval))

    @staticmethod
    def clamp_int(value: int, lower: int, upper: int) -> int:
        """Clamp an integer value to the inclusive range [lower, upper].

        Description:
            Enforces safe hardware byte bounds on raw actuator registers.

        Args:
            value (int): Raw byte integer value.
            lower (int): Minimum permitted byte value.
            upper (int): Maximum permitted byte value.

        Returns:
            int: Clamped integer within [lower, upper].
        """
        return max(lower, min(upper, int(value)))

    @staticmethod
    def compute_checksum(
        steering_byte: int,
        throttle_byte: int,
        aux_byte: int = settings.UDP_BASE_PACKET[settings.UDP_AUX_BYTE_INDEX],
    ) -> int:
        """Compute the RC car's Byte 14 XOR checksum.

        Description:
            Calculates ``packet[9] ^ packet[10] ^ packet[11]`` masked to 8 bits.

        Args:
            steering_byte (int): Steering register value (Byte 9).
            throttle_byte (int): Throttle register value (Byte 10).
            aux_byte (int): Auxiliary register value (Byte 11, default 0x80).

        Returns:
            int: 8-bit XOR checksum byte in [0x00, 0xFF].
        """
        return (steering_byte ^ throttle_byte ^ aux_byte) & settings.UDP_BYTE_MAX

    @classmethod
    def steering_bounds(
        cls,
        steering_max_range: int = settings.DEFAULT_STEERING_MAX_RANGE,
    ) -> Tuple[int, int]:
        """Compute safe clamped hardware Byte 9 [min_byte, max_byte] from max turn range.

        input: steering_max_range (int) half-span around 0x80 in [32, 127]
        output: tuple of (min_byte, max_byte) clamped strictly within [0x00, 0xFF]
        """
        safe_range = cls.clamp_int(
            steering_max_range,
            settings.MIN_STEERING_MAX_RANGE,
            settings.MAX_STEERING_MAX_RANGE,
        )
        min_b = cls.clamp_int(
            settings.STEERING_BYTE_CENTER - safe_range,
            settings.UDP_BYTE_MIN,
            settings.STEERING_BYTE_CENTER,
        )
        max_b = cls.clamp_int(
            settings.STEERING_BYTE_CENTER + safe_range,
            settings.STEERING_BYTE_CENTER,
            settings.UDP_BYTE_MAX,
        )
        return (min_b, max_b)

    @classmethod
    def wheel_pct_to_byte(
        cls,
        wheel_pct: float,
        steering_trim: int = settings.DEFAULT_STEERING_TRIM,
        invert_steering: bool = settings.DEFAULT_INVERT_STEERING,
        deadzone_jump: int = settings.STEERING_HARDWARE_DEADZONE_JUMP,
        steering_max_range: int = settings.DEFAULT_STEERING_MAX_RANGE,
        steering_normal_left: Optional[int] = None,
        steering_normal_right: Optional[int] = None,
        steering_max_left: Optional[int] = None,
        steering_max_right: Optional[int] = None,
        steering_knee_threshold: float = settings.DEFAULT_STEERING_KNEE_THRESHOLD,
    ) -> int:
        """Convert normalized steering percentage [0, 100]% to hardware Byte 9 with optional asymmetric knee curve.

        input: wheel_pct (float), steering_trim (int), invert_steering (bool), deadzone_jump (int), steering_max_range (int), steering_normal_left (Optional[int]), steering_normal_right (Optional[int]), steering_max_left (Optional[int]), steering_max_right (Optional[int]), steering_knee_threshold (float)
        output: clamped hardware steering byte integer within safe [0x00, 0xFF] bounds
        """
        clamped = cls.clamp_float(
            wheel_pct,
            settings.WHEEL_PERCENT_MIN,
            settings.WHEEL_PERCENT_MAX,
            nan_default=settings.WHEEL_PERCENT_CENTER,
        )
        effective_wheel = (
            settings.WHEEL_PERCENT_MAX - clamped if invert_steering else clamped
        )
        use_asymmetric_knee = any(
            v is not None
            for v in (
                steering_normal_left,
                steering_normal_right,
                steering_max_left,
                steering_max_right,
            )
        )
        if use_asymmetric_knee:
            norm_left = cls.clamp_int(
                settings.DEFAULT_STEERING_NORMAL_LEFT
                if steering_normal_left is None
                else steering_normal_left,
                settings.MIN_STEERING_MAX_RANGE,
                settings.MAX_STEERING_MAX_RANGE,
            )
            norm_right = cls.clamp_int(
                settings.DEFAULT_STEERING_NORMAL_RIGHT
                if steering_normal_right is None
                else steering_normal_right,
                settings.MIN_STEERING_MAX_RANGE,
                settings.MAX_STEERING_MAX_RANGE,
            )
            max_left = max(
                norm_left,
                cls.clamp_int(
                    settings.DEFAULT_STEERING_MAX_LEFT
                    if steering_max_left is None
                    else steering_max_left,
                    settings.MIN_STEERING_MAX_RANGE,
                    settings.MAX_STEERING_MAX_RANGE,
                ),
            )
            max_right = max(
                norm_right,
                cls.clamp_int(
                    settings.DEFAULT_STEERING_MAX_RIGHT
                    if steering_max_right is None
                    else steering_max_right,
                    settings.MIN_STEERING_MAX_RANGE,
                    settings.MAX_STEERING_MAX_RANGE,
                ),
            )
            min_byte = cls.clamp_int(
                settings.STEERING_BYTE_CENTER - max_left,
                settings.UDP_BYTE_MIN,
                settings.STEERING_BYTE_CENTER,
            )
            max_byte = cls.clamp_int(
                settings.STEERING_BYTE_CENTER + max_right,
                settings.STEERING_BYTE_CENTER,
                settings.UDP_BYTE_MAX,
            )
        else:
            min_byte, max_byte = cls.steering_bounds(steering_max_range)
            norm_left = settings.STEERING_BYTE_CENTER - min_byte
            norm_right = max_byte - settings.STEERING_BYTE_CENTER
            max_left = norm_left
            max_right = norm_right

        safe_trim = cls.clamp_int(
            steering_trim,
            settings.MIN_STEERING_TRIM,
            settings.MAX_STEERING_TRIM,
        )
        center_byte = cls.clamp_int(
            settings.STEERING_BYTE_CENTER + safe_trim,
            min_byte,
            max_byte,
        )
        offset_pct = effective_wheel - settings.WHEEL_PERCENT_CENTER
        deadband = settings.STEERING_HARDWARE_CENTER_DEADBAND_PCT
        if abs(offset_pct) <= deadband:
            return center_byte

        jump = max(0, int(deadzone_jump))
        # Smooth linear ramp across [deadband, deadband + ramp] suppresses micro-chatter near center
        ramp_pct = max(settings.EPSILON_SAFE_DIV, settings.STEERING_HARDWARE_DEADZONE_RAMP_PCT)
        beyond_deadband = abs(offset_pct) - deadband
        ramp_factor = min(1.0, beyond_deadband / ramp_pct)
        eff_jump = float(jump) * ramp_factor
        mag = abs(offset_pct) / settings.WHEEL_PERCENT_CENTER

        if not use_asymmetric_knee:
            if offset_pct > 0.0:
                start_byte = min(float(max_byte), float(center_byte) + eff_jump)
                span = float(max_byte) - start_byte
                raw_byte = int(round(start_byte + mag * span))
                return cls.clamp_int(raw_byte, center_byte, max_byte)

            start_byte = max(float(min_byte), float(center_byte) - eff_jump)
            span = start_byte - float(min_byte)
            raw_byte = int(round(start_byte - mag * span))
            return cls.clamp_int(raw_byte, min_byte, center_byte)

        # Two-stage asymmetric "knee" curve: gentle up to knee_thr, full tight-radius lock beyond knee_thr
        knee = cls.clamp_float(
            steering_knee_threshold,
            settings.MIN_STEERING_KNEE_THRESHOLD,
            settings.MAX_STEERING_KNEE_THRESHOLD,
            nan_default=settings.DEFAULT_STEERING_KNEE_THRESHOLD,
        )
        if offset_pct > 0.0:
            normal_target = min(float(max_byte), float(center_byte + norm_right))
            start_byte = min(normal_target, float(center_byte) + eff_jump)
            if mag <= knee:
                frac = mag / max(settings.EPSILON_SAFE_DIV, knee)
                raw_byte = int(round(start_byte + frac * (normal_target - start_byte)))
            else:
                tail_frac = min(1.0, (mag - knee) / max(settings.EPSILON_SAFE_DIV, 1.0 - knee))
                max_target = min(float(settings.UDP_BYTE_MAX), float(center_byte + max_right))
                raw_byte = int(round(normal_target + tail_frac * (max_target - normal_target)))
            return cls.clamp_int(raw_byte, center_byte, settings.UDP_BYTE_MAX)

        normal_target = max(float(min_byte), float(center_byte - norm_left))
        start_byte = max(normal_target, float(center_byte) - eff_jump)
        if mag <= knee:
            frac = mag / max(settings.EPSILON_SAFE_DIV, knee)
            raw_byte = int(round(start_byte - frac * (start_byte - normal_target)))
        else:
            tail_frac = min(1.0, (mag - knee) / max(settings.EPSILON_SAFE_DIV, 1.0 - knee))
            max_target = max(float(settings.UDP_BYTE_MIN), float(center_byte - max_left))
            raw_byte = int(round(normal_target - tail_frac * (normal_target - max_target)))
        return cls.clamp_int(raw_byte, settings.UDP_BYTE_MIN, center_byte)

    @classmethod
    def speed_pct_to_byte(
        cls,
        speed_pct: float,
        allow_reverse: bool = False,
        throttle_min_move_fwd: int = settings.THROTTLE_BYTE_MIN_FWD,
        throttle_min_move_rev: int = settings.THROTTLE_BYTE_MIN_REV,
        throttle_max_fwd: int = settings.THROTTLE_BYTE_MAX_FWD,
    ) -> int:
        """Convert normalized speed percentage to hardware Byte 10 throttle with calibrated floor and cap.

        input: speed_pct (float), allow_reverse (bool), throttle_min_move_fwd (int), throttle_min_move_rev (int), throttle_max_fwd (int)
        output: clamped hardware throttle byte integer
        """
        lower_pct = (
            settings.SPEED_PERCENT_MIN_REVERSE
            if allow_reverse
            else settings.SPEED_PERCENT_MIN
        )
        clamped = cls.clamp_float(
            speed_pct,
            lower_pct,
            settings.SPEED_PERCENT_MAX,
            nan_default=settings.SPEED_PERCENT_MIN,
        )

        if clamped == settings.SPEED_PERCENT_MIN:
            return settings.THROTTLE_BYTE_STOP

        max_fwd = cls.clamp_int(
            throttle_max_fwd,
            settings.THROTTLE_CEIL_FWD_MIN_BYTE,
            settings.THROTTLE_CEIL_FWD_MAX_BYTE,
        )
        min_fwd = cls.clamp_int(
            throttle_min_move_fwd,
            settings.THROTTLE_FLOOR_FWD_MIN_BYTE,
            max_fwd,
        )
        if clamped > settings.SPEED_PERCENT_MIN:
            ratio = clamped / settings.SPEED_PERCENT_MAX
            fwd_span = max_fwd - min_fwd
            raw_byte = int(round(min_fwd + ratio * fwd_span))
            return cls.clamp_int(
                raw_byte,
                min_fwd,
                max_fwd,
            )

        # Reverse branch: map (-0, -100] -> [min_rev, THROTTLE_BYTE_MAX_REV]
        min_rev = cls.clamp_int(
            throttle_min_move_rev,
            settings.THROTTLE_BYTE_MAX_REV,
            settings.THROTTLE_FLOOR_REV_MAX_BYTE,
        )
        rev_ratio = abs(clamped) / abs(settings.SPEED_PERCENT_MIN_REVERSE)
        rev_span = min_rev - settings.THROTTLE_BYTE_MAX_REV
        raw_byte = int(round(min_rev - rev_ratio * rev_span))
        return cls.clamp_int(
            raw_byte,
            settings.THROTTLE_BYTE_MAX_REV,
            min_rev,
        )

    @classmethod
    def build_packet_from_bytes(
        cls,
        steering_byte: int,
        throttle_byte: int,
        aux_byte: int = settings.UDP_BASE_PACKET[settings.UDP_AUX_BYTE_INDEX],
        steering_max_range: int = settings.DEFAULT_STEERING_MAX_RANGE,
        throttle_max_fwd: int = settings.THROTTLE_BYTE_MAX_FWD,
    ) -> bytes:
        """Assemble a 16-byte UDP datagram from raw hardware actuator bytes.

        input: steering_byte (int), throttle_byte (int), aux_byte (int), steering_max_range (int), throttle_max_fwd (int)
        output: valid 16-byte UDP control packet bytes
        """
        min_steer, max_steer = cls.steering_bounds(steering_max_range)
        safe_steer = cls.clamp_int(
            steering_byte,
            min_steer,
            max_steer,
        )
        safe_max_fwd = cls.clamp_int(
            throttle_max_fwd,
            settings.THROTTLE_CEIL_FWD_MIN_BYTE,
            settings.THROTTLE_CEIL_FWD_MAX_BYTE,
        )
        safe_throttle = cls.clamp_int(
            throttle_byte,
            settings.THROTTLE_BYTE_MAX_REV,
            safe_max_fwd,
        )
        safe_aux = cls.clamp_int(
            aux_byte,
            settings.UDP_BYTE_MIN,
            settings.UDP_BYTE_MAX,
        )

        frame = bytearray(settings.UDP_BASE_PACKET)
        frame[settings.UDP_STEERING_BYTE_INDEX] = safe_steer
        frame[settings.UDP_THROTTLE_BYTE_INDEX] = safe_throttle
        frame[settings.UDP_AUX_BYTE_INDEX] = safe_aux
        frame[settings.UDP_CHECKSUM_BYTE_INDEX] = cls.compute_checksum(
            safe_steer,
            safe_throttle,
            safe_aux,
        )
        return bytes(frame)

    @classmethod
    def build_packet(
        cls,
        wheel_pct: float,
        speed_pct: float,
        allow_reverse: bool = False,
        steering_trim: int = settings.DEFAULT_STEERING_TRIM,
        invert_steering: bool = settings.DEFAULT_INVERT_STEERING,
        steering_max_range: int = settings.DEFAULT_STEERING_MAX_RANGE,
        throttle_min_move_fwd: int = settings.THROTTLE_BYTE_MIN_FWD,
        throttle_min_move_rev: int = settings.THROTTLE_BYTE_MIN_REV,
        throttle_max_fwd: int = settings.THROTTLE_BYTE_MAX_FWD,
        steering_normal_left: Optional[int] = None,
        steering_normal_right: Optional[int] = None,
        steering_max_left: Optional[int] = None,
        steering_max_right: Optional[int] = None,
        steering_knee_threshold: float = settings.DEFAULT_STEERING_KNEE_THRESHOLD,
    ) -> bytes:
        """Build a 16-byte UDP control packet from normalized wheel/speed values.

        input: wheel_pct (float), speed_pct (float), allow_reverse (bool), steering_trim (int), invert_steering (bool), steering_max_range (int), throttle_min_move_fwd (int), throttle_min_move_rev (int), throttle_max_fwd (int), steering_normal_left (Optional[int]), steering_normal_right (Optional[int]), steering_max_left (Optional[int]), steering_max_right (Optional[int]), steering_knee_threshold (float)
        output: encoded 16-byte UDP packet bytes with valid XOR checksum
        """
        steer_byte = cls.wheel_pct_to_byte(
            wheel_pct,
            steering_trim=steering_trim,
            invert_steering=invert_steering,
            steering_max_range=steering_max_range,
            steering_normal_left=steering_normal_left,
            steering_normal_right=steering_normal_right,
            steering_max_left=steering_max_left,
            steering_max_right=steering_max_right,
            steering_knee_threshold=steering_knee_threshold,
        )
        throttle_byte = cls.speed_pct_to_byte(
            speed_pct,
            allow_reverse=allow_reverse,
            throttle_min_move_fwd=throttle_min_move_fwd,
            throttle_min_move_rev=throttle_min_move_rev,
            throttle_max_fwd=throttle_max_fwd,
        )
        eff_max_range = max(
            steering_max_range,
            steering_max_left if steering_max_left is not None else 0,
            steering_max_right if steering_max_right is not None else 0,
        )
        return cls.build_packet_from_bytes(
            steer_byte,
            throttle_byte,
            steering_max_range=eff_max_range,
            throttle_max_fwd=throttle_max_fwd,
        )

    @classmethod
    def build_stop_packet(cls) -> bytes:
        """Build the canonical neutral stop+center 16-byte UDP safety packet.

        Description:
            Produces the exact idle packet with steering centered (0x80),
            throttle stopped (0x80), and checksum 0x80.

        Args:
            None.

        Returns:
            bytes: 16-byte stop+center UDP packet.
        """
        return cls.build_packet_from_bytes(
            settings.STEERING_BYTE_CENTER,
            settings.THROTTLE_BYTE_STOP,
        )

    @classmethod
    def validate_packet(
        cls,
        packet: bytes,
        steering_max_range: int = settings.DEFAULT_STEERING_MAX_RANGE,
        throttle_max_fwd: int = settings.THROTTLE_BYTE_MAX_FWD,
    ) -> bool:
        """Verify structural, actuator-range, and XOR checksum integrity of a 16-byte UDP packet.

        input: packet (bytes), steering_max_range (int), throttle_max_fwd (int)
        output: True if packet conforms to hardware protocol, False otherwise
        """
        if len(packet) != settings.UDP_PACKET_LENGTH:
            return False

        dynamic_indices = {
            settings.UDP_STEERING_BYTE_INDEX,
            settings.UDP_THROTTLE_BYTE_INDEX,
            settings.UDP_AUX_BYTE_INDEX,
            settings.UDP_CHECKSUM_BYTE_INDEX,
        }
        for idx, expected_byte in enumerate(settings.UDP_BASE_PACKET):
            if idx not in dynamic_indices and packet[idx] != expected_byte:
                return False

        steer = packet[settings.UDP_STEERING_BYTE_INDEX]
        throttle = packet[settings.UDP_THROTTLE_BYTE_INDEX]
        aux = packet[settings.UDP_AUX_BYTE_INDEX]
        checksum = packet[settings.UDP_CHECKSUM_BYTE_INDEX]

        min_steer, max_steer = cls.steering_bounds(steering_max_range)
        if not (min_steer <= steer <= max_steer):
            return False
        safe_max_fwd = cls.clamp_int(
            throttle_max_fwd,
            settings.THROTTLE_CEIL_FWD_MIN_BYTE,
            settings.THROTTLE_CEIL_FWD_MAX_BYTE,
        )
        if not (settings.THROTTLE_BYTE_MAX_REV <= throttle <= safe_max_fwd):
            return False

        return checksum == cls.compute_checksum(steer, throttle, aux)

    @staticmethod
    def decode_bytes(packet: bytes) -> Tuple[int, int, int, int]:
        """Extract steering, throttle, auxiliary, and checksum bytes from a packet.

        Description:
            Convenience helper for diagnostics, logging, and automated tests.

        Args:
            packet (bytes): 16-byte UDP packet.

        Returns:
            Tuple[int, int, int, int]: ``(steering, throttle, aux, checksum)``.
        """
        if len(packet) != settings.UDP_PACKET_LENGTH:
            raise ValueError(
                f"Expected {settings.UDP_PACKET_LENGTH}-byte packet, got {len(packet)}."
            )
        return (
            packet[settings.UDP_STEERING_BYTE_INDEX],
            packet[settings.UDP_THROTTLE_BYTE_INDEX],
            packet[settings.UDP_AUX_BYTE_INDEX],
            packet[settings.UDP_CHECKSUM_BYTE_INDEX],
        )
