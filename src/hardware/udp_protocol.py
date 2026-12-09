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
    def wheel_pct_to_byte(
        cls,
        wheel_pct: float,
        steering_trim: int = settings.DEFAULT_STEERING_TRIM,
        invert_steering: bool = settings.DEFAULT_INVERT_STEERING,
        deadzone_jump: int = settings.STEERING_HARDWARE_DEADZONE_JUMP,
    ) -> int:
        """Convert normalized steering percentage [0, 100]% to hardware Byte 9.

        Description:
            Maps 50% (within ``STEERING_HARDWARE_CENTER_DEADBAND_PCT``) to
            ``STEERING_BYTE_CENTER + steering_trim``. Any non-center steering
            command jumps immediately past mechanical slack by ``deadzone_jump``
            and scales cleanly to ``STEERING_BYTE_MIN`` (0x40) at 0% and
            ``STEERING_BYTE_MAX`` (0xC0) at 100%. Supports optional hardware
            steering inversion.

        Args:
            wheel_pct (float): Desired steering percentage (50% = straight).
            steering_trim (int): Hardware center trim offset in [-20, +20] bytes.
            invert_steering (bool): When True, mirrors left/right around 50%.
            deadzone_jump (int): Byte jump outside center deadband to overcome
                mechanical steering slack on the physical RC car.

        Returns:
            int: Clamped hardware steering byte in [0x40, 0xC0].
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
        safe_trim = cls.clamp_int(
            steering_trim,
            settings.MIN_STEERING_TRIM,
            settings.MAX_STEERING_TRIM,
        )
        center_byte = cls.clamp_int(
            settings.STEERING_BYTE_CENTER + safe_trim,
            settings.STEERING_BYTE_MIN,
            settings.STEERING_BYTE_MAX,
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

        if offset_pct > 0.0:
            start_byte = min(float(settings.STEERING_BYTE_MAX), float(center_byte) + eff_jump)
            span = float(settings.STEERING_BYTE_MAX) - start_byte
            raw_byte = int(round(start_byte + mag * span))
            return cls.clamp_int(raw_byte, center_byte, settings.STEERING_BYTE_MAX)

        start_byte = max(float(settings.STEERING_BYTE_MIN), float(center_byte) - eff_jump)
        span = start_byte - float(settings.STEERING_BYTE_MIN)
        raw_byte = int(round(start_byte - mag * span))
        return cls.clamp_int(raw_byte, settings.STEERING_BYTE_MIN, center_byte)

    @classmethod
    def speed_pct_to_byte(
        cls,
        speed_pct: float,
        allow_reverse: bool = False,
    ) -> int:
        """Convert normalized speed percentage to hardware Byte 10 throttle.

        Description:
            Maps 0% to ``THROTTLE_BYTE_STOP`` (0x80). Positive percentages in
            (0, 100]% map linearly across [``THROTTLE_BYTE_MIN_FWD``,
            ``THROTTLE_BYTE_MAX_FWD``] so small speed values overcome motor
            deadband cleanly. Negative percentages map to reverse only when
            ``allow_reverse=True``; otherwise they clamp to stop (0x80).

        Args:
            speed_pct (float): Desired speed percentage.
            allow_reverse (bool): Permit negative speed values for manual reverse.

        Returns:
            int: Clamped hardware throttle byte.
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

        if clamped > settings.SPEED_PERCENT_MIN:
            ratio = clamped / settings.SPEED_PERCENT_MAX
            fwd_span = settings.THROTTLE_BYTE_MAX_FWD - settings.THROTTLE_BYTE_MIN_FWD
            raw_byte = int(round(settings.THROTTLE_BYTE_MIN_FWD + ratio * fwd_span))
            return cls.clamp_int(
                raw_byte,
                settings.THROTTLE_BYTE_MIN_FWD,
                settings.THROTTLE_BYTE_MAX_FWD,
            )

        # Reverse branch: map (-0, -100] -> [THROTTLE_BYTE_MIN_REV, THROTTLE_BYTE_MAX_REV]
        # overcoming static motor friction immediately (symmetric with forward mapping)
        rev_ratio = abs(clamped) / abs(settings.SPEED_PERCENT_MIN_REVERSE)
        rev_span = settings.THROTTLE_BYTE_MIN_REV - settings.THROTTLE_BYTE_MAX_REV
        raw_byte = int(round(settings.THROTTLE_BYTE_MIN_REV - rev_ratio * rev_span))
        return cls.clamp_int(
            raw_byte,
            settings.THROTTLE_BYTE_MAX_REV,
            settings.THROTTLE_BYTE_MIN_REV,
        )

    @classmethod
    def build_packet_from_bytes(
        cls,
        steering_byte: int,
        throttle_byte: int,
        aux_byte: int = settings.UDP_BASE_PACKET[settings.UDP_AUX_BYTE_INDEX],
    ) -> bytes:
        """Assemble a 16-byte UDP datagram from raw hardware actuator bytes.

        Description:
            Clamps steering and throttle bytes to safe hardware limits, copies
            ``UDP_BASE_PACKET``, inserts bytes 9/10/11, writes the XOR checksum
            at byte 14, and returns immutable ``bytes``.

        Args:
            steering_byte (int): Raw steering byte (clamped to [0x40, 0xC0]).
            throttle_byte (int): Raw throttle byte (clamped to [0x60, 0xB8]).
            aux_byte (int): Auxiliary byte at index 11 (clamped to [0x00, 0xFF]).

        Returns:
            bytes: Valid 16-byte UDP control packet.
        """
        safe_steer = cls.clamp_int(
            steering_byte,
            settings.STEERING_BYTE_MIN,
            settings.STEERING_BYTE_MAX,
        )
        safe_throttle = cls.clamp_int(
            throttle_byte,
            settings.THROTTLE_BYTE_MAX_REV,
            settings.THROTTLE_BYTE_MAX_FWD,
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
    ) -> bytes:
        """Build a 16-byte UDP control packet from normalized wheel/speed values.

        Description:
            Converts ``wheel_pct`` (with trim, deadzone compensation, and
            optional inversion) and ``speed_pct`` (with motor stall deadzone
            compensation) into safe actuator bytes with a valid XOR checksum.

        Args:
            wheel_pct (float): Steering percentage in [0.0, 100.0] (50% center).
            speed_pct (float): Speed percentage in [0.0, 100.0] (or negative if
                ``allow_reverse=True``).
            allow_reverse (bool): Whether negative throttle values are allowed.
            steering_trim (int): Hardware center trim byte offset in [-20, +20].
            invert_steering (bool): Invert left/right hardware steering byte.

        Returns:
            bytes: Encoded 16-byte UDP packet ready for transmission.
        """
        steer_byte = cls.wheel_pct_to_byte(
            wheel_pct,
            steering_trim=steering_trim,
            invert_steering=invert_steering,
        )
        throttle_byte = cls.speed_pct_to_byte(speed_pct, allow_reverse=allow_reverse)
        return cls.build_packet_from_bytes(steer_byte, throttle_byte)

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
    def validate_packet(cls, packet: bytes) -> bool:
        """Verify structural and checksum integrity of a 16-byte UDP packet.

        Description:
            Checks length, static header/footer bytes, safe actuator bounds,
            and Byte 14 XOR checksum equality.

        Args:
            packet (bytes): Candidate UDP datagram payload.

        Returns:
            bool: True if the packet conforms strictly to hardware protocol.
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

        if not (settings.STEERING_BYTE_MIN <= steer <= settings.STEERING_BYTE_MAX):
            return False
        if not (settings.THROTTLE_BYTE_MAX_REV <= throttle <= settings.THROTTLE_BYTE_MAX_FWD):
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
