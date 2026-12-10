"""Real UDP hardware driver with 20 Hz watchdog heartbeat and 10x safety stop.

Description:
    Implements ``CarInterface`` for the physical WiFi mini RC car. Runs a
    background daemon thread that continuously resends the latest 16-byte UDP
    control packet at 20 Hz (0.05 s interval) to satisfy the vehicle's motor
    watchdog, and dispatches 10 consecutive stop+center packets on emergency
    stop or disconnect.
"""

import atexit
import socket
import threading
import time
from typing import Any, Callable, Optional, Tuple
import weakref

from src.config import settings
from src.hardware.car_interface import CarInterface
from src.hardware.udp_protocol import UDPProtocol


class RCCarDriver(CarInterface):
    """Thread-safe UDP driver for the physical mini WiFi FPV RC car.

    Description:
        Manages UDP socket lifecycle, immediate command dispatch, 20 Hz
        background heartbeat transmission, and failsafe 10-packet stop bursts.

    Args:
        ip (str): Target RC car IPv4 address (default ``172.16.11.1``).
        port (int): Target RC car UDP port (default ``23458``).
        heartbeat_interval_sec (float): Delay between watchdog heartbeat
            packets in seconds (default ``0.05`` for 20 Hz).
        safety_stop_interval_sec (float): Delay between consecutive packets
            during the 10x emergency stop burst.
        sock (Optional[Any]): Optional injected UDP socket-like object for
            deterministic unit testing without network I/O.
    """

    def __init__(
        self,
        ip: str = settings.DEFAULT_CAR_IP,
        port: int = settings.DEFAULT_CAR_UDP_PORT,
        heartbeat_interval_sec: float = settings.HEARTBEAT_INTERVAL_SEC,
        safety_stop_interval_sec: float = settings.SAFETY_STOP_INTERVAL_SEC,
        sock: Optional[Any] = None,
    ) -> None:
        """Initialize driver configuration and thread synchronization state.

        Description:
            Stores network endpoints, timing intervals, and initializes neutral
            stop+center state prior to calling ``connect()``.

        Args:
            ip (str): Target RC car IPv4 address.
            port (int): Target RC car UDP port.
            heartbeat_interval_sec (float): Heartbeat resend interval in seconds.
            safety_stop_interval_sec (float): Interval between safety stop packets.
            sock (Optional[Any]): Optional externally provided socket object.

        Returns:
            None.
        """
        self._ip: str = ip
        self._port: int = port
        self._heartbeat_interval_sec: float = heartbeat_interval_sec
        self._safety_stop_interval_sec: float = safety_stop_interval_sec
        self._external_socket: Optional[Any] = sock
        self._socket: Optional[Any] = None

        self._lock: threading.Lock = threading.Lock()
        self._stop_event: threading.Event = threading.Event()
        self._heartbeat_thread: Optional[threading.Thread] = None

        self._connected: bool = False
        self._wheel_pct: float = settings.WHEEL_PERCENT_CENTER
        self._speed_pct: float = settings.SPEED_PERCENT_MIN
        self._steering_trim: int = settings.DEFAULT_STEERING_TRIM
        self._steering_max_range: int = settings.DEFAULT_STEERING_MAX_RANGE
        self._steering_normal_left: Optional[int] = None
        self._steering_normal_right: Optional[int] = None
        self._steering_max_left: Optional[int] = None
        self._steering_max_right: Optional[int] = None
        self._steering_knee_threshold: float = settings.DEFAULT_STEERING_KNEE_THRESHOLD
        self._throttle_min_move_fwd: int = settings.THROTTLE_BYTE_MIN_FWD
        self._throttle_max_fwd: int = settings.THROTTLE_BYTE_MAX_FWD
        self._throttle_min_move_rev: int = settings.THROTTLE_BYTE_MIN_REV
        self._invert_steering: bool = settings.DEFAULT_INVERT_STEERING
        self._current_packet: bytes = UDPProtocol.build_stop_packet()
        self._packets_sent: int = 0
        self._last_error: Optional[str] = None
        self._atexit_callback: Optional[Callable[[], None]] = None

    @property
    def is_connected(self) -> bool:
        """Return True if the UDP driver and heartbeat thread are active.

        Description:
            Thread-safely reads connection status.

        Args:
            None.

        Returns:
            bool: Active connection state.
        """
        with self._lock:
            return self._connected

    @property
    def packets_sent(self) -> int:
        """Return total number of UDP control packets transmitted since connect.

        Description:
            Provides diagnostic visibility into heartbeat and command throughput.

        Args:
            None.

        Returns:
            int: Count of transmitted UDP datagrams.
        """
        with self._lock:
            return self._packets_sent

    @property
    def last_error(self) -> Optional[str]:
        """Return the most recent socket transmission error message, if any.

        Description:
            Allows GUI status badges to surface WiFi link issues without
            crashing the control loop.

        Args:
            None.

        Returns:
            Optional[str]: Error string or None if healthy.
        """
        with self._lock:
            return self._last_error

    def connect(self) -> None:
        """Open UDP socket and start the 20 Hz background heartbeat thread.

        Description:
            Initializes the UDP socket (or uses the injected test socket),
            resets commands to neutral stop+center, and launches the daemon
            heartbeat loop. Safe to call when already connected (no-op).

        Args:
            None.

        Returns:
            None.
        """
        with self._lock:
            if self._connected:
                return
            if self._external_socket is not None:
                self._socket = self._external_socket
            else:
                udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                udp_sock.settimeout(settings.UDP_SOCKET_TIMEOUT_SEC)
                self._socket = udp_sock

            self._wheel_pct = settings.WHEEL_PERCENT_CENTER
            self._speed_pct = settings.SPEED_PERCENT_MIN
            self._current_packet = UDPProtocol.build_stop_packet()
            self._last_error = None
            self._stop_event.clear()
            self._connected = True

            self._heartbeat_thread = threading.Thread(
                target=self._heartbeat_loop,
                name="RCCarHeartbeat",
                daemon=True,
            )
            self._heartbeat_thread.start()

            driver_ref = weakref.ref(self)

            def _atexit_safety_stop() -> None:
                """Send failsafe 10x stop burst if interpreter exits while connected.

                Description:
                    Weakref-bound process-exit guard preventing runaway motors
                    without retaining a strong reference to driver instances.

                Args:
                    None.

                Returns:
                    None.
                """
                inst = driver_ref()
                if inst is not None and inst.is_connected:
                    inst.disconnect()

            self._atexit_callback = _atexit_safety_stop
            atexit.register(_atexit_safety_stop)

    def update_calibration(
        self,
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
    ) -> None:
        """Update real RC steering trim, asymmetric knee bounds, inversion, and motor floor/cap live.

        input: steering_trim (int), invert_steering (bool), steering_max_range (int), throttle_min_move_fwd (int), throttle_min_move_rev (int), throttle_max_fwd (int), steering_normal_left (Optional[int]), steering_normal_right (Optional[int]), steering_max_left (Optional[int]), steering_max_right (Optional[int]), steering_knee_threshold (float)
        output: None
        """
        with self._lock:
            self._steering_trim = UDPProtocol.clamp_int(
                steering_trim,
                settings.MIN_STEERING_TRIM,
                settings.MAX_STEERING_TRIM,
            )
            self._steering_max_range = UDPProtocol.clamp_int(
                steering_max_range,
                settings.MIN_STEERING_MAX_RANGE,
                settings.MAX_STEERING_MAX_RANGE,
            )
            self._steering_normal_left = (
                None
                if steering_normal_left is None
                else UDPProtocol.clamp_int(
                    steering_normal_left,
                    settings.MIN_STEERING_MAX_RANGE,
                    settings.MAX_STEERING_MAX_RANGE,
                )
            )
            self._steering_normal_right = (
                None
                if steering_normal_right is None
                else UDPProtocol.clamp_int(
                    steering_normal_right,
                    settings.MIN_STEERING_MAX_RANGE,
                    settings.MAX_STEERING_MAX_RANGE,
                )
            )
            self._steering_max_left = (
                None
                if steering_max_left is None
                else UDPProtocol.clamp_int(
                    steering_max_left,
                    settings.MIN_STEERING_MAX_RANGE,
                    settings.MAX_STEERING_MAX_RANGE,
                )
            )
            self._steering_max_right = (
                None
                if steering_max_right is None
                else UDPProtocol.clamp_int(
                    steering_max_right,
                    settings.MIN_STEERING_MAX_RANGE,
                    settings.MAX_STEERING_MAX_RANGE,
                )
            )
            self._steering_knee_threshold = UDPProtocol.clamp_float(
                steering_knee_threshold,
                settings.MIN_STEERING_KNEE_THRESHOLD,
                settings.MAX_STEERING_KNEE_THRESHOLD,
                nan_default=settings.DEFAULT_STEERING_KNEE_THRESHOLD,
            )
            self._throttle_min_move_fwd = UDPProtocol.clamp_int(
                throttle_min_move_fwd,
                settings.THROTTLE_FLOOR_FWD_MIN_BYTE,
                settings.THROTTLE_FLOOR_FWD_MAX_BYTE,
            )
            self._throttle_max_fwd = UDPProtocol.clamp_int(
                throttle_max_fwd,
                settings.THROTTLE_CEIL_FWD_MIN_BYTE,
                settings.THROTTLE_CEIL_FWD_MAX_BYTE,
            )
            self._throttle_min_move_rev = UDPProtocol.clamp_int(
                throttle_min_move_rev,
                settings.THROTTLE_FLOOR_REV_MIN_BYTE,
                settings.THROTTLE_FLOOR_REV_MAX_BYTE,
            )
            self._invert_steering = bool(invert_steering)

    def send_raw_bytes(
        self,
        steering_byte: int,
        throttle_byte: int,
    ) -> None:
        """Transmit a safe clamped 16-byte packet directly from raw steering and throttle bytes.

        input: steering_byte (int), throttle_byte (int)
        output: None
        """
        with self._lock:
            max_range = self._steering_max_range
        packet = UDPProtocol.build_packet_from_bytes(
            steering_byte=steering_byte,
            throttle_byte=throttle_byte,
            steering_max_range=max_range,
        )
        with self._lock:
            self._current_packet = packet
            sock = self._socket if self._connected else None
        if sock is not None:
            self._transmit_packet(sock, packet)

    def send_control(
        self,
        wheel_pct: float,
        speed_pct: float,
        allow_reverse: bool = False,
    ) -> None:
        """Update active steering/speed command and transmit immediately.

        Description:
            Encodes the 16-byte UDP packet with XOR checksum, stores it for
            subsequent 20 Hz heartbeat retransmissions, and transmits one
            packet immediately for minimal control latency.

        Args:
            wheel_pct (float): Desired steering percentage in [0.0, 100.0].
            speed_pct (float): Desired speed percentage in [0.0, 100.0] (or
                negative if ``allow_reverse=True``).
            allow_reverse (bool): Allow manual reverse throttle when True.

        Returns:
            None.
        """
        clamped_wheel = UDPProtocol.clamp_float(
            wheel_pct,
            settings.WHEEL_PERCENT_MIN,
            settings.WHEEL_PERCENT_MAX,
            nan_default=settings.WHEEL_PERCENT_CENTER,
        )
        lower_speed = (
            settings.SPEED_PERCENT_MIN_REVERSE
            if allow_reverse
            else settings.SPEED_PERCENT_MIN
        )
        clamped_speed = UDPProtocol.clamp_float(
            speed_pct,
            lower_speed,
            settings.SPEED_PERCENT_MAX,
            nan_default=settings.SPEED_PERCENT_MIN,
        )
        with self._lock:
            trim = self._steering_trim
            invert = self._invert_steering
            max_range = self._steering_max_range
            norm_left = self._steering_normal_left
            norm_right = self._steering_normal_right
            max_left = self._steering_max_left
            max_right = self._steering_max_right
            knee = self._steering_knee_threshold
            min_fwd = self._throttle_min_move_fwd
            max_fwd = self._throttle_max_fwd
            min_rev = self._throttle_min_move_rev
        packet = UDPProtocol.build_packet(
            clamped_wheel,
            clamped_speed,
            allow_reverse=allow_reverse,
            steering_trim=trim,
            invert_steering=invert,
            steering_max_range=max_range,
            throttle_min_move_fwd=min_fwd,
            throttle_min_move_rev=min_rev,
            throttle_max_fwd=max_fwd,
            steering_normal_left=norm_left,
            steering_normal_right=norm_right,
            steering_max_left=max_left,
            steering_max_right=max_right,
            steering_knee_threshold=knee,
        )

        with self._lock:
            self._wheel_pct = clamped_wheel
            self._speed_pct = clamped_speed
            packet_changed = packet != self._current_packet
            self._current_packet = packet
            sock = self._socket if (self._connected and packet_changed) else None
        if sock is not None:
            self._transmit_packet(sock, packet)

    def emergency_stop(self) -> None:
        """Reset command to stop+center and send 10 consecutive safety packets.

        Description:
            Overrides any active steering or throttle immediately and transmits
            ``SAFETY_STOP_PACKET_COUNT`` (10) neutral stop+center UDP packets
            so packet loss over WiFi cannot leave the RC car moving.

        Args:
            None.

        Returns:
            None.
        """
        stop_packet = UDPProtocol.build_stop_packet()
        with self._lock:
            self._wheel_pct = settings.WHEEL_PERCENT_CENTER
            self._speed_pct = settings.SPEED_PERCENT_MIN
            self._current_packet = stop_packet
            if self._socket is None:
                return

        for idx in range(settings.SAFETY_STOP_PACKET_COUNT):
            with self._lock:
                sock = self._socket
            if sock is None:
                break
            self._transmit_packet(sock, stop_packet)
            if (
                idx < settings.SAFETY_STOP_PACKET_COUNT - 1
                and self._safety_stop_interval_sec > 0.0
            ):
                time.sleep(self._safety_stop_interval_sec)

    def disconnect(self) -> None:
        """Stop heartbeat thread, transmit 10x stop safety burst, and close socket.

        Description:
            Guarantees the car receives 10 stop+center packets before releasing
            socket resources. Owned sockets are closed; externally injected
            test sockets are left open for post-disconnect inspection.

        Args:
            None.

        Returns:
            None.
        """
        self._stop_event.set()
        thread_to_join: Optional[threading.Thread] = None
        with self._lock:
            thread_to_join = self._heartbeat_thread
            self._heartbeat_thread = None

        if thread_to_join is not None and thread_to_join.is_alive():
            thread_to_join.join(timeout=settings.THREAD_JOIN_TIMEOUT_SEC)

        if self._socket is not None:
            self.emergency_stop()

        with self._lock:
            atexit_cb = self._atexit_callback
            self._atexit_callback = None
            if self._socket is not None and self._external_socket is None:
                try:
                    self._socket.close()
                except OSError:
                    pass
            self._socket = None
            self._connected = False

        if atexit_cb is not None:
            atexit.unregister(atexit_cb)

    def get_last_command(self) -> Tuple[float, float]:
        """Return the latest commanded (wheel_pct, speed_pct) pair.

        Description:
            Thread-safely exposes the active normalized control percentages.

        Args:
            None.

        Returns:
            Tuple[float, float]: ``(wheel_pct, speed_pct)``.
        """
        with self._lock:
            return (self._wheel_pct, self._speed_pct)

    def _heartbeat_loop(self) -> None:
        """Background daemon loop resending the active UDP packet at 20 Hz.

        Description:
            Maintains continuous communication with the RC car's firmware
            watchdog while connected. Exits cleanly when ``_stop_event`` is set.

        Args:
            None.

        Returns:
            None.
        """
        while not self._stop_event.is_set():
            with self._lock:
                sock = self._socket if self._connected else None
                packet = self._current_packet
            if sock is not None:
                self._transmit_packet(sock, packet)
            self._stop_event.wait(timeout=self._heartbeat_interval_sec)

    def _transmit_packet(self, sock: Any, packet: bytes) -> None:
        """Send a single UDP packet outside the state lock so network I/O never stalls callers.

        input: sock (Any) UDP socket handle, packet (bytes) validated 16-byte UDP packet
        output: None
        """
        try:
            sock.sendto(packet, (self._ip, self._port))
            with self._lock:
                self._packets_sent += 1
                self._last_error = None
        except OSError as exc:
            with self._lock:
                self._last_error = str(exc)
