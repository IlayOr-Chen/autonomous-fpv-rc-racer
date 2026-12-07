"""Abstract Strategy/Adapter interface for RC car actuation.

Description:
    Defines the unified CarInterface contract implemented identically by both
    the real UDP hardware driver (RCCarDriver) and the software simulator
    (SimCarInterface). Guarantees that the autonomous control loop and GUI
    operate identically across physical hardware and simulation.
"""

from abc import ABC, abstractmethod
from types import TracebackType
from typing import Optional, Tuple, Type


class CarInterface(ABC):
    """Abstract base class for any controllable RC car backend.

    Description:
        Establishes lifecycle, control, telemetry, and emergency-stop methods
        along with safe context-manager teardown so exceptions never leave a
        vehicle moving uncontrollably.
    """

    @abstractmethod
    def connect(self) -> None:
        """Establish connection or initialize the car actuator backend.

        Description:
            Opens network sockets, starts heartbeat threads, or resets
            simulation state prior to accepting control commands.

        Args:
            None.

        Returns:
            None.
        """

    @abstractmethod
    def send_control(
        self,
        wheel_pct: float,
        speed_pct: float,
        allow_reverse: bool = False,
    ) -> None:
        """Apply steering and speed commands to the vehicle.

        Description:
            Accepts normalized control percentages where ``wheel_pct`` spans
            0% (full left) to 100% (full right) with 50% straight, and
            ``speed_pct`` spans 0% (stop) to 100% (max forward), or negative
            values when ``allow_reverse`` is explicitly enabled in manual mode.

        Args:
            wheel_pct (float): Desired steering percentage in [0.0, 100.0].
            speed_pct (float): Desired throttle percentage in [0.0, 100.0]
                (or [-100.0, 100.0] when ``allow_reverse=True``).
            allow_reverse (bool): Whether negative throttle percentages are
                permitted (manual driving only).

        Returns:
            None.
        """

    @abstractmethod
    def emergency_stop(self) -> None:
        """Immediately halt the vehicle and center the steering.

        Description:
            Executes the highest-priority safety stop procedure (e.g., 10x
            stop+center UDP burst on real hardware, instant brake in simulator).

        Args:
            None.

        Returns:
            None.
        """

    @abstractmethod
    def disconnect(self) -> None:
        """Safely shut down the actuator backend and release resources.

        Description:
            Performs a safe stop before terminating background threads and
            closing sockets or handles.

        Args:
            None.

        Returns:
            None.
        """

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Report whether the car backend is currently active and connected.

        Description:
            Indicates whether commands can be safely transmitted to the backend.

        Args:
            None.

        Returns:
            bool: True if connected and active, False otherwise.
        """

    @abstractmethod
    def get_last_command(self) -> Tuple[float, float]:
        """Return the most recently applied steering and speed command.

        Description:
            Allows GUI telemetry and loggers to query the exact active command.

        Args:
            None.

        Returns:
            Tuple[float, float]: ``(wheel_pct, speed_pct)`` pair.
        """

    def __enter__(self) -> "CarInterface":
        """Enter runtime context and connect to the vehicle backend.

        Description:
            Connects automatically when used in a ``with`` block.

        Args:
            None.

        Returns:
            CarInterface: Connected car interface instance.
        """
        self.connect()
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        """Exit runtime context with guaranteed emergency stop and disconnect.

        Description:
            Always triggers ``emergency_stop`` and ``disconnect`` regardless of
            whether the block exited normally or raised an exception.

        Args:
            exc_type (Optional[Type[BaseException]]): Exception class if raised.
            exc_val (Optional[BaseException]): Exception instance if raised.
            exc_tb (Optional[TracebackType]): Traceback object if raised.

        Returns:
            None.
        """
        try:
            self.emergency_stop()
        finally:
            self.disconnect()
