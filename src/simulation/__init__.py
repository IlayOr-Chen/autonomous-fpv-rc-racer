"""Interactive multi-theme FPV racing track simulator package.

Description:
    Provides selectable track color themes (White Mat, Dark Asphalt,
    High-Contrast Gray), metric closed circuit geometry, Ackermann/bicycle
    kinematics with 60-second race timer and lap counter, perspective FPV + 2D
    mini-map renderers, and ``SimCarInterface`` implementing ``CarInterface``.
"""

from src.simulation.fpv_renderer import FPVSimulatorRenderer
from src.simulation.kinematics import CarKinematics, CarTelemetryState
from src.simulation.sim_engine import SimCarInterface, SimulationSnapshot
from src.simulation.themes import TRACK_THEMES, TrackTheme, get_theme
from src.simulation.track import RacingTrack, TrackQueryResult

__all__ = [
    "CarKinematics",
    "CarTelemetryState",
    "FPVSimulatorRenderer",
    "RacingTrack",
    "SimCarInterface",
    "SimulationSnapshot",
    "TRACK_THEMES",
    "TrackQueryResult",
    "TrackTheme",
    "get_theme",
]
