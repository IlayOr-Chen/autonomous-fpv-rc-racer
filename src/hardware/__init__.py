"""Hardware communication and zero-lag video acquisition package.

Description:
    Provides the abstract CarInterface adapter, the 16-byte UDP protocol
    encoder/validator with XOR checksum, the threaded 20 Hz RCCarDriver with
    10x emergency-stop safety shutdown, and the zero-lag LatestFrameGrabber
    plus controllable VideoFilePlayer.
"""

from src.hardware.car_interface import CarInterface
from src.hardware.frame_grabber import (
    FramePacket,
    LatestFrameGrabber,
    VideoFilePlayer,
)
from src.hardware.isolated_grabber import IsolatedStreamGrabber
from src.hardware.rc_car_driver import RCCarDriver
from src.hardware.udp_protocol import UDPProtocol

__all__ = [
    "CarInterface",
    "FramePacket",
    "IsolatedStreamGrabber",
    "LatestFrameGrabber",
    "RCCarDriver",
    "UDPProtocol",
    "VideoFilePlayer",
]
