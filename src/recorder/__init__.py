"""Synchronized race recording package.

Description:
    Exposes ``RaceRecorder`` and ``RecordingSessionPaths`` for writing
    synchronized raw video, annotated AR overlay video, telemetry CSV logs,
    and PNG screenshots into ``recordings/``.
"""

from src.recorder.race_recorder import RaceRecorder, RecordingSessionPaths

__all__ = [
    "RaceRecorder",
    "RecordingSessionPaths",
]
