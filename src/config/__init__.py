"""Configuration package for the Autonomous FPV RC Racer framework.

Description:
    Exposes centralized constant definitions (zero magic numbers policy)
    and JSON profile persistence utilities for live-tunable parameters.
"""

from src.config.profile_manager import ProfileManager, TunableProfile
from src.config import settings

__all__ = [
    "ProfileManager",
    "TunableProfile",
    "settings",
]
