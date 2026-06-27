"""
sensitivity.py — Sensitivity preset definitions for FaceTouchGuard.
"""
from dataclasses import dataclass
from typing import Dict


@dataclass
class SensitivityPreset:
    """Parameters controlling detection aggressiveness."""
    name: str
    distance_px: int        # Max px from fingertip to hull edge to count as "inside"
    consecutive_frames: int # Frames that must pass filters before alert
    cooldown_s: float       # Min seconds between successive alerts
    z_threshold: float      # Hand-vs-face depth tolerance (normalized units)


PRESETS: Dict[str, SensitivityPreset] = {
    "low":    SensitivityPreset("low",    distance_px=5,  consecutive_frames=4, cooldown_s=2.0, z_threshold=0.08),
    "medium": SensitivityPreset("medium", distance_px=10, consecutive_frames=3, cooldown_s=1.2, z_threshold=0.08),
    "high":   SensitivityPreset("high",   distance_px=20, consecutive_frames=2, cooldown_s=0.8, z_threshold=0.12),
}

DEFAULT_PRESET = "medium"


def get_preset(name: str) -> SensitivityPreset:
    """Return preset by name; falls back to medium if not found."""
    return PRESETS.get(name, PRESETS[DEFAULT_PRESET])
