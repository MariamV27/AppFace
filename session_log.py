"""
session_log.py — Session tracking and JSON logging for FaceTouchGuard.
"""
import json
import os
import time
from datetime import datetime


class SessionLogger:
    """Records touch events and writes a summary to session_log.json on exit."""

    def __init__(self, sensitivity_name: str, log_path: str = "session_log.json"):
        self.sensitivity_name = sensitivity_name
        self.log_path = log_path
        self._start_time = time.time()
        self._touch_count = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def log_touch(self) -> None:
        """Increment the touch counter by one."""
        self._touch_count += 1

    @property
    def touch_count(self) -> int:
        return self._touch_count

    @property
    def elapsed_seconds(self) -> float:
        return time.time() - self._start_time

    def save(self) -> None:
        """Append a session summary entry to the JSON log file."""
        entry = {
            "date": datetime.now().isoformat(timespec="seconds"),
            "touch_count": self._touch_count,
            "duration_seconds": round(self.elapsed_seconds, 1),
            "sensitivity": self.sensitivity_name,
        }

        # Load existing entries if any
        entries: list = []
        if os.path.exists(self.log_path):
            try:
                with open(self.log_path, "r") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        entries = data
            except (json.JSONDecodeError, IOError):
                pass  # Start fresh if corrupt

        entries.append(entry)

        with open(self.log_path, "w") as f:
            json.dump(entries, f, indent=2)

        print(f"[Session] Saved: {entry}")
