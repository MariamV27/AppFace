"""
audio.py — Background audio playback with queuing for FaceTouchGuard.

Uses macOS `afplay` (built-in). Clips cycle through a shuffled deck so
every clip plays before any repeats. Only one clip can be queued while
another is playing — rapid touches don't stack up indefinitely.

Run this file directly for a smoke test:
    python audio.py
"""
from __future__ import annotations

import os
import queue
import random
import subprocess
import threading
from typing import List, Optional


# ---------------------------------------------------------------------------
# Shuffled-deck cycling
# ---------------------------------------------------------------------------

class ClipDeck:
    """Cycles through a list of clip paths in shuffled order, without repeats."""

    def __init__(self, paths: List[str]):
        if not paths:
            raise ValueError("ClipDeck needs at least one clip path.")
        self._all = list(paths)
        self._deck: List[str] = []

    def next(self) -> str:
        if not self._deck:
            self._deck = list(self._all)
            random.shuffle(self._deck)
        return self._deck.pop()


# ---------------------------------------------------------------------------
# Background player
# ---------------------------------------------------------------------------

class AudioPlayer:
    """
    Plays audio clips in a background thread using afplay.

    - Current clip always finishes before the next starts.
    - At most ONE clip is queued while another plays.
    - Rapid calls drop silently if the queue slot is already taken.
    """

    def __init__(self, clips_dir: str = "clips"):
        self._clips_dir = clips_dir
        self._deck: Optional[ClipDeck] = None
        self._queue: queue.Queue[str] = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._current_proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()

        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

        self._load_clips()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def play(self, clip_path: Optional[str] = None) -> None:
        """
        Enqueue a clip for playback.

        If clip_path is None, the next clip from the deck is used.
        If the queue is full (one already waiting), the new clip replaces
        the queued one so we never stack more than 2 clips total.
        """
        if self._deck is None:
            return  # No clips available — silent fail

        path = clip_path or self._deck.next()
        if not os.path.exists(path):
            print(f"[Audio] Clip not found: {path}")
            return

        # Drain the queue and replace with the new item
        try:
            self._queue.get_nowait()
        except queue.Empty:
            pass

        try:
            self._queue.put_nowait(path)
        except queue.Full:
            pass  # Should not happen after draining, but be safe

    def stop(self) -> None:
        """Signal the worker to stop after the current clip finishes."""
        self._stop_event.set()
        with self._lock:
            if self._current_proc and self._current_proc.poll() is None:
                self._current_proc.terminate()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _load_clips(self) -> None:
        if not os.path.isdir(self._clips_dir):
            print(f"[Audio] Clips directory not found: {self._clips_dir!r}. No audio will play.")
            return

        paths = sorted(
            os.path.join(self._clips_dir, f)
            for f in os.listdir(self._clips_dir)
            if f.lower().endswith((".aiff", ".mp3", ".wav", ".m4a"))
        )
        if not paths:
            print(f"[Audio] No audio files found in {self._clips_dir!r}.")
            return

        self._deck = ClipDeck(paths)
        print(f"[Audio] Loaded {len(paths)} clip(s) from {self._clips_dir!r}.")

    def _worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                path = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                proc = subprocess.Popen(
                    ["afplay", path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                with self._lock:
                    self._current_proc = proc
                proc.wait()
                with self._lock:
                    self._current_proc = None
            except FileNotFoundError:
                print("[Audio] `afplay` not found. Are you on macOS?")
            except Exception as exc:
                print(f"[Audio] Playback error: {exc}")


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import time

    player = AudioPlayer(clips_dir="clips")
    print("[Test] Playing first clip...")
    player.play()
    time.sleep(0.5)
    print("[Test] Queuing a second clip while first plays...")
    player.play()
    time.sleep(8)  # Wait long enough for both clips to finish
    player.stop()
    print("[Test] Done.")
