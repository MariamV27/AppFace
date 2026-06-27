"""
gui.py — Tkinter control panel for FaceTouchGuard.

Runs OpenCV capture on a background thread; Tkinter lives on the main thread.
"""
from __future__ import annotations

import threading
import time
import tkinter as tk
from tkinter import ttk
from typing import Optional

import cv2
import numpy as np

from audio import AudioPlayer
from detector import TouchDetector, FrameDebugInfo
from main import draw_overlay          # Reuse the same overlay renderer
from sensitivity import PRESETS
from session_log import SessionLogger

PIL_AVAILABLE = False
try:
    from PIL import Image, ImageTk   # type: ignore
    PIL_AVAILABLE = True
except ImportError:
    pass                             # Preview label will show a placeholder message


class FaceTouchGuardApp:
    """Tkinter GUI wrapper around the core detector."""

    WINDOW_TITLE = "FaceTouchGuard"
    PREVIEW_W    = 640
    PREVIEW_H    = 360

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(self.WINDOW_TITLE)
        self.root.resizable(False, False)
        self.root.configure(bg="#1a1a2e")

        # State
        self._running      = False
        self._show_debug   = True
        self._sensitivity  = tk.StringVar(value="medium")
        self._touch_count  = tk.IntVar(value=0)
        self._status_text  = tk.StringVar(value="Stopped")
        self._elapsed_text = tk.StringVar(value="00:00")

        self._detector: Optional[TouchDetector] = None
        self._player:   Optional[AudioPlayer]   = None
        self._logger:   Optional[SessionLogger] = None
        self._cap:      Optional[cv2.VideoCapture] = None
        self._thread:   Optional[threading.Thread]  = None
        self._alert_flash_until: float = 0.0
        self._start_ts_ms: Optional[int] = None

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        PAD = dict(padx=10, pady=6)
        DARK   = "#1a1a2e"
        CARD   = "#16213e"
        ACCENT = "#e94560"
        TEXT   = "#eaeaea"
        MUTED  = "#888"

        title_lbl = tk.Label(self.root, text="🛡  FaceTouchGuard",
                             font=("Helvetica", 18, "bold"),
                             fg=ACCENT, bg=DARK)
        title_lbl.pack(pady=(16, 4))

        subtitle = tk.Label(self.root, text="Stop touching your face — locally, privately.",
                            font=("Helvetica", 10), fg=MUTED, bg=DARK)
        subtitle.pack()

        # --- Preview canvas ---
        self._preview_label = tk.Label(self.root, bg="black",
                                       width=self.PREVIEW_W, height=self.PREVIEW_H)
        self._preview_label.pack(padx=16, pady=10)
        if not PIL_AVAILABLE:
            self._preview_label.config(
                text="Install Pillow for live preview:\npip install Pillow",
                fg=MUTED, font=("Helvetica", 11))

        # --- Stats row ---
        stats_frame = tk.Frame(self.root, bg=CARD, relief="flat")
        stats_frame.pack(fill="x", padx=16, pady=(0, 6))

        tk.Label(stats_frame, text="Touches:", fg=MUTED,
                 bg=CARD, font=("Helvetica", 11)).grid(row=0, column=0, **PAD)
        tk.Label(stats_frame, textvariable=self._touch_count,
                 fg=ACCENT, bg=CARD,
                 font=("Helvetica", 20, "bold")).grid(row=0, column=1, **PAD)

        tk.Label(stats_frame, text="Elapsed:", fg=MUTED,
                 bg=CARD, font=("Helvetica", 11)).grid(row=0, column=2, **PAD)
        tk.Label(stats_frame, textvariable=self._elapsed_text,
                 fg=TEXT, bg=CARD,
                 font=("Helvetica", 14, "bold")).grid(row=0, column=3, **PAD)

        tk.Label(stats_frame, textvariable=self._status_text,
                 fg=TEXT, bg=CARD,
                 font=("Helvetica", 11, "italic")).grid(row=0, column=4, padx=20, pady=6)

        # --- Controls row ---
        ctrl_frame = tk.Frame(self.root, bg=DARK)
        ctrl_frame.pack(fill="x", padx=16, pady=6)

        self._start_btn = tk.Button(
            ctrl_frame, text="▶  Start", command=self._start,
            bg=ACCENT, fg="white", activebackground="#c73652",
            font=("Helvetica", 12, "bold"),
            relief="flat", padx=18, pady=8, cursor="hand2")
        self._start_btn.pack(side="left", padx=(0, 8))

        self._stop_btn = tk.Button(
            ctrl_frame, text="■  Stop", command=self._stop,
            bg="#333", fg=MUTED, activebackground="#555",
            font=("Helvetica", 12), state="disabled",
            relief="flat", padx=18, pady=8, cursor="hand2")
        self._stop_btn.pack(side="left", padx=(0, 16))

        tk.Label(ctrl_frame, text="Sensitivity:", fg=MUTED,
                 bg=DARK, font=("Helvetica", 11)).pack(side="left")
        sens_menu = ttk.Combobox(
            ctrl_frame, textvariable=self._sensitivity,
            values=list(PRESETS.keys()), state="readonly", width=8)
        sens_menu.pack(side="left", padx=6)
        sens_menu.bind("<<ComboboxSelected>>", self._on_sensitivity_change)

        self._debug_btn = tk.Button(
            ctrl_frame, text="Debug ON", command=self._toggle_debug,
            bg="#333", fg=TEXT, font=("Helvetica", 10),
            relief="flat", padx=10, pady=6, cursor="hand2")
        self._debug_btn.pack(side="left", padx=(16, 0))

        tk.Label(self.root, text="macOS only · runs entirely on-device · no cloud",
                 fg="#555", bg=DARK, font=("Helvetica", 9)).pack(pady=(4, 10))

    # ------------------------------------------------------------------
    # Button handlers
    # ------------------------------------------------------------------

    def _start(self) -> None:
        if self._running:
            return
        self._running = True
        self._start_btn.config(state="disabled", bg="#555", fg="#888")
        self._stop_btn.config(state="normal", bg="#e94560", fg="white")
        self._status_text.set("Monitoring…")
        self._touch_count.set(0)

        sens = self._sensitivity.get()
        self._player  = AudioPlayer(clips_dir="clips")
        self._logger  = SessionLogger(sensitivity_name=sens)
        self._detector = TouchDetector(
            face_model_path="models/face_landmarker.task",
            gesture_model_path="models/gesture_recognizer.task",
            sensitivity=sens,
        )
        self._cap = cv2.VideoCapture(0)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
        self._start_ts_ms = None

        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        self._tick_elapsed()

    def _stop(self) -> None:
        self._running = False
        self._start_btn.config(state="normal", bg="#e94560", fg="white")
        self._stop_btn.config(state="disabled", bg="#333", fg="#888")
        self._status_text.set("Stopped")
        self._elapsed_text.set("00:00")
        if self._player:
            self._player.stop()
        if self._logger:
            self._logger.save()
        if self._detector:
            self._detector.close()
        if self._cap:
            self._cap.release()

    def _toggle_debug(self) -> None:
        self._show_debug = not self._show_debug
        self._debug_btn.config(text=f"Debug {'ON' if self._show_debug else 'OFF'}")

    def _on_sensitivity_change(self, _event=None) -> None:
        if self._detector:
            self._detector.set_sensitivity(self._sensitivity.get())

    def _on_close(self) -> None:
        self._stop()
        self.root.destroy()

    # ------------------------------------------------------------------
    # Capture loop (background thread)
    # ------------------------------------------------------------------

    def _capture_loop(self) -> None:
        while self._running:
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)
            ts_ms = int(time.time() * 1000)
            if self._start_ts_ms is None:
                self._start_ts_ms = ts_ms

            event, debug = self._detector.process(frame, ts_ms - self._start_ts_ms)

            if event:
                self._logger.log_touch()
                self._player.play()
                self._alert_flash_until = time.time() + 0.4
                # Schedule GUI update on main thread
                self.root.after(0, lambda: self._touch_count.set(self._logger.touch_count))

            if PIL_AVAILABLE:
                display = frame.copy()
                if self._show_debug:
                    draw_overlay(
                        display, debug,
                        touch_count=self._logger.touch_count,
                        sensitivity=self._detector.preset.name,
                        paused=self._detector.paused,
                        include_forehead=self._detector.include_forehead,
                        alert_flash=(time.time() < self._alert_flash_until),
                    )
                # Resize to preview dimensions
                small = cv2.resize(display, (self.PREVIEW_W, self.PREVIEW_H))
                rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb_small)
                photo = ImageTk.PhotoImage(image=img)
                # Schedule label update on main thread
                self.root.after(0, self._update_preview, photo)

    def _update_preview(self, photo) -> None:
        if self._running:
            self._preview_label.config(image=photo)
            self._preview_label.image = photo   # Prevent GC

    # ------------------------------------------------------------------
    # Elapsed timer (runs on main thread via after())
    # ------------------------------------------------------------------

    def _tick_elapsed(self) -> None:
        if not self._running or self._logger is None:
            return
        secs = int(self._logger.elapsed_seconds)
        self._elapsed_text.set(f"{secs // 60:02d}:{secs % 60:02d}")
        self.root.after(1000, self._tick_elapsed)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_gui() -> None:
    root = tk.Tk()
    app = FaceTouchGuardApp(root)
    root.mainloop()


if __name__ == "__main__":
    run_gui()
