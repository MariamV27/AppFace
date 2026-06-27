"""
main.py — Headless OpenCV loop for FaceTouchGuard.

Keyboard controls (window must be focused):
  q / ESC  → Quit
  d        → Toggle debug overlay
  p        → Toggle preview window
  f        → Toggle forehead zone
  1/2/3    → Set sensitivity: low / medium / high
  SPACE    → Pause / resume
"""
from __future__ import annotations

import sys
import time
from typing import Optional

import cv2
import numpy as np

from audio import AudioPlayer
from detector import FrameDebugInfo, TouchDetector
from sensitivity import PRESETS
from session_log import SessionLogger

# ---------------------------------------------------------------------------
# Overlay drawing helpers
# ---------------------------------------------------------------------------

ZONE_COLORS = {
    "left_cheek":  (0, 200, 255),
    "right_cheek": (0, 200, 255),
    "chin":        (255, 180,   0),
    "mouth":       (100, 255, 100),
    "forehead":    (200, 100, 255),
}
ALERT_COLOR  = (0,   50, 255)
OK_COLOR     = (50, 220,  50)
MUTED_COLOR  = (120, 120, 120)


def draw_overlay(
    frame: np.ndarray,
    debug: FrameDebugInfo,
    touch_count: int,
    sensitivity: str,
    paused: bool,
    include_forehead: bool,
    alert_flash: bool,
) -> np.ndarray:
    """Draw the debug / status overlay on top of the frame (in-place)."""
    h, w = frame.shape[:2]

    # ---- Zone hulls ----
    for zone_name, hull in debug.hulls.items():
        color = ZONE_COLORS.get(zone_name, (200, 200, 200))
        cv2.drawContours(frame, [hull], -1, color, 1, cv2.LINE_AA)

    # ---- Hand skeleton dots ----
    for pt in debug.hand_pts:
        cv2.circle(frame, pt, 3, (255, 255, 0), -1, cv2.LINE_AA)

    # ---- Alert flash ----
    if alert_flash:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), ALERT_COLOR, -1)
        cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

    # ---- Status bar (top-left) ----
    lines = [
        f"FaceTouchGuard  |  Touches: {touch_count}",
        f"Sensitivity: {sensitivity.upper()}   Forehead: {'ON' if include_forehead else 'off'}",
        f"{'⏸  PAUSED' if paused else 'MONITORING'}",
    ]
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (10, 28 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    MUTED_COLOR if paused else OK_COLOR, 1, cv2.LINE_AA)

    # ---- Debug pipeline state (bottom-left) ----
    pipeline = [
        ("Face",      debug.face_detected),
        ("Hand",      debug.hand_detected),
        (f"Gesture({debug.gesture or '?'})", debug.gesture not in ("", "Closed_Fist", "Open_Palm")),
        (f"Fingers({debug.fingers_extended})", debug.fingers_extended >= 1),
        ("In-bbox",   debug.hand_in_bbox),
        ("Depth-ok",  debug.depth_ok),
        ("In-hull",   debug.in_hull),
        (f"Consec({debug.consecutive})", debug.consecutive > 0),
    ]
    for i, (label, ok) in enumerate(pipeline):
        color = OK_COLOR if ok else MUTED_COLOR
        cv2.putText(frame, ("✓ " if ok else "· ") + label,
                    (10, h - 20 - (len(pipeline) - 1 - i) * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

    # ---- Key hint (bottom-right) ----
    hint = "q=quit  d=debug  f=forehead  1/2/3=sens  SPACE=pause"
    cv2.putText(frame, hint, (10, h - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (80, 80, 80), 1, cv2.LINE_AA)

    return frame


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run(
    sensitivity: str = "medium",
    include_forehead: bool = False,
    face_model: str = "models/face_landmarker.task",
    gesture_model: str = "models/gesture_recognizer.task",
    clips_dir: str = "clips",
    log_path: str = "session_log.json",
    show_debug: bool = True,
    show_preview: bool = True,
    camera_index: int = 0,
) -> None:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("[Error] Cannot open camera. Check permissions in System Settings → Privacy & Security → Camera.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)

    player  = AudioPlayer(clips_dir=clips_dir)
    logger  = SessionLogger(sensitivity_name=sensitivity, log_path=log_path)
    start_ms = None

    alert_flash_until: float = 0.0

    print("[FaceTouchGuard] Starting. Press q/ESC in the preview window to quit.")

    with TouchDetector(
        face_model_path=face_model,
        gesture_model_path=gesture_model,
        sensitivity=sensitivity,
        include_forehead=include_forehead,
    ) as detector:

        while True:
            ok, frame = cap.read()
            if not ok:
                print("[Warning] Frame dropped.")
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)   # Mirror — more natural for the user
            ts_ms  = int(time.time() * 1000)
            if start_ms is None:
                start_ms = ts_ms

            event, debug = detector.process(frame, ts_ms - start_ms)

            if event:
                logger.log_touch()
                player.play()
                alert_flash_until = time.time() + 0.4
                print(f"[Touch] Zone={event.zone}  Total={logger.touch_count}")

            # ---- Draw overlay ----
            if show_preview:
                display = frame.copy() if show_debug else frame
                if show_debug:
                    draw_overlay(
                        display, debug,
                        touch_count=logger.touch_count,
                        sensitivity=detector.preset.name,
                        paused=detector.paused,
                        include_forehead=detector.include_forehead,
                        alert_flash=(time.time() < alert_flash_until),
                    )
                cv2.imshow("FaceTouchGuard", display)

            # ---- Keyboard ----
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):          # q or ESC → quit
                break
            elif key == ord("d"):              # toggle debug
                show_debug = not show_debug
            elif key == ord("p"):              # toggle preview
                show_preview = not show_preview
                if not show_preview:
                    cv2.destroyAllWindows()
            elif key == ord("f"):              # toggle forehead
                detector.set_forehead(not detector.include_forehead)
                print(f"[Forehead] {'ON' if detector.include_forehead else 'off'}")
            elif key == ord("1"):
                detector.set_sensitivity("low");    print("[Sensitivity] low")
            elif key == ord("2"):
                detector.set_sensitivity("medium"); print("[Sensitivity] medium")
            elif key == ord("3"):
                detector.set_sensitivity("high");   print("[Sensitivity] high")
            elif key == ord(" "):              # SPACE → pause/resume
                detector.toggle_pause()
                print(f"[{'Paused' if detector.paused else 'Resumed'}]")

    # ---- Cleanup ----
    cap.release()
    cv2.destroyAllWindows()
    player.stop()
    logger.save()
    print(f"[Session] Touches: {logger.touch_count}  Duration: {logger.elapsed_seconds:.0f}s")


if __name__ == "__main__":
    run()
