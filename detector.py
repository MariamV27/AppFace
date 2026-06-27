"""
detector.py — Core touch detection logic for FaceTouchGuard.

Runs MediaPipe Face Landmarker + Gesture Recognizer on each frame and
applies a layered filter pipeline to suppress false positives.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from face_zones import get_eyebrow_y, get_zone_hulls
from sensitivity import SensitivityPreset, get_preset

# ---------------------------------------------------------------------------
# Gestures that indicate the hand is NOT touching the face
# ---------------------------------------------------------------------------
REJECTED_GESTURES = {
    "Closed_Fist",   # Holding a cup, gripping
    "Open_Palm",     # Hovering / waving
    "Victory",       # V-sign
    "Thumb_Up",
    "Thumb_Down",
    "ILoveYou",
}

# Hand landmark indices (MediaPipe 21-point model)
FINGERTIP_IDS  = [4, 8, 12, 16, 20]   # Thumb, Index, Middle, Ring, Pinky
PIP_IDS        = [3, 6, 10, 14, 18]   # Corresponding PIP joints (or IP for thumb)
MCP_IDS        = [2, 5,  9, 13, 17]   # MCP joints


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class TouchEvent:
    zone: str
    fingertip_px: Tuple[int, int]
    timestamp: float = field(default_factory=time.time)


@dataclass
class FrameDebugInfo:
    """Diagnostic snapshot for the debug overlay."""
    face_detected: bool = False
    hand_detected: bool = False
    gesture: str = ""
    fingers_extended: int = 0
    hand_in_bbox: bool = False
    depth_ok: bool = False
    in_hull: bool = False
    consecutive: int = 0
    hulls: Dict[str, np.ndarray] = field(default_factory=dict)
    hand_pts: List[Tuple[int, int]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# TouchDetector
# ---------------------------------------------------------------------------

class TouchDetector:
    """
    Stateful detector that wraps MediaPipe and applies all filters.

    Usage:
        detector = TouchDetector("models/face_landmarker.task",
                                 "models/gesture_recognizer.task")
        event = detector.process(bgr_frame, timestamp_ms)
        if event:
            ...  # touch confirmed
    """

    def __init__(
        self,
        face_model_path: str = "models/face_landmarker.task",
        gesture_model_path: str = "models/gesture_recognizer.task",
        sensitivity: str = "medium",
        include_forehead: bool = False,
    ):
        self.preset: SensitivityPreset = get_preset(sensitivity)
        self.include_forehead = include_forehead

        # State
        self._consecutive: int = 0
        self._last_alert_time: float = 0.0
        self._paused: bool = False

        # Build MediaPipe tasks (VIDEO mode for per-frame timestamp sync)
        face_opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=face_model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._face_lm = mp_vision.FaceLandmarker.create_from_options(face_opts)

        gesture_opts = mp_vision.GestureRecognizerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=gesture_model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._gesture_rec = mp_vision.GestureRecognizer.create_from_options(gesture_opts)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def paused(self) -> bool:
        return self._paused

    def toggle_pause(self) -> None:
        self._paused = not self._paused

    def set_sensitivity(self, name: str) -> None:
        self.preset = get_preset(name)
        self._consecutive = 0

    def set_forehead(self, enabled: bool) -> None:
        self.include_forehead = enabled

    def process(
        self, bgr_frame: np.ndarray, timestamp_ms: int
    ) -> Tuple[Optional[TouchEvent], FrameDebugInfo]:
        """
        Run detection on one frame.

        Returns (TouchEvent | None, FrameDebugInfo).
        TouchEvent is non-None only when a confirmed touch is detected
        and the cooldown has elapsed.
        """
        debug = FrameDebugInfo()
        if self._paused:
            return None, debug

        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # ---- Run both models ----
        face_result    = self._face_lm.detect_for_video(mp_img, timestamp_ms)
        gesture_result = self._gesture_rec.recognize_for_video(mp_img, timestamp_ms)

        # ---- Face presence check ----
        if not face_result.face_landmarks:
            self._consecutive = 0
            return None, debug

        face_lms = face_result.face_landmarks[0]   # 478 landmarks
        debug.face_detected = True

        # Build zone hulls
        hulls = get_zone_hulls(face_lms, w, h, self.include_forehead)
        debug.hulls = hulls

        # Face bounding box in pixels
        face_xs = [lm.x * w for lm in face_lms]
        face_ys = [lm.y * h for lm in face_lms]
        face_bbox = (min(face_xs), min(face_ys), max(face_xs), max(face_ys))

        # Nose-tip z for depth filtering (landmark 4)
        nose_z = face_lms[4].z if len(face_lms) > 4 else 0.0

        # Eyebrow y for forehead guard
        eyebrow_y_px = get_eyebrow_y(face_lms, h)

        # ---- Hand loop ----
        if not gesture_result.hand_landmarks:
            self._consecutive = 0
            return None, debug

        debug.hand_detected = True
        touch_found = False
        hit_zone = ""
        hit_pt: Tuple[int, int] = (0, 0)

        for hand_idx, hand_lms in enumerate(gesture_result.hand_landmarks):
            # -- Filter 1: gesture classification --
            if gesture_result.gestures and hand_idx < len(gesture_result.gestures):
                top_gesture = gesture_result.gestures[hand_idx][0].category_name
                debug.gesture = top_gesture
                if top_gesture in REJECTED_GESTURES:
                    continue

            # -- Filter 2: finger extension --
            extended_tips: List[Tuple[int, int]] = []
            for tip_id, pip_id in zip(FINGERTIP_IDS, PIP_IDS):
                tip = hand_lms[tip_id]
                pip = hand_lms[pip_id]
                # Tip higher on screen (lower y value) than PIP → extended
                if tip.y < pip.y:
                    extended_tips.append(
                        (int(tip.x * w), int(tip.y * h))
                    )
            debug.fingers_extended = len(extended_tips)

            if len(extended_tips) < 2 and tip_id != 4:  # at least 2 non-thumb fingers
                # Allow single-finger touches (index finger poking face)
                if len(extended_tips) < 1:
                    continue

            # -- Filter 3: hand proximity (bbox overlap) --
            hand_xs = [lm.x * w for lm in hand_lms]
            hand_ys = [lm.y * h for lm in hand_lms]
            hand_bbox = (min(hand_xs), min(hand_ys), max(hand_xs), max(hand_ys))
            debug.hand_pts = [(int(x), int(y)) for x, y in zip(hand_xs, hand_ys)]

            if not self._bboxes_overlap(hand_bbox, face_bbox, min_overlap=0.25):
                continue
            debug.hand_in_bbox = True

            # -- Filter 4: Z-depth (hand should not be in front of face plane) --
            wrist_z = hand_lms[0].z
            if wrist_z < nose_z - self.preset.z_threshold:
                continue
            debug.depth_ok = True

            # -- Filter 5: point-in-hull --
            for tip_px in extended_tips:
                for zone_name, hull in hulls.items():
                    dist = cv2.pointPolygonTest(hull, tip_px, measureDist=True)
                    if dist >= -self.preset.distance_px:
                        # -- Filter 6: forehead y-guard --
                        if zone_name == "forehead" and eyebrow_y_px is not None:
                            if tip_px[1] < eyebrow_y_px - 20:
                                continue  # Fingertip above eyebrows — skip
                        debug.in_hull = True
                        touch_found = True
                        hit_zone = zone_name
                        hit_pt = tip_px
                        break
                if touch_found:
                    break

            if touch_found:
                break

        # -- Filter 7 & 8: consecutive frames + cooldown --
        if touch_found:
            self._consecutive += 1
            debug.consecutive = self._consecutive
            if self._consecutive >= self.preset.consecutive_frames:
                now = time.time()
                if now - self._last_alert_time >= self.preset.cooldown_s:
                    self._last_alert_time = now
                    self._consecutive = 0
                    return TouchEvent(zone=hit_zone, fingertip_px=hit_pt), debug
        else:
            self._consecutive = max(0, self._consecutive - 1)
            debug.consecutive = self._consecutive

        return None, debug

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _bboxes_overlap(
        a: Tuple[float, float, float, float],
        b: Tuple[float, float, float, float],
        min_overlap: float = 0.25,
    ) -> bool:
        """Return True if bbox 'a' overlaps bbox 'b' by at least min_overlap fraction of 'a'."""
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b

        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)

        if ix2 < ix1 or iy2 < iy1:
            return False  # No intersection

        inter_area = (ix2 - ix1) * (iy2 - iy1)
        a_area = max(1.0, (ax2 - ax1) * (ay2 - ay1))
        return (inter_area / a_area) >= min_overlap

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._face_lm.close()
        self._gesture_rec.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
