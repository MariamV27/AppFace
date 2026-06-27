"""
face_zones.py — MediaPipe face landmark indices for acne-prone zones.

Each zone is defined as a list of landmark indices from the 478-point
MediaPipe Face Landmarker model. Convex hulls are computed per-frame
from the projected 2-D coordinates.

Run this file directly for a self-test:
    python face_zones.py
"""
from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Landmark index sets per zone
# ---------------------------------------------------------------------------

# Left cheek (from viewer's perspective = subject's right anatomical cheek)
LEFT_CHEEK_INDICES: List[int] = [
    234, 93, 132, 58, 172, 136, 150, 149, 176, 148,
    152, 377, 400, 378, 379, 365, 397, 288, 361, 323,
    116, 123, 147, 213, 192, 214, 210, 211, 32, 208,
]

# Right cheek (from viewer's perspective = subject's left anatomical cheek)
RIGHT_CHEEK_INDICES: List[int] = [
    454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
    345, 352, 376, 433, 416, 434, 430, 431, 262, 428,
]

# Chin / lower jawline
CHIN_INDICES: List[int] = [
    152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
    234, 127, 162, 21, 54,
    454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
    284, 251, 389, 356,
    175, 199, 200, 18, 17,
]

# Mouth perimeter (outer lip region)
MOUTH_INDICES: List[int] = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
    76, 77, 90, 180, 85, 16, 315, 404, 320, 307, 306, 408,
]

# Forehead (optional — higher false-positive rate)
FOREHEAD_INDICES: List[int] = [
    10, 338, 297, 332, 284, 251, 389, 356,
    454, 323, 361, 288,
    127, 162, 21, 54, 103, 67, 109,
    10, 151, 9, 8, 107, 66, 105, 63, 70,
    156, 143, 116, 123,
    383, 372, 345, 352,
]

ZONE_INDICES: Dict[str, List[int]] = {
    "left_cheek":  LEFT_CHEEK_INDICES,
    "right_cheek": RIGHT_CHEEK_INDICES,
    "chin":        CHIN_INDICES,
    "mouth":       MOUTH_INDICES,
    "forehead":    FOREHEAD_INDICES,
}

# Eyebrow landmarks used for the forehead y-guard filter
EYEBROW_INDICES: List[int] = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46,
                               300, 293, 334, 296, 336, 285, 295, 282, 283, 276]


# ---------------------------------------------------------------------------
# Runtime helper — build convex hulls from a detection result
# ---------------------------------------------------------------------------

def get_zone_hulls(
    face_landmarks,          # mediapipe NormalizedLandmarkList (list of 478)
    image_w: int,
    image_h: int,
    include_forehead: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Convert normalised landmark coordinates → pixel-space convex hulls.

    Returns a dict mapping zone name → hull array (shape: Nx1x2, dtype int32),
    ready for cv2.pointPolygonTest / cv2.drawContours.
    """
    import cv2  # local import so the module is importable without cv2 for tests

    hulls: Dict[str, np.ndarray] = {}
    zones = {k: v for k, v in ZONE_INDICES.items()
             if k != "forehead" or include_forehead}

    for zone_name, indices in zones.items():
        pts = []
        for idx in indices:
            if idx >= len(face_landmarks):
                continue
            lm = face_landmarks[idx]
            pts.append([int(lm.x * image_w), int(lm.y * image_h)])

        if len(pts) < 3:
            continue

        pts_array = np.array(pts, dtype=np.int32)
        hull = cv2.convexHull(pts_array)
        hulls[zone_name] = hull

    return hulls


def get_eyebrow_y(face_landmarks, image_h: int) -> Optional[float]:
    """Return the average pixel-y of eyebrow landmarks (lower = higher on screen)."""
    ys = []
    for idx in EYEBROW_INDICES:
        if idx < len(face_landmarks):
            ys.append(face_landmarks[idx].y * image_h)
    return float(np.mean(ys)) if ys else None


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("face_zones.py — zone index counts:")
    for name, indices in ZONE_INDICES.items():
        print(f"  {name:15s}: {len(indices)} indices, unique={len(set(indices))}")
    print("  eyebrow guard :", len(EYEBROW_INDICES), "indices")
    print("OK")
