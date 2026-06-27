#!/usr/bin/env python3
"""
run.py — Entry point for FaceTouchGuard.

Usage:
    python run.py            # Headless OpenCV mode (keyboard controls)
    python run.py --gui      # Tkinter control panel
    python run.py --help     # Show all options
"""
import argparse
import sys


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="FaceTouchGuard",
        description="Detect face touches and shout funny alerts at you.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Keyboard controls (headless mode):
  q / ESC  → Quit
  d        → Toggle debug overlay
  p        → Toggle preview window
  f        → Toggle forehead zone
  1/2/3    → Set sensitivity: low / medium / high
  SPACE    → Pause / resume
""",
    )
    p.add_argument("--gui",        action="store_true",    help="Launch the Tkinter GUI control panel")
    p.add_argument("--sensitivity",default="medium",       choices=["low", "medium", "high"],
                   help="Detection sensitivity (default: medium)")
    p.add_argument("--forehead",   action="store_true",    help="Enable the forehead zone (higher FP rate)")
    p.add_argument("--no-debug",   action="store_true",    help="Hide the debug overlay on startup")
    p.add_argument("--camera",     type=int, default=0,    help="Camera device index (default: 0)")
    p.add_argument("--face-model", default="models/face_landmarker.task",
                   help="Path to face_landmarker.task model")
    p.add_argument("--gesture-model", default="models/gesture_recognizer.task",
                   help="Path to gesture_recognizer.task model")
    p.add_argument("--clips-dir",  default="clips",        help="Directory containing .aiff voice clips")
    p.add_argument("--log",        default="session_log.json", help="Session log output path")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Sanity-check Python version
    if sys.version_info < (3, 9) or sys.version_info >= (3, 13):
        print(f"[Warning] Python {sys.version_info.major}.{sys.version_info.minor} detected. "
              "MediaPipe officially supports 3.9–3.12.")

    if args.gui:
        from gui import run_gui
        run_gui()
    else:
        from main import run
        run(
            sensitivity=args.sensitivity,
            include_forehead=args.forehead,
            face_model=args.face_model,
            gesture_model=args.gesture_model,
            clips_dir=args.clips_dir,
            log_path=args.log,
            show_debug=not args.no_debug,
            show_preview=True,
            camera_index=args.camera,
        )


if __name__ == "__main__":
    main()
