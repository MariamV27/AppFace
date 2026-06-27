# FaceTouchGuard 🛡️

**FaceTouchGuard** is a private, fully local computer vision application that helps you stop touching your face by actively monitoring your webcam and alerting you when your hands touch specific zones of your face. 

Built with Python, OpenCV, and MediaPipe, it runs entirely on-device (macOS supported), ensuring your camera feed is never sent to the cloud.

## Features ✨
- **Local & Private**: All processing happens on-device using MediaPipe models. No internet connection required.
- **Multiple Interfaces**:
  - **Headless Mode**: A lightweight OpenCV-only window with keyboard controls.
  - **GUI Mode**: A sleek Tkinter-based control panel to easily manage settings and view statistics.
- **Customizable Sensitivity**: Choose between low, medium, and high sensitivity levels to suit your preferences and environment.
- **Zone Detection**: Actively monitors touches to the cheeks, chin, and mouth. The forehead zone can be toggled on or off.
- **Audio Alerts**: Plays audio clips automatically when a face touch is detected to immediately remind you.
- **Debug Overlay**: Toggleable debug view showing detection data, landmarks, hand skeletal tracking, and bounding boxes.
- **Session Logging**: Automatically logs your sessions and keeps track of your touch counts and elapsed time.

## Installation 🚀

1. **Clone the repository:**
   ```bash
   git clone <your-repository-url>
   cd FaceTouchGuard
   ```

2. **Set up a Virtual Environment (Recommended):**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: Ensure you have `Pillow` installed if you want live preview in the GUI: `pip install Pillow`)*

4. **Models & Assets:**
   Ensure the `models/` directory contains the required MediaPipe `.task` models (`face_landmarker.task` and `gesture_recognizer.task`). Audio files should be placed in the `clips/` directory.

## Usage 💻

### GUI Mode (Recommended)
Launch the graphical control panel for an easy-to-use interface:
```bash
python run.py --gui
```

### Headless Mode
Launch the lightweight OpenCV loop directly:
```bash
python run.py
```
**Keyboard Controls (Headless Mode):**
- `q` / `ESC` : Quit the application
- `d` : Toggle debug overlay
- `p` : Toggle preview window
- `f` : Toggle forehead monitoring zone
- `1` / `2` / `3` : Set sensitivity (low / medium / high)
- `SPACE` : Pause / Resume monitoring

## Requirements 📦
- Python 3.9 - 3.12 (MediaPipe currently supports up to 3.12)
- macOS (built and tested for Mac environments, specifically leveraging AVFoundation for camera access)
- Camera Permissions (Ensure your terminal or IDE has permission to access the camera in `System Settings → Privacy & Security → Camera`)

## How It Works 🧠
FaceTouchGuard combines MediaPipe's Face Landmarker and Hand Gesture Recognizer to track facial landmarks and hand coordinates in 3D space. It calculates the depth and intersection of your hand's position relative to defined facial zone polygons (convex hulls). If the hand correctly aligns with a zone over consecutive frames, a "touch" is registered.

## Privacy 🔒
Privacy is a core feature of this tool. No image or video data is ever saved or transmitted. The webcam stream is strictly processed in real-time within your computer's local memory.

## License 📄
[Add your license here]
