#!/usr/bin/env bash
# setup.sh — Bootstrap FaceTouchGuard
# Creates venv, installs deps, downloads models, generates voice clips.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

# ---------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; RESET='\033[0m'
ok()   { echo -e "${GREEN}✓${RESET}  $*"; }
info() { echo -e "${CYAN}→${RESET}  $*"; }
warn() { echo -e "${YELLOW}⚠${RESET}  $*"; }
die()  { echo -e "${RED}✗  $*${RESET}"; exit 1; }

echo -e "${BOLD}╔══════════════════════════════════════╗${RESET}"
echo -e "${BOLD}║     FaceTouchGuard  ·  setup.sh      ║${RESET}"
echo -e "${BOLD}╚══════════════════════════════════════╝${RESET}"
echo ""

# ---------------------------------------------------------------------------
# 1. Python version check
# ---------------------------------------------------------------------------
info "Checking Python version..."
PY=$(command -v python3 || command -v python || die "python3 not found. Install Python 3.9–3.12.")
PY_VER=$("$PY" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
PY_MAJOR=$("$PY" -c "import sys; print(sys.version_info.major)")
PY_MINOR=$("$PY" -c "import sys; print(sys.version_info.minor)")

if [[ "$PY_MAJOR" -lt 3 || ( "$PY_MAJOR" -eq 3 && "$PY_MINOR" -lt 9 ) ]]; then
    die "Python $PY_VER is too old. MediaPipe requires 3.9–3.12."
fi
if [[ "$PY_MAJOR" -eq 3 && "$PY_MINOR" -ge 13 ]]; then
    warn "Python $PY_VER detected — MediaPipe wheels may not be available yet. Proceeding anyway."
else
    ok "Python $PY_VER"
fi

# ---------------------------------------------------------------------------
# 2. Virtual environment
# ---------------------------------------------------------------------------
VENV_DIR="$PROJECT_DIR/venv"
if [[ -d "$VENV_DIR" ]]; then
    ok "venv already exists, skipping creation."
else
    info "Creating virtual environment..."
    "$PY" -m venv "$VENV_DIR"
    ok "venv created at $VENV_DIR"
fi

PIP="$VENV_DIR/bin/pip"
PYTHON="$VENV_DIR/bin/python"

# ---------------------------------------------------------------------------
# 3. Install dependencies
# ---------------------------------------------------------------------------
info "Installing Python dependencies (this may take a minute)..."
"$PIP" install --upgrade pip --quiet
"$PIP" install -r "$PROJECT_DIR/requirements.txt" --quiet
ok "Dependencies installed."

# ---------------------------------------------------------------------------
# 4. Download MediaPipe model files
# ---------------------------------------------------------------------------
MODELS_DIR="$PROJECT_DIR/models"
mkdir -p "$MODELS_DIR"

download_if_missing() {
    local name="$1"
    local url="$2"
    local dest="$MODELS_DIR/$name"
    if [[ -f "$dest" ]]; then
        ok "$name already present, skipping download."
    else
        info "Downloading $name..."
        curl -fsSL -o "$dest" "$url" \
            || die "Failed to download $name. Check your internet connection."
        ok "$name downloaded ($(du -sh "$dest" | cut -f1))."
    fi
}

download_if_missing "face_landmarker.task" \
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

download_if_missing "gesture_recognizer.task" \
    "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"

# ---------------------------------------------------------------------------
# 5. Generate voice clips with macOS `say`
# ---------------------------------------------------------------------------
CLIPS_DIR="$PROJECT_DIR/clips"
mkdir -p "$CLIPS_DIR"

# Voice available on all macOS versions
VOICE="Samantha"

# Parallel arrays — bash 3.2 compatible (macOS default shell)
CLIP_FILES=(
    "01_stop.aiff"
    "02_bacteria.aiff"
    "03_mirror.aiff"
    "04_hands.aiff"
    "05_again.aiff"
    "06_dermatologist.aiff"
    "07_counted.aiff"
    "08_habit.aiff"
)
CLIP_TEXTS=(
    "Hey! Stop touching your face right now!"
    "Congratulations. You just transferred ten thousand bacteria to your face."
    "That pimple is not going anywhere. Step away from your face."
    "Your hands are not your friends right now."
    "Again?! Really?! Come on!"
    "Your dermatologist would be absolutely horrified."
    "I counted that. That is going on your permanent record."
    "Breaking news: touching your face does absolutely nothing to help."
)

info "Generating voice clips with macOS say (voice: $VOICE)..."
for i in "${!CLIP_FILES[@]}"; do
    filename="${CLIP_FILES[$i]}"
    text="${CLIP_TEXTS[$i]}"
    dest="$CLIPS_DIR/$filename"
    if [[ -f "$dest" ]]; then
        ok "$filename already exists, skipping."
    else
        say -v "$VOICE" -o "$dest" "$text" \
            && ok "$filename generated." \
            || warn "Failed to generate $filename (is 'say' available?)."
    fi
done

# ---------------------------------------------------------------------------
# 6. Smoke test — imports
# ---------------------------------------------------------------------------
info "Running import smoke test..."
"$PYTHON" - <<'EOF'
import mediapipe, cv2, numpy
print(f"  mediapipe {mediapipe.__version__}")
print(f"  opencv    {cv2.__version__}")
print(f"  numpy     {numpy.__version__}")
EOF
ok "All imports OK."

# ---------------------------------------------------------------------------
# 7. Self-test face_zones.py
# ---------------------------------------------------------------------------
info "Running face_zones self-test..."
"$PYTHON" "$PROJECT_DIR/face_zones.py"
ok "face_zones.py OK."

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
echo ""
echo -e "${BOLD}${GREEN}══════════════════════════════════════════════${RESET}"
echo -e "${BOLD}${GREEN}  Setup complete!  🎉${RESET}"
echo -e "${BOLD}${GREEN}══════════════════════════════════════════════${RESET}"
echo ""
echo -e "  ${BOLD}Headless mode (keyboard controls):${RESET}"
echo -e "    source venv/bin/activate && python run.py"
echo ""
echo -e "  ${BOLD}GUI mode:${RESET}"
echo -e "    source venv/bin/activate && python run.py --gui"
echo ""
echo -e "  ${BOLD}Options:${RESET}"
echo -e "    python run.py --sensitivity high --forehead"
echo -e "    python run.py --help"
echo ""
echo -e "  ${YELLOW}First run tip:${RESET} macOS will prompt for camera permission."
echo -e "  If denied, go to ${BOLD}System Settings → Privacy & Security → Camera${RESET}"
echo -e "  and enable your terminal app."
echo ""
