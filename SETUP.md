# Badminton Highlight Editor - Setup Guide

## Prerequisites

- **Python 3.9+**
- **ffmpeg** (required for video/audio processing)

### Install ffmpeg

**macOS (Homebrew):**
```bash
brew install ffmpeg
```

**Ubuntu / Debian:**
```bash
sudo apt update && sudo apt install ffmpeg
```

**Windows:**
Download from https://ffmpeg.org/download.html and add to your system PATH.

Verify installation:
```bash
ffmpeg -version
```

## Project Setup

### 1. Clone the repository

```bash
git clone https://github.com/student-wangjun/badminton-highlight-editor.git
cd badminton-highlight-editor
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

### 3. Activate the virtual environment

**macOS / Linux:**
```bash
source .venv/bin/activate
```

**Windows:**
```cmd
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Download model weights (optional, for TrackNet)

TrackNet-based shuttlecock detection requires pre-trained model files. Place them in the `models/` directory:

- `TrackNet_best.pt` (~130 MB)
- `InpaintNet_best.pt` (~6 MB)

Also install the TrackNet dependencies (requires a GPU for reasonable performance):
```bash
pip install -r requirements-tracknet.txt
```

## Running the Application

### Web UI (recommended)

```bash
python3 start_server.py
```

Then open http://localhost:8501 in your browser.

### Alternative

```bash
python3 main.py
```

This will start the server and automatically open the browser.

## Project Structure

```
badminton-highlight-editor/
├── main.py                    # Entry point (auto-opens browser)
├── start_server.py            # Start server only
├── config.py                  # Detection and video parameters
├── core/                      # Audio/video processing pipeline
├── gui/                       # Flask web interface
├── models/                    # Pre-trained TrackNet weights (not in repo)
├── requirements.txt           # Python dependencies
└── requirements-tracknet.txt  # Optional TrackNet dependencies
```

## Troubleshooting

- **`ModuleNotFoundError: No module named 'flask'`** — Make sure the virtual environment is activated before running.
- **`ffmpeg timed out during version check`** — ffmpeg is installed but slow to respond. Usually harmless; the app will still work.
- **`ffmpeg not found`** — Install ffmpeg using the instructions above.
