#!/usr/bin/env python3
"""Badminton Highlight Editor - Main entry point."""

import sys
import webbrowser
import threading
from pathlib import Path

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gui.app import run_app


def main():
    port = 8501
    # Open browser after a short delay to let the server start
    def _open_browser():
        try:
            webbrowser.open(f"http://localhost:{port}/badminton_edit")
        except Exception:
            pass
    threading.Timer(1.0, _open_browser).start()
    run_app(port=port)


if __name__ == "__main__":
    main()
