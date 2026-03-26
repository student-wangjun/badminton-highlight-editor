#!/usr/bin/env python3
"""Start the Flask server."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gui.app import run_app
run_app(port=8501)
