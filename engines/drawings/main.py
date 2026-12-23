#!/usr/bin/env python3
"""
Direct script entry point for redact_drawings.
Usage:
    python main.py scan in.pdf -o candidates.csv
    python main.py preview in.pdf -o preview.pdf -r candidates.csv
    python main.py redact in.pdf -o out.pdf -r candidates.csv
"""

import sys
from pathlib import Path

# Add project root to sys.path so package can be imported directly
project_root = Path(__file__).resolve().parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from redact_drawings.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
