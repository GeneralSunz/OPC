"""pytest configuration: add src to path."""

import sys
from pathlib import Path

# Add the src directory to Python path
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))
