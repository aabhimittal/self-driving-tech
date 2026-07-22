"""Make ``src/`` importable when running pytest directly (belt-and-suspenders).

``pyproject.toml`` already sets ``pythonpath = ["src"]``; this keeps
``pytest tests/`` working even if invoked without that configuration.
"""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
