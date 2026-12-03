"""Project-relative runtime paths; optional mounted public data for deployment/testing."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("OLIST_DATA_DIR", ROOT / "data")).resolve()
