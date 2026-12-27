"""Thin CLI wrapper to run SLK MatchVision Milestone 1 video inspection.

Allows execution directly via `python scripts/inspect_video.py --video <path>`
without requiring a separate install step when run from the repository root.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Support running directly from repo root even if package is not installed editable yet.
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from matchvision.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
