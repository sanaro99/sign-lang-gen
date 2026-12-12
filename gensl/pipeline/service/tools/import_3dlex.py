"""Add the 3D-LEX v1.0 ASL motion-capture signs to the motion library.

    python tools/import_3dlex.py [--glb motion-assets/3d-lex/ASL_ANIM_GLB.zip] [--prefer studio-galt|3d-lex]

Kept for older notes; it is now `python tools/build_sign_library.py --only 3d-lex`. The reading code lives in
signsources/three_d_lex.py and the shared clean-up in signsources/cleanup.py (re-exported here).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from signsources import DEFAULT_ORDER, ThreeDLex
from signsources.base import ASSETS, bml  # noqa: F401
from signsources.cleanup import (  # noqa: F401
    _swap_sides,
    despike_fingers,
    dominant_side,
    max_finger_step,
    mirror,
    trim_snaps,
)
from signsources.library import build
from signsources.three_d_lex import glb_to_pose, gloss_of  # noqa: F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", type=Path, default=ASSETS / "3d-lex/ASL_ANIM_GLB.zip")
    ap.add_argument("--library", type=Path, default=ASSETS / "library")
    ap.add_argument("--prefer", choices=("studio-galt", "3d-lex"), default="studio-galt")
    ap.add_argument("--dominant", choices=("right", "left", "as-recorded"), default="right")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    order = list(DEFAULT_ORDER)
    if args.prefer == "3d-lex":
        order.remove("3d-lex")
        order.insert(0, "3d-lex")
    src = ThreeDLex(args.glb, args.limit, None if args.dominant == "as-recorded" else args.dominant)
    build([src], args.library, order)


if __name__ == "__main__":
    sys.exit(main())
