"""Build Bruce's motion library from the sign sources (signsources/).

    python tools/build_sign_library.py                          # every source whose data is on this machine
    python tools/build_sign_library.py --only wlasl             # rebuild one source, keep the others' clips
    python tools/build_sign_library.py --order described,3d-lex,studio-galt,studio-galt-raw,wlasl   # which source plays first
    python tools/build_sign_library.py --list                   # show sources, kinds and licences

Source data stays in pipeline/motion-assets/ (gitignored):
  studio-galt  motion-assets/studio-galt/SLMA-2026-12-01-json.zip   (+ --studio-galt-extra folder of FBX-converted takes)
  3d-lex       motion-assets/3d-lex/ASL_ANIM_GLB.zip
  studio-galt-raw  motion-assets/studio-galt-raw/json/*.json (+ picks.json), made by tools/fetch_studio_galt_raw.py
  wlasl        motion-assets/wlasl/words/*.mp4 (+ word_manifest.json); landmarks cached in motion-assets/wlasl/landmarks/
               needs mediapipe + opencv-python and motion-assets/models/holistic_landmarker.task
  described    signsources/descriptions.yaml plus the clips above, so it is always built last
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from signsources import (
    DEFAULT_ORDER,
    REGISTRY,
    Described,
    StudioGalt,
    StudioGaltRaw,
    ThreeDLex,
    Wlasl,
)
from signsources.base import ASSETS
from signsources.library import build


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ASSETS / "library")
    ap.add_argument("--only", default="", help="comma-separated source ids to (re)build; others are kept")
    ap.add_argument("--order", default=",".join(DEFAULT_ORDER), help="source ids, best first")
    ap.add_argument("--fresh", action="store_true", help="start an empty library instead of keeping other clips")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--studio-galt-pack", type=Path, default=None)
    ap.add_argument("--studio-galt-extra", type=Path, default=None)
    ap.add_argument("--3d-lex-glb", dest="lex_glb", type=Path, default=None)
    ap.add_argument("--raw-json", type=Path, default=None, help="folder of converted Studio Galt raw takes")
    ap.add_argument("--wlasl-words", type=Path, default=None)
    ap.add_argument("--model", type=Path, default=None, help="MediaPipe holistic_landmarker.task for video sources")
    ap.add_argument("--jobs", type=int, default=4, help="parallel video readers")
    ap.add_argument("--limit", type=int, default=0, help="first N takes per source (for a quick test)")
    args = ap.parse_args()

    made = {
        "described": lambda: Described(args.out),
        "studio-galt": lambda: StudioGalt(**({"pack": args.studio_galt_pack} if args.studio_galt_pack else {}),
                                          extra=args.studio_galt_extra, limit=args.limit),
        "3d-lex": lambda: ThreeDLex(**({"glb": args.lex_glb} if args.lex_glb else {}), limit=args.limit),
        "studio-galt-raw": lambda: StudioGaltRaw(**({"folder": args.raw_json} if args.raw_json else {}),
                                                 limit=args.limit),
        "wlasl": lambda: Wlasl(**({"words": args.wlasl_words} if args.wlasl_words else {}),
                               **({"model": args.model} if args.model else {}), jobs=args.jobs,
                               limit=args.limit),
    }
    order = [s for s in args.order.split(",") if s]
    if args.list:
        for sid in order:
            s = made[sid]()
            print(f"{sid:12} {s.kind:6} {'found' if s.available() else 'missing':8} {s.licence}")
        return 0
    wanted = [s for s in (args.only.split(",") if args.only else order) if s]
    unknown = [s for s in wanted if s not in REGISTRY]
    if unknown:
        ap.error(f"unknown source(s): {unknown}; known: {list(REGISTRY)}")
    sources = []
    for sid in wanted:
        if sid == "described":                               # needs the other clips first, see below
            continue
        s = made[sid]()
        if s.available():
            sources.append(s)
        elif args.only:
            ap.error(f"{sid}: data not found on this machine")
        else:
            print(f"{sid}: data not found, skipped")
    index = None
    if sources or args.fresh:
        index = build(sources, args.out, order, keep_others=not args.fresh)
    if "described" in wanted and made["described"]().available():
        index = build([made["described"]()], args.out, order)
    if index is None:
        ap.error("described: there is no library to take recordings from")
    print(f"library: {len(index['clips'])} clips, {len(index['glosses'])} glosses")
    for d in index["sources"]:
        print(f"  {d['id']:12} {d.get('clips', '?'):>5} clips  {d['licence']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
