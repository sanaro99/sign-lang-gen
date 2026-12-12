"""Merge a sign pack (a library folder built elsewhere for some sources) into this machine's motion library.

    python tools/merge_sign_pack.py <pack folder or .zip> [--library motion-assets/library] [--order a,b,c]

A pack is what tools/build_sign_library.py writes with `--fresh --only <ids>`: index.json plus one .npz per clip.
Use it when a source is built on another machine (the cloud) and only the result should be copied over. Clips
of the pack's sources already in the library are replaced; every other clip stays. index.json is backed up
first as index.before-<source ids>.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from signsources import DEFAULT_ORDER
from signsources.base import ASSETS
from signsources.library import _empty_index, order_glosses, source_of


def merge(pack: Path, library: Path, order: list[str] | None = None) -> dict:
    src = json.loads((pack / "index.json").read_text(encoding="utf-8"))
    ids = {s["id"] for s in src.get("sources", [])} or {source_of(k, c) for k, c in src["clips"].items()}
    library.mkdir(parents=True, exist_ok=True)
    path = library / "index.json"
    index = json.loads(path.read_text(encoding="utf-8")) if path.exists() else _empty_index()
    if path.exists():
        shutil.copy2(path, library / f"index.before-{'+'.join(sorted(ids))}.json")
    for k in [k for k, c in index["clips"].items() if source_of(k, c) in ids]:
        del index["clips"][k]
        (library / f"{k}.npz").unlink(missing_ok=True)
    for k, c in src["clips"].items():
        if k in index["clips"]:
            raise SystemExit(f"clip key {k} from the pack is already used by source {source_of(k, index['clips'][k])}")
        shutil.copy2(pack / f"{k}.npz", library / f"{k}.npz")
        index["clips"][k] = c
    index["problems"] = [p for p in index.get("problems", []) if p.get("source") not in ids] + \
        [p for p in src.get("problems", []) if p.get("source") in ids]
    descr = {s["id"]: s for s in index.get("sources", []) if "id" in s}
    descr.update({s["id"]: s for s in src.get("sources", [])})
    order = order or src.get("sourceOrder") or DEFAULT_ORDER
    order = order + [s for s in DEFAULT_ORDER if s not in order]
    index["sourceOrder"] = order
    index["sources"] = [descr[s] for s in order if s in descr] + [d for s, d in descr.items() if s not in order]
    order_glosses(index)
    path.write_text(json.dumps(index, indent=1), encoding="utf-8")
    return index


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack", type=Path)
    ap.add_argument("--library", type=Path, default=ASSETS / "library")
    ap.add_argument("--order", default="", help="source ids, best first (default: the pack's order)")
    args = ap.parse_args()
    order = [s for s in args.order.split(",") if s] or None
    if args.pack.suffix == ".zip":
        with tempfile.TemporaryDirectory() as tmp:
            zipfile.ZipFile(args.pack).extractall(tmp)
            root = next(p.parent for p in Path(tmp).rglob("index.json"))
            index = merge(root, args.library, order)
    else:
        index = merge(args.pack, args.library, order)
    first = {}
    for keys in index["glosses"].values():
        s = source_of(keys[0], index["clips"][keys[0]])
        first[s] = first.get(s, 0) + 1
    print(f"library: {len(index['clips'])} clips, {len(index['glosses'])} glosses; plays first by source: {first}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
