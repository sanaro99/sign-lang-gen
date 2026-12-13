"""Download and convert the Studio Galt raw mocap takes Bruce needs (signsources/studio_galt_raw.py).

    python tools/fetch_studio_galt_raw.py                       # words now played from video, plus picks.json
    python tools/fetch_studio_galt_raw.py --gloss DEAF,LOOK     # just these
    python tools/fetch_studio_galt_raw.py --all                 # every plain cut (about 13,000 files, ~11 GB)
    python tools/fetch_studio_galt_raw.py --list                # what would be fetched, nothing downloaded

What it fetches (any combination):
  * every gloss whose best clip in the library index comes from a source that is not for commercial use
    (WLASL video today) or from video at all (--replace, default "wlasl"),
  * every take named in motion-assets/studio-galt-raw/picks.json (glosses picked by hand or by word frequency),
  * --gloss / --wanted FILE (one gloss per line).

How: a blobless git clone of the archive (file list only, ~10 MB) in motion-assets/studio-galt-raw/archive,
then a sparse checkout of just the wanted .fbx files, then tools/fbx_to_pose_json.mjs (needs node and three,
`npm ci` in ../extension) at 60 fps into motion-assets/studio-galt-raw/json/. Only plain cuts are taken: the
"_frames_" re-cuts have no finger bones. Already converted files are skipped, so it can be re-run.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from signsources.base import ASSETS
from signsources.studio_galt_raw import ROOT, gloss_of, parse_cut

REPO = "https://github.com/StudioGalt/Sign-Language-Mocap-Archive.git"
TOOLS = Path(__file__).resolve().parent


def git(archive: Path, *args, **kw):
    return subprocess.run(["git", "-C", str(archive), *args], check=True, text=True, capture_output=True, **kw)


def ensure_archive(archive: Path) -> None:
    if (archive / ".git").exists():
        git(archive, "fetch", "-q", "--filter=blob:none", "origin")
        git(archive, "reset", "-q", "--soft", "FETCH_HEAD")
        return
    archive.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", REPO, str(archive)], check=True)
    git(archive, "sparse-checkout", "set", "--no-cone", "/catalog/*")
    git(archive, "checkout", "-q")


def raw_files(archive: Path) -> list[dict]:
    """Every plain raw cut: {'path', 'stem', 'name', 'gloss', 'variant', 'start'}."""
    out = []
    names = git(archive, "ls-tree", "-r", "--name-only", "HEAD", "--", "Raw Mocap").stdout.splitlines()
    for p in names:
        if not p.lower().endswith(".fbx"):
            continue
        stem = Path(p).stem
        cut = parse_cut(stem)
        if cut is None or cut["frames_cut"]:
            continue
        g, _, variant = gloss_of(cut["name"])
        out.append({"path": p, "stem": stem, "name": cut["name"], "gloss": g, "variant": variant,
                    "start": cut["start"]})
    return out


def replaced_glosses(index: Path, sources: set[str]) -> set[str]:
    """Glosses whose first clip comes from one of `sources`."""
    if not index.exists():
        return set()
    idx = json.loads(index.read_text(encoding="utf-8"))
    clips = idx["clips"]
    return {g for g, keys in idx["glosses"].items() if keys and clips[keys[0]].get("source") in sources}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--library", type=Path, default=ASSETS / "library/index.json")
    ap.add_argument("--replace", default="wlasl", help="source ids whose glosses get a raw take (comma list, '' for none)")
    ap.add_argument("--picks", type=Path, default=None, help="default: <root>/picks.json")
    ap.add_argument("--gloss", default="", help="comma-separated glosses")
    ap.add_argument("--wanted", type=Path, default=None, help="file with one gloss per line")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--max-per-gloss", type=int, default=3, help="plain cuts per gloss (best named first)")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--batch", type=int, default=200, help="files per sparse-checkout step")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    archive, out = args.root / "archive", args.root / "json"
    ensure_archive(archive)
    files = raw_files(archive)
    by_gloss: dict[str, list[dict]] = {}
    by_name: dict[str, list[dict]] = {}
    for f in files:
        by_gloss.setdefault(f["gloss"], []).append(f)
        by_name.setdefault(f["name"].lower(), []).append(f)

    want: list[dict] = []
    if args.all:
        want = files
    else:
        glosses = {g for g in args.gloss.split(",") if g}
        if args.wanted and args.wanted.exists():
            glosses |= {ln.strip().upper() for ln in args.wanted.read_text(encoding="utf-8").splitlines() if ln.strip()}
        if args.replace:
            glosses |= replaced_glosses(args.library, set(args.replace.split(",")))
        for g in sorted(glosses):
            cands = sorted(by_gloss.get(g, []), key=lambda f: (bool(f["variant"]), f["start"]))
            want += cands[:args.max_per_gloss]
        picks = args.picks or args.root / "picks.json"
        if picks.exists():
            for p in json.loads(picks.read_text(encoding="utf-8")).values():
                for name in p.get("takes", [])[:args.max_per_gloss]:
                    want += by_name.get(re.sub(r"\s+", " ", name).strip().lower(), [])
    seen, uniq = set(), []
    for f in want:
        if f["path"] not in seen:
            seen.add(f["path"])
            uniq.append(f)
    todo = [f for f in uniq if not (out / (f["stem"] + ".json")).exists()]
    print(f"raw plain cuts in the archive: {len(files)} ({len(by_gloss)} glosses); wanted {len(uniq)}, "
          f"to convert {len(todo)}")
    if args.list:
        for f in uniq:
            print(f"{f['gloss']:24} {f['path']}")
        return 0

    out.mkdir(parents=True, exist_ok=True)
    errors = []
    for i in range(0, len(todo), args.batch):
        chunk = todo[i:i + args.batch]
        git(archive, "sparse-checkout", "add", *["/" + f["path"] for f in chunk])
        for f in chunk:
            src = archive / f["path"]
            r = subprocess.run(["node", str(TOOLS / "fbx_to_pose_json.mjs"), str(src), str(out / (f["stem"] + ".json")),
                                str(args.fps)], text=True, capture_output=True, check=False)
            if r.returncode:
                errors.append({"path": f["path"], "error": (r.stderr or r.stdout).strip()[-300:]})
        print(f"converted {min(i + args.batch, len(todo))}/{len(todo)}")
    manifest = args.root / "manifest.json"
    old = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {"takes": [], "errors": []}
    known = {t["stem"] for t in old["takes"]}
    old["takes"] += [{k: f[k] for k in ("stem", "path", "name", "gloss")} for f in uniq if f["stem"] not in known]
    old["errors"] = errors
    old["archiveCommit"] = git(archive, "rev-parse", "HEAD").stdout.strip()
    old["licence"] = "CC0-1.0 (Studio Galt Sign Language Mocap Archive)"
    manifest.write_text(json.dumps(old, indent=1), encoding="utf-8")
    print(f"done: {len(todo) - len(errors)} converted, {len(errors)} failed; manifest {manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
