# SPDX-License-Identifier: GPL-3.0-only
"""SignIR fact reader worker, run with SignIR's own Python environment.

SignIR (D:\\gitgit\\signir, GPL-3.0-only) is used unchanged, in a separate process: this file
imports it and is therefore under GPL-3.0-only like SignIR. The Sign Lang Gen service talks to
it over stdin/stdout JSON lines and never imports SignIR itself.

Input lines:
  {"id": 1, "english": "I will bring you the book."}
      -> {"id": 1, "graph": {...SignIR 2.0 English graph...}}
  {"id": 2, "check": {"english": "...", "gloss": "...", "nmm": {...} or null}}
      -> {"id": 2, "checks": {"entities": {...}, "action": {...}, "negation": {...}, "numbers": {...}, "roles": {...}}}
Errors: {"id": ..., "error": "..."}

The check is SignIR's scored one when its model folder is installed (private/scorer in the SignIR
checkout, or SIGNIR_SCORER), else SignIR's rules alone. The ready line names the model, or null.
"""
import json
import sys

from signir.compare import check_pair
from signir.events.from_rules import english_graph

try:
    from signir import scorer
except ImportError:                # a SignIR checkout from before the scored check
    scorer = None
model = scorer.load() if scorer else None
check = model.check_pair if model else check_pair

english_graph("Warm up.")          # load the English model before the first real request
print(json.dumps({"ready": True, "scorer": model.version if model else None}), flush=True)
for line in sys.stdin:
    try:
        req = json.loads(line)
        if "check" in req:
            c = req["check"]
            checks = check(str(c["english"])[:2000], str(c["gloss"])[:2000], gloss_nmm=c.get("nmm"))["checks"]
            keep = ("status", "confidence", "reason", "english_value", "gloss_value")
            out = {"id": req.get("id"), "checks": {k: {f: v.get(f) for f in keep} for k, v in checks.items()}}
        else:
            graph = english_graph(str(req["english"])[:2000]).model_dump(mode="json", exclude_defaults=True)
            out = {"id": req.get("id"), "graph": graph}
    except Exception as exc:       # report and keep serving
        out = {"id": None, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    print(json.dumps(out), flush=True)
