# SPDX-License-Identifier: GPL-3.0-only
"""SignIR fact reader worker, run with SignIR's own Python environment.

SignIR (D:\\gitgit\\signir, GPL-3.0-only) is used unchanged, in a separate process: this file
imports it and is therefore under GPL-3.0-only like SignIR. The Sign Lang Gen service talks to
it over stdin/stdout JSON lines and never imports SignIR itself.

Input line:  {"id": 1, "english": "I will bring you the book."}
Output line: {"id": 1, "graph": {...SignIR 2.0 English graph...}} or {"id": 1, "error": "..."}
"""
import json
import sys

from signir.events.from_rules import english_graph

english_graph("Warm up.")          # load the English model before the first real request
print(json.dumps({"ready": True}), flush=True)
for line in sys.stdin:
    try:
        req = json.loads(line)
        graph = english_graph(str(req["english"])[:2000]).model_dump(mode="json", exclude_defaults=True)
        out = {"id": req.get("id"), "graph": graph}
    except Exception as exc:       # report and keep serving
        out = {"id": None, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    print(json.dumps(out), flush=True)
