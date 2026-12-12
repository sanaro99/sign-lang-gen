"""Print what the motion handoffs in a saved plans file ask Bruce to do (Phase 4 demo check).

    python tools/motion_summary.py ../motion-assets/demo/delivery.plans.json [more.json ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def summary(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    print(f"== {path.name}")
    for p in data["plans"]:
        m, d = p.get("motion"), p.get("delivery", {})
        if not m:
            print(f"  {p['utteranceId']}: {p['outcome']} (no motion)")
            continue
        size = len(json.dumps(m))
        print(f"  {p['utteranceId']} speaker={m['speaker']['id']}->{m['speaker']['referent']} addressee={m['speaker']['addressee']} "
              f"voice={d.get('voiceLevel')} rate=x{d.get('rateRatio')} emph={d.get('emphasised')} "
              f"english={p.get('english')!r} gloss={m['gloss']!r} signir={(m.get('signir') or {}).get('status')} "
              f"coverage={m['coverage']} {size / 1024:.0f} kB")
        for s in m["signs"]:
            dirn = s.get("direction")
            print(f"     {s['raw']:10s} {s['kind']:11s} {s.get('clip') or ','.join(s.get('letters') or []) or s.get('procedural') or '':10s} "
                  f"t={s['startMs']:6.0f} dur={s['durationMs']:5.0f} hold={s['holdMs']:4.0f} size={s['size']:.2f} "
                  f"tension={s['tension']:.2f} space={s['space']} aim={s['aimYawDeg']}"
                  + (f" dir={dirn['agent']}->{dirn['recipient']} {dirn['form']} ({','.join(dirn['basis'])})" if dirn else ""))
        if m["ambiguous"]:
            print(f"     ambiguous: {m['ambiguous']}")
        if m["unsupported"]:
            print(f"     unsupported: {m['unsupported']}")
        print(f"     referents: {[(r['id'], r['label'], r['locus']['yawDeg']) for r in m['referents']]}  grammar: {[g['type'] for g in m['grammar']]}")


if __name__ == "__main__":
    for a in sys.argv[1:]:
        summary(Path(a))
