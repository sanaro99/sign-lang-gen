# SPDX-License-Identifier: MIT
"""The SignIR client, against a stand-in worker process."""
import sys
from pathlib import Path

import pytest

from voice import signir_client
from voice.signir_client import SignIRClient

WORKER = '''
import json, sys
print(json.dumps({ready}), flush=True)
for line in sys.stdin:
    r = json.loads(line)
    print(json.dumps({{"id": r["id"], "checks": {{"negation": {{"status": "MISSING", "confidence": "high"}}}}}}), flush=True)
'''


@pytest.mark.parametrize("ready, version", [('{"ready": True, "scorer": "v1"}', "v1"), ('{"ready": True, "scorer": None}', None),
                                            ('{"ready": True}', None)])
def test_the_check_says_which_scorer_made_it(tmp_path, monkeypatch, ready, version):
    worker = tmp_path / "worker.py"
    worker.write_text(WORKER.format(ready=ready), encoding="utf-8")
    monkeypatch.setattr(signir_client, "WORKER", worker)
    client = SignIRClient(python=Path(sys.executable))
    try:
        out = client.check("I do not like it.", "IX-1p LIKE")
    finally:
        client.close()
    assert out["status"] == "ok" and out["checks"]["negation"]["status"] == "MISSING"
    assert out["scorer"] == version == client.scorer
