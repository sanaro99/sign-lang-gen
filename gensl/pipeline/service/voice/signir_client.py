"""SignIR 2.0 facts for the planner, from a separate SignIR worker process.

SignIR's representation is kept as it is: the planner stores the English 2.0 graph next to the
gloss and reads mentions, events and roles from it (design §6a). SignIR is GPL-3.0-only, so it
runs out of process (tools/signir_worker.py, in SignIR's own environment) and this module only
exchanges JSON with it. When SignIR is not installed the planner records `status: unavailable`.
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path

WORKER = Path(__file__).resolve().parents[1] / "tools" / "signir_worker.py"
SIGNIR_SPEC = "SignIR 2.0 (docs/signir-spec.md), CPU rule reader signir.events.from_rules.english_graph"


def _signir_python() -> Path | None:
    import config
    repo = config.path("signirRepo")
    if repo is None:
        return None
    for py in (repo / ".venv" / "Scripts" / "python.exe", repo / ".venv" / "bin" / "python"):
        if py.is_file():
            return py
    return None


class SignIRClient:
    def __init__(self, python: Path | None = None, timeout_s: float = 8.0) -> None:
        self.python = python or _signir_python()
        self.timeout_s = timeout_s
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._next = 0
        self.scorer: str | None = None   # version of SignIR's scored check, once the worker has started
        self.failed_reason: str | None = None if self.python else "SignIR not configured (signirRepo in pipeline/config.json)"

    @property
    def available(self) -> bool:
        return self.python is not None and self.failed_reason is None

    def _start(self) -> None:
        # cwd = the SignIR checkout, so its package imports even when not installed into its venv.
        self._proc = subprocess.Popen([str(self.python), str(WORKER)], cwd=str(self.python.parents[2]),
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        line = self._readline(60.0)
        ready = json.loads(line) if line else {}
        if not ready.get("ready"):
            raise RuntimeError("SignIR worker did not start")
        self.scorer = ready.get("scorer")

    def _readline(self, timeout: float) -> str:
        out: list[str] = []
        t = threading.Thread(target=lambda: out.append(self._proc.stdout.readline()), daemon=True)
        t.start()
        t.join(timeout)
        if not out:
            raise TimeoutError("SignIR worker timed out")
        return out[0]

    def _ask(self, request: dict) -> tuple[dict | None, float, str | None]:
        """Send one request to the worker. (reply, ms, error reason)."""
        with self._lock:
            t = time.perf_counter()
            try:
                if self._proc is None or self._proc.poll() is not None:
                    self._start()
                self._next += 1
                self._proc.stdin.write(json.dumps({"id": self._next, **request}) + "\n")
                self._proc.stdin.flush()
                reply = json.loads(self._readline(self.timeout_s))
            except Exception as exc:
                self.close()
                return None, round((time.perf_counter() - t) * 1000, 1), f"{type(exc).__name__}: {str(exc)[:160]}"
            return reply, round((time.perf_counter() - t) * 1000, 1), None

    def facts(self, english: str) -> dict:
        """{'status': 'ok', 'graph': {...}, 'ms': ...} or {'status': 'unavailable'|'error', 'reason': ...}."""
        if not self.available:
            return {"status": "unavailable", "reason": self.failed_reason, "spec": SIGNIR_SPEC}
        reply, ms, err = self._ask({"english": english})
        if err:
            return {"status": "error", "reason": err, "spec": SIGNIR_SPEC}
        if "graph" in reply:
            return {"status": "ok", "graph": reply["graph"], "ms": ms, "spec": SIGNIR_SPEC}
        return {"status": "error", "reason": reply.get("error", "no graph"), "ms": ms, "spec": SIGNIR_SPEC}

    def check(self, english: str, gloss: str, nmm: dict | None = None) -> dict:
        """SignIR's meaning check of one English/gloss pair.

        {'status': 'ok', 'checks': {name: {status, confidence, reason, ...}}, 'ms': ...}
        or {'status': 'unavailable'|'error', 'reason': ...}."""
        if not self.available:
            return {"status": "unavailable", "reason": self.failed_reason}
        reply, ms, err = self._ask({"check": {"english": english, "gloss": gloss, "nmm": nmm}})
        if err:
            return {"status": "error", "reason": err}
        if "checks" in reply:
            return {"status": "ok", "checks": reply["checks"], "ms": ms, "scorer": self.scorer}
        return {"status": "error", "reason": reply.get("error", "no checks"), "ms": ms}

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.kill()
            except OSError:
                pass
        self._proc = None
