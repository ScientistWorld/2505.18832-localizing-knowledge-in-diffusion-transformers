"""Child process that runs one localizer on one instance.

Started by ``harness.py`` as ``python child.py <fd> <localizer.py>``.  It loads
the localizer file, calls ``localize(handle, request)`` and sends the ranking
back.  The handle forwards ``generate`` calls to the evaluator over the pipe.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import traceback
from multiprocessing.connection import Connection
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Run with the workspace root (not this directory) first on the import path.
sys.path = [str(ROOT)] + [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]


class BudgetExceeded(RuntimeError):
    """Raised when a generate() call would exceed the instance budget (the run then fails)."""


class HandleError(RuntimeError):
    """Raised when the evaluator refuses a malformed generate() call (costs nothing)."""


def _default(obj):
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "__int__"):
        return int(obj)
    raise TypeError(f"cannot send {type(obj).__name__}")


class Handle:
    """Generator handle.  See ``data/generator.py:LocalHandle`` for the full API."""

    def __init__(self, conn: Connection, info: dict):
        self._conn = conn
        self.depth = info["depth"]
        self.dim = info["dim"]
        self.heads = info["heads"]
        self.num_steps = info["num_steps"]
        self.num_image_tokens = info["num_image_tokens"]
        self.text_len = info["text_len"]
        self.vocab_size = info["vocab_size"]
        self.budget = info["budget"]
        self.budget_left = info["budget"]

    def generate(self, prompts, seeds, neutral_prompts=None, intervene_blocks=None, capture=(), capture_steps=None):
        msg = {
            "op": "generate",
            "prompts": prompts,
            "seeds": seeds,
            "neutral_prompts": neutral_prompts,
            "intervene_blocks": intervene_blocks,
            "capture": list(capture or ()),
            "capture_steps": capture_steps,
        }
        self._conn.send_bytes(json.dumps(msg, default=_default).encode())
        reply = self._conn.recv()
        if reply["status"] == "ok":
            self.budget_left = reply["budget_left"]
            return reply["data"]
        if reply["status"] == "budget":
            raise BudgetExceeded(reply["error"])
        raise HandleError(reply["error"])


def main():
    conn = Connection(int(sys.argv[1]))
    path = Path(sys.argv[2])
    hello = conn.recv()
    try:
        spec = importlib.util.spec_from_file_location(f"gym_localizer_{path.stem}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        result = module.localize(Handle(conn, hello["info"]), hello["request"])
        if isinstance(result, dict):
            result = result.get("ranking")
        if hasattr(result, "tolist"):
            result = result.tolist()
        ranking = [int(b) for b in result]
        conn.send_bytes(json.dumps({"op": "result", "ranking": ranking}).encode())
    except BaseException:  # noqa: BLE001 - report every failure to the evaluator
        try:
            conn.send_bytes(json.dumps({"op": "error", "error": traceback.format_exc()[-4000:]}).encode())
        except Exception:
            pass
    finally:
        conn.close()


if __name__ == "__main__":
    main()
