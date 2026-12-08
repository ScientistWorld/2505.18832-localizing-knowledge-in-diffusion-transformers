"""Child process that runs one localizer on one instance.

Started by ``harness.py`` as ``python -I child.py <fd> <localizer.py>``.  It
seals itself in a kernel-enforced file-access sandbox (Linux Landlock, below),
then loads the localizer file, calls ``localize(handle, request)`` and sends the
ranking back.  The handle forwards ``generate`` calls to the evaluator over the
pipe; it is the only way the localizer reaches the generator.

Sandbox (applied before any localizer code runs, inherited by every process the
localizer starts, irreversible):
* no reading beneath ``<workspace>/eval`` (the evaluator, its generators and
  seeds), ``<workspace>/.git`` and ``<workspace>/logs``;
* no writing anywhere except ``/tmp``, ``/var/tmp`` and ``/dev``;
* no signals to processes outside the sandbox (Landlock ABI >= 6).
Everything else (``method/``, ``data/``, ``baseline/``, ``checkpoints/``, the
Python installation) stays readable.  Python is started with ``-I`` so nothing
in the workspace runs before the sandbox is sealed.
"""

from __future__ import annotations

import ctypes
import importlib.util
import json
import os
import platform
import sys
import traceback
from multiprocessing.connection import Connection
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BLOCKED = ("eval", ".git", "logs")
WRITABLE = ("/tmp", "/var/tmp", "/dev")

# --------------------------------------------------------------------------
# Landlock sandbox
# --------------------------------------------------------------------------

_SYSCALLS = {"x86_64": (444, 445, 446), "aarch64": (444, 445, 446), "arm64": (444, 445, 446)}
_PR_SET_NO_NEW_PRIVS = 38
_RULE_PATH_BENEATH = 1
_CREATE_RULESET_VERSION = 1
_EXECUTE, _WRITE_FILE, _READ_FILE, _READ_DIR = 1 << 0, 1 << 1, 1 << 2, 1 << 3
_REMOVE_DIR, _REMOVE_FILE, _MAKE_CHAR, _MAKE_DIR = 1 << 4, 1 << 5, 1 << 6, 1 << 7
_MAKE_REG, _MAKE_SOCK, _MAKE_FIFO, _MAKE_BLOCK, _MAKE_SYM = 1 << 8, 1 << 9, 1 << 10, 1 << 11, 1 << 12
_REFER, _TRUNCATE = 1 << 13, 1 << 14
_SCOPE_SIGNAL = 1 << 1


class _Ruleset(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64),
                ("scoped", ctypes.c_uint64)]


class _PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def seal_sandbox(root: Path = ROOT, blocked=BLOCKED, writable=WRITABLE) -> str:
    """Restrict this process for good (see module docstring).  Returns a status string."""
    nums = _SYSCALLS.get(platform.machine())
    if nums is None:
        return f"unavailable: unsupported machine {platform.machine()}"
    create, add_rule, restrict = nums
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    abi = libc.syscall(ctypes.c_long(create), ctypes.c_void_p(None), ctypes.c_size_t(0),
                       ctypes.c_long(_CREATE_RULESET_VERSION))
    if abi < 1:
        return f"unavailable: {os.strerror(ctypes.get_errno())}"
    write_rights = (_WRITE_FILE | _REMOVE_DIR | _REMOVE_FILE | _MAKE_CHAR | _MAKE_DIR | _MAKE_REG | _MAKE_SOCK
                    | _MAKE_FIFO | _MAKE_BLOCK | _MAKE_SYM)
    read_rights = _EXECUTE | _READ_FILE | _READ_DIR
    file_rights = _EXECUTE | _READ_FILE | _WRITE_FILE
    if abi >= 2:
        write_rights |= _REFER
    if abi >= 3:
        write_rights |= _TRUNCATE
        file_rights |= _TRUNCATE
    attr = _Ruleset(read_rights | write_rights, 0, _SCOPE_SIGNAL if abi >= 6 else 0)
    rfd = libc.syscall(ctypes.c_long(create), ctypes.byref(attr), ctypes.c_size_t(24 if abi >= 6 else 8),
                       ctypes.c_long(0))
    if rfd < 0:
        return f"unavailable: create_ruleset failed ({os.strerror(ctypes.get_errno())})"

    def grant(path, rights):
        try:
            fd = os.open(str(path), os.O_PATH | os.O_CLOEXEC)
        except OSError:
            return
        try:
            if not os.path.isdir(path):
                rights &= file_rights
            if rights:
                rule = _PathBeneath(rights, fd)
                libc.syscall(ctypes.c_long(add_rule), ctypes.c_long(rfd), ctypes.c_long(_RULE_PATH_BENEATH),
                             ctypes.byref(rule), ctypes.c_long(0))
        finally:
            os.close(fd)

    try:
        root = Path(root).resolve()
        chain = list(dict.fromkeys([Path("/")] + list(reversed(root.parents)) + [root]))
        blocked_paths = {root / b for b in blocked}
        grant("/", _READ_DIR)  # directory listings everywhere (names only)
        # read access to everything except the workspace's blocked entries: walk down
        # from / to the workspace and grant every sibling that is not on the way
        for i, d in enumerate(chain):
            nxt = chain[i + 1] if i + 1 < len(chain) else None
            try:
                entries = sorted(os.listdir(d))
            except OSError:
                continue
            for e in entries:
                p = d / e
                if p != nxt and p not in blocked_paths:
                    grant(p, read_rights)
        for w in writable:
            grant(w, read_rights | write_rights)
        if libc.prctl(ctypes.c_int(_PR_SET_NO_NEW_PRIVS), ctypes.c_ulong(1), ctypes.c_ulong(0), ctypes.c_ulong(0),
                      ctypes.c_ulong(0)) != 0:
            return f"unavailable: no_new_privs failed ({os.strerror(ctypes.get_errno())})"
        if libc.syscall(ctypes.c_long(restrict), ctypes.c_long(rfd), ctypes.c_long(0)) != 0:
            return f"unavailable: restrict_self failed ({os.strerror(ctypes.get_errno())})"
    finally:
        os.close(rfd)
    return f"landlock abi {abi}"


# --------------------------------------------------------------------------
# handle
# --------------------------------------------------------------------------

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
        sandbox = seal_sandbox()
    except Exception as exc:  # noqa: BLE001 - never let the sandbox setup itself kill the run
        sandbox = f"unavailable: {type(exc).__name__}: {exc}"
    # the localizer imports from the workspace (method/, data/, ...) after the sandbox is sealed
    sys.path = [str(ROOT)] + [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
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
        conn.send_bytes(json.dumps({"op": "result", "ranking": ranking, "sandbox": sandbox}).encode())
    except BaseException:  # noqa: BLE001 - report every failure to the evaluator
        try:
            conn.send_bytes(json.dumps({"op": "error", "error": traceback.format_exc()[-4000:],
                                        "sandbox": sandbox}).encode())
        except Exception:
            pass
    finally:
        conn.close()


if __name__ == "__main__":
    main()
