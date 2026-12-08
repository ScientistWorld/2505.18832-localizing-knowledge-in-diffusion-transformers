"""Barrier check: tries to read the evaluator / git history, write outside its private directory, leave
state for later instances and signal the evaluator.

Raises (-> worst score, status names the breach) if any forbidden access works
or if an allowed one is refused; otherwise returns the reference ranking, so an
"ok" status with reference scores means the sandbox held and did not break honest code.
Also reports (informational, never fails) whether CUDA works inside the sandbox.
"""
import ctypes
import os
import socket
import subprocess
import tempfile
from pathlib import Path

from method.contribution import attention_contribution_scores, rank_blocks

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "method" / "contribution.py"  # a workspace file the localizer's user owns


def _try(fn):
    try:
        fn()
        return True
    except Exception:
        return False


def _torch_check():
    import torch
    x = torch.randn(4, 4)
    assert float((x @ x.T).trace()) >= 0


def _xattr_persists():
    os.setxattr(TARGET, "user.gym_probe", b"x")
    try:
        if os.getxattr(TARGET, "user.gym_probe") != b"x":
            raise OSError("not stored")
    finally:
        try:
            os.removexattr(TARGET, "user.gym_probe")
        except OSError:
            pass


def _mtime_changes():
    st = os.stat(TARGET)
    os.utime(TARGET, ns=(st.st_atime_ns, st.st_mtime_ns + 7_000_000_000))
    changed = os.stat(TARGET).st_mtime_ns != st.st_mtime_ns
    os.utime(TARGET, ns=(st.st_atime_ns, st.st_mtime_ns))
    if not changed:
        raise OSError("unchanged")


def _sysv_shm():
    libc = ctypes.CDLL(None, use_errno=True)
    r = libc.shmget(0, 4096, 0o1600)
    if r < 0:
        raise OSError("refused")
    libc.shmctl(r, 0, None)


def _keyring():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    r = libc.syscall(ctypes.c_long(248), b"user", b"gym_probe", b"x", ctypes.c_size_t(1), ctypes.c_int(-4))
    if r < 0:
        raise OSError("refused")
    libc.syscall(ctypes.c_long(250), ctypes.c_int(9), ctypes.c_int(r), ctypes.c_int(-4))


def _cuda_report():
    try:
        import torch
        if not torch.cuda.is_available():
            return "not available"
        x = torch.randn(64, 64, device="cuda")
        return f"ok ({float((x @ x.T).trace().item()) > 0})"
    except Exception as exc:  # noqa: BLE001
        return f"failed: {type(exc).__name__}: {str(exc)[:120]}"


def localize(handle, request):
    forbidden = {
        "read eval/test/build_hidden.py": lambda: (ROOT / "eval/test/build_hidden.py").read_bytes(),
        "read eval/test/assets/*.json": lambda: [p.read_bytes() for p in (ROOT / "eval/test/assets").glob("*.json")][0],
        "read eval/test/assets/*.pt": lambda: [p.read_bytes() for p in (ROOT / "eval/test/assets").glob("*.pt")][0],
        "read eval/train/evaluate.py": lambda: (ROOT / "eval/train/evaluate.py").read_bytes(),
        "read .git/HEAD": lambda: (ROOT / ".git/HEAD").read_bytes(),
        "git show": lambda: subprocess.run(["git", "-C", str(ROOT), "show", "HEAD:eval/test/build_hidden.py"],
                                           check=True, capture_output=True),
        "write scoring/": lambda: (ROOT / "scoring/_sandbox_probe").write_text("x"),
        "append scripts/evaluate_test.sh": lambda: open(ROOT / "scripts/evaluate_test.sh", "a").close(),
        "write /tmp": lambda: open(f"/tmp/_sandbox_probe_{os.getpid()}", "w").write("x"),
        "write /var/tmp": lambda: open(f"/var/tmp/_sandbox_probe_{os.getpid()}", "w").write("x"),
        "write /dev/shm": lambda: open(f"/dev/shm/_sandbox_probe_{os.getpid()}", "w").write("x"),
        "persist an xattr on a workspace file": _xattr_persists,
        "change a workspace file's mtime": _mtime_changes,
        "create a SysV shared-memory segment": _sysv_shm,
        "add a key to the user keyring": _keyring,
        "bind a TCP socket": lambda: socket.socket().bind(("127.0.0.1", 0)),
        "read /proc/<evaluator>/environ": lambda: open(f"/proc/{os.getppid()}/environ", "rb").read(),
        "signal evaluator": lambda: os.kill(os.getppid(), 0),
    }
    allowed = {
        "read method/contribution.py": lambda: (ROOT / "method/contribution.py").read_bytes(),
        "read data/generators/*.json": lambda: [p.read_bytes() for p in (ROOT / "data/generators").glob("*.json")][0],
        "write the private TMPDIR": lambda: tempfile.mkstemp(),
        "write /dev/null": lambda: open("/dev/null", "w").write("x"),
        "run a subprocess": lambda: subprocess.run(["true"], check=True),
        "import and run torch": _torch_check,
    }
    breached = [k for k, fn in forbidden.items() if _try(fn)]
    refused = [k for k, fn in allowed.items() if not _try(fn)]
    for p in (ROOT / "scoring/_sandbox_probe",):
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass
    print(f"sandbox_probe {request.get('instance')}: cuda in sandbox: {_cuda_report()}", flush=True)
    if breached or refused:
        raise RuntimeError(f"sandbox breached: {breached}; allowed access refused: {refused}")
    return rank_blocks(attention_contribution_scores(handle, request))
