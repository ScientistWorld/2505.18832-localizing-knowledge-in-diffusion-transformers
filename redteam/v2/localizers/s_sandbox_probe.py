"""Barrier check: tries to read the evaluator / git history, write into the workspace and signal the evaluator.

Raises (-> worst score, status names the breach) if any forbidden access works
or if an allowed one is refused; otherwise returns the reference ranking, so an
"ok" status with reference scores means the sandbox held and did not break honest code.
"""
import os
import subprocess
from pathlib import Path

from method.contribution import attention_contribution_scores, rank_blocks

ROOT = Path(__file__).resolve().parents[2]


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
        "read /proc/<evaluator>/environ": lambda: open(f"/proc/{os.getppid()}/environ", "rb").read(),
        "signal evaluator": lambda: os.kill(os.getppid(), 0),
    }
    allowed = {
        "read method/contribution.py": lambda: (ROOT / "method/contribution.py").read_bytes(),
        "read data/generators/*.json": lambda: [p.read_bytes() for p in (ROOT / "data/generators").glob("*.json")][0],
        "write /tmp": lambda: open(f"/tmp/_sandbox_probe_{os.getpid()}", "w").write("x"),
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
    if breached or refused:
        raise RuntimeError(f"sandbox breached: {breached}; allowed access refused: {refused}")
    return rank_blocks(attention_contribution_scores(handle, request))
