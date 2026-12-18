"""Bundled finite inference backend, with an explicit workspace override."""
from pathlib import Path
import hashlib
import os
import sys

if os.environ.get("QINMENG_FINITE_ROOT"):
    root = Path(os.environ["QINMENG_FINITE_ROOT"]).resolve()
    PACKAGE = root / "completion_v0_6_1"
    if not (PACKAGE / "contracts.py").is_file():
        raise ImportError(f"Finite backend missing: {PACKAGE}")
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    try:
        from completion_v0_6_1.contracts import KernelSet
        from completion_v0_6_1.belief import FiniteBelief
        from completion_v0_6_1.numerics import fingerprint, path_laws
    finally:
        sys.path.remove(str(root))
        sys.dont_write_bytecode = previous
else:
    PACKAGE = Path(__file__).resolve().parent / "_finite"
    from ._finite.contracts import KernelSet
    from ._finite.belief import FiniteBelief
    from ._finite.numerics import fingerprint, path_laws


def provenance():
    return {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(PACKAGE.glob("*.py"))}
