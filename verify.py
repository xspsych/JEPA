"""Check all released files with just Python's standard library."""
import hashlib
from pathlib import Path, PurePosixPath


def main():
    root = Path(__file__).resolve().parent
    lines = (root / "SHA256SUMS").read_text("utf-8").splitlines()
    seen, bad = set(), []
    for line in lines:
        digest, name = line.split("  ", 1)
        path = PurePosixPath(name)
        if not name or path.is_absolute() or ".." in path.parts or ":" in name or "\\" in name or name in seen:
            raise SystemExit("Bad manifest entry")
        seen.add(name)
        p = root / path
        if not p.is_file() or not p.resolve().is_relative_to(root):
            bad.append(name)
            continue
        with p.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                bad.append(name)
    if bad or not seen:
        raise SystemExit(f"Missing or changed files: {bad}")
    print(f"PASS  SHA-256 verified {len(seen)} files")


if __name__ == "__main__":
    main()
