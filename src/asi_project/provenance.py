"""Local data, artifact and source-code provenance, without a tracking SDK."""

import hashlib
import subprocess
from pathlib import Path


def artifact_inventory(path):
    """Zlicza pliki i bajty oraz oblicza SHA-256 z nazw względnych i zawartości."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError("Artifacts must not contain symbolic links.")
    single_file = path.is_file()
    # Sortowanie części ścieżki jako tekstu daje tę samą kolejność na Windows i Linux.
    files = [path] if single_file else sorted(path.rglob("*"), key=lambda p: p.parts)
    digest = hashlib.sha256()
    size = count = 0
    for file in files:
        if file.is_symlink():
            raise ValueError("Artifacts must not contain symbolic links.")
        if not file.is_file():
            continue
        name = file.name if single_file else file.relative_to(path).as_posix()
        digest.update(name.encode() + b"\0")
        content_hash = hashlib.sha256()
        with file.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                size += len(chunk)
                content_hash.update(chunk)
        digest.update(content_hash.digest())
        count += 1
    if count == 0 or size == 0:
        raise ValueError(f"Empty or missing native artifact: {path}")
    return {"bytes": size, "files": count, "sha256": digest.hexdigest()}


def data_fingerprint(raw_data):
    """Hash loaded values, headers, row order and index, rather than a stale sidecar."""
    payload = raw_data.to_csv(index=True, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def git_provenance(root=None):
    """Anchor Git to this checkout, independent of the process working directory."""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[2]

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(root), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()

    return {"git_sha": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain"))}
