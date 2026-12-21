"""Check a local model snapshot against hashes given by the caller."""

import hashlib
import re
from pathlib import Path

from result import Err, Ok, Result


def file_digests(directory) -> dict[str, str]:
    """Return the SHA-256 of every file under the directory, keyed by relative path."""
    root = Path(directory)
    digests = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            digests[path.relative_to(root).as_posix()] = digest.hexdigest()
    return digests


def parse_hashes(entries) -> Result:
    """Parse ``NAME=SHA256`` arguments into a mapping."""
    expected = {}
    for entry in entries:
        name, separator, value = entry.rpartition("=")
        if not separator or not name or not re.fullmatch("[0-9a-f]{64}", value):
            return Err(f"Expected NAME=<64 hex digits>, got {entry!r}")
        if name in expected:
            return Err(f"Hash given twice for {name}")
        expected[name] = value
    if not any(name.endswith(".safetensors") for name in expected):
        return Err("At least one safetensors file hash is required")
    return Ok(expected)


def verify_identity(directory, revision, expected) -> Result:
    """Require the revision directory name and exactly the expected files and hashes."""
    path = Path(directory)
    if not path.is_dir():
        return Err("The model directory does not exist")
    path = path.resolve()
    if path.name != revision or not re.fullmatch("[0-9a-f]{40}", revision):
        return Err("Expected a local snapshot directory named by its full revision")
    try:
        actual = file_digests(path)
    except OSError as error:
        return Err(f"Cannot read the model files: {error.strerror}")
    differing = sorted(
        name for name in {*actual, *expected} if actual.get(name) != expected.get(name)
    )
    if differing:
        return Err(f"Model files missing, unexpected or changed: {', '.join(differing)}")
    return Ok(actual)
