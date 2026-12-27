"""Load the Research inputs that N-RESEARCH pinned, refusing anything else.

The files under `pinned/` are byte copies from Imperium-Research. `evidence-v1.json`
pins each file by SHA-256, and this module pins that manifest, so an edited, stale or
substituted input stops the load.
"""

import hashlib
import json
import sys
from pathlib import Path

PINNED = Path(__file__).resolve().parent / "pinned"
RESEARCH_REVISION = "614a29db9629c95274d48012cf853e4a5ad26362"
EVIDENCE_PATH = "scripts/princeps/protocol/evidence-v1.json"
EVIDENCE_SHA256 = "2c1eb5f0700c927285e5f07b50e779c27c8246e31fb11385fb1abebc9626d418"
CONSISTENCY_VERSION = "princeps-consistency/1"
CONSISTENCY_MANIFEST = "scripts/princeps/consistency/manifest.json"
SCORECARD = "scripts/princeps/scorecard/"


class PinError(ValueError):
    """A pinned Research input is missing, stale or substituted."""


def sha256(data: bytes) -> str:
    """Hash bytes after normalizing line endings to LF."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")).hexdigest()


def _read(root: Path, name: str) -> bytes:
    try:
        return (root / name).read_bytes()
    except OSError as error:
        raise PinError(f"pinned input is missing: {name}") from error


def pinned_digests(root: Path = PINNED) -> dict[str, str]:
    """Return every pinned path and digest from the authenticated evidence manifest."""
    data = _read(root, EVIDENCE_PATH)
    if sha256(data) != EVIDENCE_SHA256:
        raise PinError("the evidence manifest is not the one N-RESEARCH accepted")
    return {path: pin for group in json.loads(data)["files"].values() for path, pin in group.items()}


def verified(name: str, root: Path = PINNED) -> bytes:
    """Read one pinned file, rejecting substituted bytes."""
    pins = pinned_digests(root)
    data = _read(root, name)
    if pins.get(name) != sha256(data):
        raise PinError(f"substituted or unpinned input: {name}")
    return data


def consistency(root: Path = PINNED) -> tuple[dict, dict, str]:
    """Return the examples, expected hand counts and the pinned combined digest."""
    manifest = json.loads(verified(CONSISTENCY_MANIFEST, root))
    combined = hashlib.sha256()
    records = {}
    for name in manifest["paths"]:
        data = verified(name, root)
        text = data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        combined.update(name.encode() + b"\0" + text.encode() + b"\0")
        if name.endswith(".json"):
            records[Path(name).stem] = json.loads(data)
    versions = {record.get("version") for record in (manifest, *records.values())}
    if versions != {CONSISTENCY_VERSION}:
        raise PinError("stale consistency version")
    if combined.hexdigest() != manifest["sha256"]:
        raise PinError("stale consistency digest")
    return records["examples"], records["expected"], manifest["sha256"]


def scorecard_path(root: Path = PINNED) -> str:
    """Verify every pinned scorecard source and make the scorer importable."""
    for name in pinned_digests(root):
        if name.startswith(SCORECARD):
            verified(name, root)
    folder = str(root / SCORECARD)
    if folder not in sys.path:
        sys.path.append(folder)
    return folder
