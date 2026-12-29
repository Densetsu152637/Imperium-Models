"""Import App's protocol data from a Git archive without extracting arbitrary paths."""

import json
import re
import sys
import tarfile
from pathlib import Path

SCHEMAS = "crates/imperium-protocol/schemas"
VENDOR = Path("models/emperor/src/emperor/eval/vendor/imperium")
MAX_FILE_SIZE = 1024 * 1024
MAX_FILES = 512
ALLOWED_PATH = re.compile(r"(tools/[a-z][a-z0-9_]*\.json|prompts/[a-z][a-z0-9_-]*\.md)")


def _read_snapshot(archive: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    with tarfile.open(archive, "r:") as source:
        for member in source:
            name = member.name
            if name in {"tools", "prompts"} and member.isdir():
                continue
            if not ALLOWED_PATH.fullmatch(name) or not member.isfile() or name in files:
                raise ValueError("unexpected path, link or duplicate in App contract")
            if not 0 < member.size <= MAX_FILE_SIZE or len(files) >= MAX_FILES:
                raise ValueError("App contract exceeds import limits or contains an empty file")
            stream = source.extractfile(member)
            if stream is None:
                raise ValueError("missing archive data")
            with stream:
                files[name] = stream.read()
    return files


def _validate(files: dict[str, bytes]) -> None:
    for data in files.values():
        if not data.decode("utf-8").strip() or b"\x00" in data:
            raise ValueError("expected nonempty UTF-8 text")
    if "tools/index.json" not in files or "prompts/emperor-root.md" not in files:
        raise ValueError("missing tool index or root prompt")
    entries = json.loads(files["tools/index.json"])["tools"]
    names = {entry["name"] for entry in entries}
    if not names or len(names) != len(entries) or "index" in names:
        raise ValueError("empty or ambiguous tool index")
    definitions = {path for path in files if path.startswith("tools/")}
    if definitions != {"tools/index.json", *(f"tools/{name}.json" for name in names)}:
        raise ValueError("tool index and definitions disagree")
    for name in names:
        schema = json.loads(files[f"tools/{name}.json"])
        if schema["name"] != name or not isinstance(schema["parameters"], dict):
            raise ValueError("invalid tool definition")


def refresh(archive: Path, revision: str, vendor: Path) -> bool:
    """Validate and replace changed data, retaining SOURCE on identical exports."""
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("expected a full App commit")
    files = _read_snapshot(archive)
    _validate(files)
    previous = {
        str(path.relative_to(vendor).as_posix()): path.read_bytes()
        for directory in ("tools", "prompts")
        for path in (vendor / directory).iterdir()
    }
    if files == previous:
        return False
    if any(not ALLOWED_PATH.fullmatch(name) for name in previous):
        raise ValueError("unexpected local contract file")
    for name in previous.keys() - files.keys():
        (vendor / name).unlink()
    for name, data in files.items():
        (vendor / name).write_bytes(data)
    (vendor / "SOURCE").write_text(
        "repository: https://github.com/Densetsu152637/Imperium-App\n"
        f"branch: experimental\ncommit: {revision}\n"
        f"paths: {SCHEMAS}/tools, {SCHEMAS}/prompts\n",
        encoding="utf-8",
    )
    return True


if __name__ == "__main__":
    if refresh(Path(sys.argv[1]), sys.argv[2], VENDOR):
        print("Updated Emperor contract for review")
