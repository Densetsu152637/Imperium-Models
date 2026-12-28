"""Run the four exact checker sources already authenticated by the Rust caller."""

import hashlib
import json
import sys
import types

NAMES = ("collision.py", "fingerprint.py", "provenance.py", "seal.py")

if len(sys.argv) != 2:
    sys.exit("missing independently supplied checker revision")
request = json.load(sys.stdin.buffer)
sources = request["sources"]
if set(sources) != set(NAMES):
    sys.exit("unexpected checker source inventory")
inventory = []
for filename in NAMES:
    source = sources[filename].encode().replace(b"\r\n", b"\n")
    inventory.append(f"{filename} {hashlib.sha256(source).hexdigest()}")
revision = hashlib.sha256(json.dumps(inventory, separators=(",", ":")).encode("ascii")).hexdigest()
if revision != sys.argv[1]:
    sys.exit("isolated checker source revision differs from trusted pin")

for name in ("fingerprint", "provenance", "seal", "collision"):
    filename = f"{name}.py"
    module = types.ModuleType(name)
    module.__file__ = filename
    module._PINNED_SOURCE = sources[filename]
    sys.modules[name] = module
    if name == "collision":
        module._PINNED_SOURCES = sources
    exec(compile(sources[filename], filename, "exec"), module.__dict__)
sys.modules["collision"].main(request["payload"])
