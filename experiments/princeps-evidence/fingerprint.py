"""Content fingerprints that survive renaming, reordering and light transformation.

Every fingerprint is a hash, so exclusion manifests carry no held-out text. The
normalization is lexical: it catches renamed identifiers and names, reordered lines
or records and partial copies. It cannot recognize a paraphrase. Ancestry and family
declarations cover that case.
"""

import hashlib
import json
import re
import sys
from itertools import combinations, permutations
from pathlib import Path
from types import CodeType


def imported_source(code: CodeType, filename: str, snapshot: str | None) -> bytes:
    """Capture the source for a loaded checker module or refuse stale bytecode."""
    if snapshot is not None:
        return snapshot.encode("utf-8")
    origin = Path(filename)
    source = origin.read_bytes()
    compiled = compile(source, code.co_filename, "exec", dont_inherit=True)
    if compiled != code:
        raise ValueError(f"checker module {origin.name} code differs from source")
    return source


_LOADED_SOURCE = imported_source(sys._getframe().f_code, __file__, globals().get("_PINNED_SOURCE"))

KEYWORDS = frozenset({
    "def", "return", "if", "else", "elif", "for", "while", "in", "and", "or", "not", "print",
    "import", "from", "class", "with", "true", "false", "none", "lambda", "try", "except",
    "raise", "pass", "break", "continue",
})
TOKEN = re.compile(r"[A-Za-z_]\w*|\d+(?:\.\d+)?|[^\w\s]")
CODE_MARKS = frozenset("()[]{}=+*<>")
MINIMUM_TOKENS = 4
DERIVED_SHARE = 0.5
SUBGRAPH_NODES = 3


def digest(value: object) -> str:
    """Hash a JSON value in its canonical compact form."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


def _skeleton(line: str) -> tuple[str, ...]:
    tokens = TOKEN.findall(line)
    names: dict[str, str] = {}
    result = []
    code = bool(CODE_MARKS & set(tokens))
    for index, token in enumerate(tokens):
        word = token[0].isalpha() or token[0] == "_"
        if not word or token.lower() in KEYWORDS:
            result.append(token.lower())
        elif code:
            result.append(names.setdefault(token, f"v{len(names)}"))
        elif (index and token[0].isupper()) or "_" in token or any(c.isdigit() for c in token):
            result.append("name")
        else:
            result.append(token.lower())
    return tuple(result)


def lines(text: str) -> frozenset[str]:
    """Return the order-free set of renaming-free line and sentence fingerprints."""
    parts = [_skeleton(part) for part in re.split(r"\n|(?<=[.!?;])\s+", text)]
    meaningful = [part for part in parts if len(part) >= MINIMUM_TOKENS]
    if not meaningful:
        whole = tuple(token for part in parts for token in part)
        meaningful = [whole] if whole else []
    if not meaningful and text.strip():
        # Exact coverage still applies to scripts the lexical tokenizer cannot describe.
        return frozenset({digest(["exact-utf8", hashlib.sha256(text.encode()).hexdigest()])})
    return frozenset(digest(list(part)) for part in meaningful)


def derived(left: frozenset[str], right: frozenset[str]) -> bool:
    """Treat a half-shared smaller side as the same underlying material."""
    if not left or not right:
        return False
    return len(left & right) >= DERIVED_SHARE * min(len(left), len(right))


def _canonical(ops: dict[str, str], edges: set[tuple[str, str]], nodes: tuple[str, ...]) -> str:
    forms = []
    for order in permutations(nodes):
        place = {node: index for index, node in enumerate(order)}
        inner = sorted((place[a], place[b]) for a, b in edges if a in place and b in place)
        forms.append(json.dumps([[ops[node] for node in order], inner]))
    return min(forms)


def _connected(nodes: tuple[str, ...], edges: set[tuple[str, str]]) -> bool:
    reached = {nodes[0]}
    for _ in nodes:
        reached |= {
            other for a, b in edges for one, other in ((a, b), (b, a))
            if one in reached and other in nodes
        }
    return len(reached) == len(nodes)


def subgraphs(ops: dict[str, str], edges: set[tuple[str, str]]) -> frozenset[str]:
    """Fingerprint each connected three-step workflow fragment, ignoring node names."""
    size = min(SUBGRAPH_NODES, len(ops))
    return frozenset(
        digest(_canonical(ops, edges, nodes))
        for nodes in combinations(sorted(ops), size)
        if _connected(nodes, edges)
    )
