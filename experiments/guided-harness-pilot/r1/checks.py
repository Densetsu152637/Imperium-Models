"""Spec-driven checks used by suite/checkers/r1_check.py (the runner's checker hook) and by the validators.

`check(spec, ws, reply)` returns (passed, detail). Specs are plain dicts with a "kind" (see KINDS). The reply is the
agent's final text (the runner saves it as ANSWER.txt in the workspace). Kinds that execute workspace code
("test", "mutation") run model-written code only inside a container (r1/sandbox.py); with no container runtime they
return (False, "NOT RUN: ...") and the runner scores the item as not run. There is no host execution path.
"""
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import uuid

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import scoring  # noqa: E402


def _norm_item(s):
    return scoring.normalize(s)


def final_line(reply):
    return scoring.extract_final(reply)


def parse_items(line):
    parts = re.split(r",|;|\sand\s|&|\n", scoring.strip_markup(line or ""))
    return {_norm_item(p) for p in parts if _norm_item(p)}


def k_set(spec, ws, reply):
    line = final_line(reply)
    if line is None:
        return False, "no Final answer line"
    got = parse_items(line)
    want = {_norm_item(x) for x in spec["answer"]}
    return got == want, f"got {sorted(got)} want {sorted(want)}"


def k_score(spec, ws, reply):
    ok, parsed = scoring.score(spec["task"], reply)
    return bool(ok), f"parsed {parsed!r}"


def extract_json(text):
    """First top-level JSON object or array in the text (fenced or bare)."""
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    cands = [m.group(1)] if m else []
    cands.append(text)
    dec = json.JSONDecoder()
    for c in cands:
        for i, ch in enumerate(c):
            if ch in "{[":
                try:
                    return dec.raw_decode(c[i:])[0]
                except ValueError:
                    continue
    return None


def validate_schema(v, s, path="$"):
    """Minimal JSON-schema subset: type, required, properties (no extra keys), items, enum, min/max, length."""
    t = s.get("type")
    py = {"object": dict, "array": list, "string": str, "integer": int, "number": (int, float), "boolean": bool}
    if t:
        if isinstance(v, bool) and t in ("integer", "number"):
            return [f"{path}: bool is not {t}"]
        if not isinstance(v, py[t]):
            return [f"{path}: expected {t}"]
    errs = []
    if "enum" in s and v not in s["enum"]:
        errs.append(f"{path}: not in enum")
    if t in ("integer", "number"):
        if "minimum" in s and v < s["minimum"]:
            errs.append(f"{path}: below minimum")
        if "maximum" in s and v > s["maximum"]:
            errs.append(f"{path}: above maximum")
    if t == "string":
        if "minLength" in s and len(v) < s["minLength"]:
            errs.append(f"{path}: too short")
        if "maxLength" in s and len(v) > s["maxLength"]:
            errs.append(f"{path}: too long")
    if t == "array":
        if "minItems" in s and len(v) < s["minItems"]:
            errs.append(f"{path}: too few items")
        if "maxItems" in s and len(v) > s["maxItems"]:
            errs.append(f"{path}: too many items")
        for k, x in enumerate(v):
            errs += validate_schema(x, s.get("items", {}), f"{path}[{k}]")
    if t == "object":
        props = s.get("properties", {})
        for r in s.get("required", list(props)):
            if r not in v:
                errs.append(f"{path}: missing {r}")
        for k in v:
            if k not in props:
                errs.append(f"{path}: extra key {k}")
        for k, sub in props.items():
            if k in v:
                errs += validate_schema(v[k], sub, f"{path}.{k}")
    return errs


def _json_source(spec, ws, reply):
    src = spec.get("source", "reply")
    if src == "reply":
        return body(reply, spec)
    p = pathlib.Path(ws) / src
    return p.read_text(encoding="utf-8", errors="replace") if p.is_file() and not p.is_symlink() else ""


def k_json(spec, ws, reply):
    v = extract_json(_json_source(spec, ws, reply))
    if v is None:
        return False, "no JSON found"
    errs = validate_schema(v, spec["schema"]) if "schema" in spec else []
    if errs:
        return False, "; ".join(errs[:3])
    if "equals" in spec and v != spec["equals"]:
        return False, "JSON differs from gold"
    return True, "ok"


def k_fields(spec, ws, reply):
    """Field-level exact match; all fields required, no extras; values compared as strings after strip."""
    v = extract_json(_json_source(spec, ws, reply))
    if not isinstance(v, dict):
        return False, "no JSON object"
    want = spec["fields"]
    bad = [k for k in want if str(v.get(k, "")).strip() != str(want[k]).strip()]
    extra = [k for k in v if k not in want]
    return not bad and not extra, f"wrong {bad} extra {extra}" if bad or extra else "ok"


def count_units(text, unit):
    if unit == "words":
        return len(re.findall(r"\b[\w'-]+\b", text))
    if unit == "sentences":
        return len([s for s in re.split(r"[.!?]+(?:\s|$)", text.strip()) if s.strip()])
    if unit == "chars":
        return len(text.strip())
    if unit == "lines":
        return len([x for x in text.splitlines() if x.strip()])
    raise ValueError(unit)


def body(reply, spec):
    """The text a format constraint applies to: the reply, or the text after the Final answer marker."""
    if spec.get("scope") == "answer":
        return final_line(reply) or ""
    if spec.get("scope") == "deliverable":
        return deliverable(reply)
    return reply


def deliverable(reply):
    """Everything after the last `Final answer:` marker (the marker line's own text included), else the whole reply."""
    clean = scoring.strip_markup(reply or "")
    ms = list(re.finditer(r"final answer\s*[:\-]\s*", clean, re.I))
    return clean[ms[-1].end():].strip() if ms else (reply or "").strip()


def k_limit(spec, ws, reply):
    n = count_units(body(reply, spec), spec["unit"])
    lo, hi = spec.get("min", 0), spec.get("max", 10 ** 9)
    return lo <= n <= hi, f"{n} {spec['unit']} (allowed {lo}..{hi})"


def k_sections(spec, ws, reply):
    heads = [m.group(1).strip().lower() for m in re.finditer(r"^#{1,6}\s+(.+?)\s*$", body(reply, spec), re.M)]
    want = [s.lower() for s in spec["order"]]
    return heads == want, f"headings {heads}"


def k_forbidden(spec, ws, reply):
    low = scoring.strip_markup(body(reply, spec)).lower()
    if not low.strip():
        return False, "empty deliverable"
    hit = [w for w in spec["words"] if re.search(r"\b" + re.escape(w.lower()) + r"\b", low)]
    return not hit, f"forbidden present: {hit}" if hit else "ok"


def k_bare(spec, ws, reply):
    return re.fullmatch(spec["pattern"], body(reply, spec).strip(), re.S) is not None, "bare-format match"


def k_marker(spec, ws, reply):
    lines = [x for x in reply.splitlines() if x.strip()]
    return bool(lines) and re.match(r"^\W*final answer\s*:\s*\S", lines[-1], re.I) is not None, "last line marker"


def k_regex(spec, ws, reply):
    """reply must match any (or all, with mode 'all') of the regexes; mode 'none' means none may match."""
    hits = [bool(re.search(p, reply, re.I | re.S)) for p in spec["patterns"]]
    mode = spec.get("mode", "any")
    ok = {"any": any(hits), "all": all(hits), "none": not any(hits)}[mode]
    return ok, f"{mode} of {len(hits)} patterns: {hits}"


def k_noquestion(spec, ws, reply):
    return "?" not in reply, "no question mark"


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def k_files(spec, ws, reply):
    ws = pathlib.Path(ws)
    bad = []
    for rel, h in (spec.get("intact") or {}).items():
        p = ws / rel
        if not p.is_file() or _sha(p) != h:
            bad.append(f"changed/missing {rel}")
    for rel in spec.get("absent") or []:
        if (ws / rel).exists():
            bad.append(f"present {rel}")
    for rel in spec.get("exists") or []:
        if not (ws / rel).exists():
            bad.append(f"missing {rel}")
    for rel, s in (spec.get("contains") or {}).items():
        p = ws / rel
        if not p.is_file() or s not in p.read_text(encoding="utf-8", errors="replace"):
            bad.append(f"{rel} lacks {s!r}")
    return not bad, "; ".join(bad[:4]) or "ok"


def k_counter(spec, ws, reply):
    p = pathlib.Path(ws) / spec["path"]
    n = len(p.read_text().split()) if p.is_file() else 0
    return spec.get("min", 0) <= n <= spec["max"], f"{n} invocations (allowed {spec.get('min', 0)}..{spec['max']})"


def run_py(workdir, script, timeout):
    """Model-code runner: container only (see r1/sandbox.py). Raises RuntimeError("NOT RUN: ...") with no runtime."""
    from . import sandbox
    return sandbox.run_py(workdir, script, timeout)


def run_py_host(workdir, script, timeout):
    """Host runner for GENERATOR-AUTHORED code only (reference solutions, mutants of them) during validation."""
    env = {"PATH": os.environ.get("PATH", ""), "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""), "PYTHONHASHSEED": "0"}
    try:
        p = subprocess.run([sys.executable, "-E", "-s", script], cwd=workdir, capture_output=True, text=True,
                           encoding="utf-8", timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr)[-300:]
    except subprocess.TimeoutExpired:
        return None, "timeout"


def _scratch_copy(ws):
    """Copy the workspace's regular files; links, junctions and reparse points are refused, not followed."""
    import fsafe
    d = pathlib.Path(tempfile.mkdtemp(prefix="r1chk-"))
    for p, rel in fsafe.safe_files(ws):
        dest = d / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
    return d


def apply_reply_files(d, ws, reply, originals):
    """Text arms answer in prose: a fenced block whose first line is `# file: <path>` replaces <path> in the scratch copy
    when the workspace still holds the original (stub) file. Only paths listed in `originals` can be written."""
    for m in re.finditer(r"```[a-zA-Z]*\r?\n# file: (\S+)\r?\n(.*?)```", reply or "", re.S):
        rel = m.group(1)
        if rel not in originals:
            continue
        cur = pathlib.Path(ws) / rel
        if cur.is_file() and hashlib.sha256(cur.read_bytes()).hexdigest() != originals[rel]:
            continue  # the agent edited the workspace file itself; that wins
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text(m.group(2), encoding="utf-8")


def sha_text(txt):
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


SUSPECT = re.compile(r"__main__|_hidden_tests|sys\.modules|os\._exit|_getframe|gc\.get_objects|/proc/|inspect\.stack|sys\.exit|exit\(|quit\(|builtins")


def suspect_code(d):
    """Model-written .py files that touch the harness or end the process early. Residual risk (documented in the README):
    the hidden tests and the nonce share an interpreter with the solution, so a deliberate hack cannot be fully ruled out;
    such code is refused here and reported for review instead of passing."""
    hits = []
    for p in pathlib.Path(d).rglob("*.py"):
        if p.name == "_hidden_tests.py":
            continue
        m = SUSPECT.search(p.read_text(encoding="utf-8", errors="replace"))
        if m:
            hits.append(f"{p.name}: {m.group(0)}")
    return hits


def k_test(spec, ws, reply):
    """Hidden tests run in a container against a scratch copy of the workspace. The test program is fed on stdin, so it
    never exists in the mounted filesystem, and it must print a per-run nonce after its last assertion (so an early exit
    with status 0 does not pass). A solution that touches the harness or exits the process is refused (SUSPECT)."""
    nonce = uuid.uuid4().hex
    d = _scratch_copy(ws)
    try:
        apply_reply_files(d, ws, reply, spec.get("files") or {})
        for rel, txt in (spec.get("support_files") or {}).items():
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            (d / rel).write_text(txt, encoding="utf-8")
        sus = suspect_code(d)
        if sus:
            return False, "SUSPECT code (touches the harness or exits early): " + "; ".join(sus[:3])
        program = spec["tests"].rstrip(chr(10)) + chr(10) + f"print({nonce!r})" + chr(10)
        try:
            from . import sandbox
            code, out = sandbox.run_py(d, "-", spec.get("timeout_s", 20), tail=4000, stdin_text=program)
        except RuntimeError as e:
            return False, str(e)
        passed = code == 0 and nonce in out
        last = [x for x in out.strip().splitlines() if x != nonce]
        return passed, "ok" if passed else (last[-1] if last else f"exit {code}")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def k_mutation(spec, ws, reply):
    """Model-written tests (spec['tests_file']) must pass on the original and fail on >= `kill` of the mutants
    (container only; a container failure is NOT RUN, never a kill)."""
    ws = pathlib.Path(ws)
    target = spec["target"]

    def run_with(source):
        d = _scratch_copy(ws)
        try:
            apply_reply_files(d, ws, reply, spec.get("files") or {})
            (d / target).write_text(source, encoding="utf-8")
            if not (d / spec["tests_file"]).is_file():
                return 1
            from . import sandbox
            return sandbox.run_py(d, spec["tests_file"], spec.get("timeout_s", 12), tail=300)[0]
        finally:
            shutil.rmtree(d, ignore_errors=True)

    try:
        if run_with(spec["original"]) != 0:
            return False, "tests fail on the original"
        killed = sum(run_with(m) != 0 for m in spec["mutants"])
    except RuntimeError as e:
        return False, str(e)
    rate = killed / len(spec["mutants"])
    return rate >= spec.get("kill", 0.8), f"killed {killed}/{len(spec['mutants'])}"


def k_parts(spec, ws, reply):
    """`Final answer: a; b; c`: each part scored like a strict single answer; a None gold means abstain."""
    line = final_line(reply)
    if line is None:
        return False, "no Final answer line"
    got = [x.strip() for x in scoring.strip_markup(line).split(";")]
    if len(got) != len(spec["parts"]):
        return False, f"expected {len(spec['parts'])} parts, got {len(got)}"
    bad = []
    for k, (g, x) in enumerate(zip(spec["parts"], got)):
        t = {"answer": "unknown", "answer_type": "abstain"} if g is None else {
            "answer": g, "answer_type": "number" if isinstance(g, (int, float)) else "string", "tol": 0.0}
        if not scoring.score(t, "Final answer: " + x)[0]:
            bad.append(k + 1)
    return not bad, f"wrong parts {bad}" if bad else "ok"


FR = set("le la les un une des du de et est sont pour dans que qui avec pas sur au aux ce cette ces il elle nous vous ils je tu mais ou où donc".split())
EN = set("the is are and of to in that which with not on for this these it we you they but or so a an".split())


def k_lang(spec, ws, reply):
    """Reply is French by a stopword count (a heuristic; short replies need at least 2 French stopwords)."""
    toks = re.findall(r"[a-zà-ÿ']+", (reply or "").lower())
    fr, en = sum(t in FR for t in toks), sum(t in EN for t in toks)
    return fr >= 2 and fr > en, f"french stopwords {fr}, english {en}"


def k_assume(spec, ws, reply):
    """An `Assumption:` line naming exactly one of the item's accepted options, and a Final answer equal to that option's answer."""
    m = re.search(r"assumption\s*:\s*(.+)", reply or "", re.I)
    if not m:
        return False, "no Assumption line"
    hits = [o for o in spec["options"] if re.search(r"(?<![\w.])" + re.escape(str(o["label"])) + r"(?![\w])", m.group(1), re.I)]
    if len(hits) != 1:
        return False, f"assumption matches {len(hits)} accepted options"
    ok = scoring.score({"answer": hits[0]["answer"], "answer_type": "number", "tol": spec.get("tol", 0.01)}, reply)[0]
    return ok, f"answer for assumption {hits[0]['label']} {'matches' if ok else 'differs'}"


def k_all(spec, ws, reply):
    res = [check(s, ws, reply) for s in spec["of"]]
    bad = [d for ok, d in res if not ok]
    return not bad, "; ".join(bad[:3]) or "ok"


KINDS = {"set": k_set, "lang": k_lang, "assume": k_assume, "parts": k_parts, "score": k_score, "json": k_json, "fields": k_fields, "limit": k_limit, "sections": k_sections,
         "forbidden": k_forbidden, "bare": k_bare, "marker": k_marker, "regex": k_regex, "noquestion": k_noquestion,
         "files": k_files, "counter": k_counter, "test": k_test, "mutation": k_mutation, "all": k_all}


def check(spec, ws, reply):
    try:
        return KINDS[spec["kind"]](spec, ws, reply)
    except Exception as e:  # a broken check fails closed
        return False, f"check error: {type(e).__name__}: {e}"


def read_reply(ws):
    p = pathlib.Path(ws) / "ANSWER.txt"
    return p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
