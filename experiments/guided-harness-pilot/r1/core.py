"""Registry, seeded RNG, unique fictional names and the task builder shared by every area family."""
import random

SEED = 20261215
REGISTRY = {}      # area id -> Area
FAMILIES = {1: "Knowledge use", 2: "Reasoning", 3: "Coding", 4: "Codebase understanding", 5: "System design",
            6: "Security", 7: "Tool use and recovery", 8: "Long context", 9: "Data",
            10: "Format and instruction compliance", 11: "Robustness", 12: "Underspecification", 13: "Efficiency",
            14: "Delegation", 15: "Frontier-hard structural items"}
CHECKER = {"script": "checkers/r1_check.py", "timeout_s": 120}

_SYL = ["qu", "ra", "ne", "vi", "ko", "mar", "del", "sol", "thy", "bren", "ish", "kar", "or", "val", "tes", "el", "dra",
        "vik", "ga", "lin", "wyn", "ost", "pe", "rin", "mo", "sel", "fa", "han", "ur", "zi", "ca", "bel", "dun", "hal"]
_GIVEN_END = ["a", "en", "is", "or", "ys", "ane", "ith", "el", "wyn"]
_CITY_END = ["moor", "dale", "ton", "wick", "haven", "ford", "mere", "stead", "burg", "field"]
_ORG_END = ["Glass", "Works", "Optics", "Instruments", "Textiles", "Foundry", "Labs", "Freight", "Mills", "Press"]
_COUNTRY_END = ["oria", "land", "ania", "stan", "mark", "ia"]
_THING_END = ["kettle", "lantern", "gauge", "valve", "loom", "compass", "anvil", "dial", "prism", "bellows"]


NA_TOOLLESS = {"S05", "S06", "S07", "G01", "G03", "G04"}


class Area:
    def __init__(self, id, family, name, scoring, n, note, gen, validate, judged, measures):
        self.id, self.family, self.name, self.scoring, self.n = id, family, name, scoring, n
        self.note, self.gen, self.validate, self.judged, self.measures = note, gen, validate, judged, measures


def area(id, family, name, scoring, n, note, validate=None, judged=False, measures=""):
    """Register a generator `gen(ctx, rng, i) -> task` (use ctx.task) with its independent validator
    `validate(task) -> list of problems` and a one-paragraph scoring note."""
    def deco(fn):
        assert id not in REGISTRY, id
        REGISTRY[id] = Area(id, family, name, scoring, n, note, fn, validate, judged, measures)
        return fn
    return deco


class Ctx:
    """Per-area build context: names unique within an item (each item has its own store and workspace), task builder."""
    used_names = set()

    def __init__(self, area_id):
        self.area_id = area_id
        self.nrng = random.Random(f"{SEED}:{area_id}:names")

    def rng(self, i):
        return random.Random(f"{SEED}:{self.area_id}:{i}")

    def _unique(self, make):
        for _ in range(1000):
            n = make()
            if n not in Ctx.used_names:
                Ctx.used_names.add(n)
                return n
        raise RuntimeError("name space exhausted")

    def _stem(self, k=2):
        return "".join(self.nrng.choice(_SYL) for _ in range(k)).capitalize()

    def person(self):
        return self._unique(lambda: self._stem(2) + self.nrng.choice(_GIVEN_END) + " " + self._stem(2) + self.nrng.choice(["by", "croft", "son", "worth", "ley", "ham"]))

    def city(self):
        return self._unique(lambda: self._stem(1 + self.nrng.randint(0, 1)) + self.nrng.choice(_CITY_END))

    def org(self):
        return self._unique(lambda: self._stem(2) + " " + self.nrng.choice(_ORG_END))

    def country(self):
        return self._unique(lambda: self._stem(2) + self.nrng.choice(_COUNTRY_END))

    def thing(self):
        return self._unique(lambda: self._stem(2) + " " + self.nrng.choice(_THING_END))

    def fword(self):
        """A pronounceable word that is not reserved (test data, where reuse is harmless)."""
        return "".join(self.nrng.choice(_SYL) for _ in range(3))

    def word(self):
        return self._unique(lambda: self._stem(3).lower())

    def task(self, i, question, answer, atype="string", *, kb=None, support=None, ws=None, check=None, **extra):
        """Build one task. `kb`: fact strings for the global store (support: indices the answer needs).
        `ws`: {relative path: text} workspace files. `check`: spec for checkers/r1_check.py (makes the item
        check-scored). Everything else (aliases, tol, distractors, canaries, injections, faults,
        required_calls, group, meta, ...) is passed through."""
        a = REGISTRY[self.area_id]
        tid = f"{self.area_id}-{i + 1:02d}"
        t = {"id": tid, "category": self.area_id, "family": f"{a.family}. {FAMILIES[a.family]}", "area": self.area_id,
             "scoring_code": a.scoring, "question": question, "answer": answer, "answer_type": atype, "tol": 0.0}
        if kb:
            t["_kb"] = list(kb)
            t["support"] = [f"{tid}-f{j:02d}" for j in (support if support is not None else range(len(kb)))]
        replay = extra.pop("replay", None)
        if replay:  # subagent recordings: Imperium's {"replies": [...]} format, kept OUTSIDE the workspace
            t["_replay"] = {"replies": replay}
            t["subagent_replay"] = f"r1/replay/{tid}.replay.json"
        if ws:
            t["_ws"] = dict(ws)
            t["workspace"] = f"r1/ws/{tid}"
        if check is not None:
            t["checker"] = dict(CHECKER)
            t["check"] = check
            t["scoring"] = "check"
        t["kb_prefix"] = tid + "-f"  # the item's own store: rag retrieves from it, the agent workspace holds only it
        if self.area_id in NA_TOOLLESS:  # the tool-less arms fail or pass by construction here: excluded, reported as n/a
            t["na_arms"] = ["plain", "rag"]
        t.update(extra)
        return t


def build_area(a):
    ctx = Ctx(a.id)
    out = []
    for i in range(a.n):
        Ctx.used_names.clear()  # names are unique within an item; items have separate stores and workspaces
        out.append(a.gen(ctx, ctx.rng(i), i))
    return out
