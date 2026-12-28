
"""Run the ordinary collision checker on committed fictional records for hosted tests."""
import json
import sys
from pathlib import Path

here = Path(__file__).resolve()
sys.path.insert(0, str(here.parents[5] / "experiments" / "princeps-evidence"))
import collision
import fingerprint
import seal

records = json.loads((here.parents[1] / "fixtures" / "collision-v1.json").read_text(encoding="utf-8"))
shards = tuple((json.dumps(record, ensure_ascii=True) + "\n").encode("ascii") for record in records)
lineage = {
    record["id"]: {
        "source": f"source-{record['id']}",
        "transforms": ["assemble-v1"],
        "inputs": [f"root-{record['id']}", f"archive-{record['id']}"],
    }
    for record in records
}
ids = [record["id"] for record in records]
splits = {"training": tuple(ids[:-1]), "development": (ids[-1],)}
held = seal.Source("reservoir", "held-world", ("root-reservoir",), "independent_synthetic",
                   "The reservoir marker measured twelve feet following the storm.",
                   (("step", "read-reservoir"),), ())
exclusion = {"version": seal.VERSION, "entries": [seal.features(held)]}
result = collision.check(shards, lineage, splits, exclusion, fingerprint.digest(exclusion))
collision.verify(result, shards, lineage, splits, exclusion, result["exclusion_digest"])
print(json.dumps({"receipt": result, "records": ids, "sizes": [len(shard) for shard in shards]},
                 sort_keys=True))
