"""Prints the fixture comparison. No model, GPU, network or training is involved.

    python3 run.py --embed-dim 1024 [--vocab PATH_TO_PINNED_TOKENIZER_JSON]

Without the pinned vocabulary the control's results are withheld.
"""

import argparse
import json

import compare
import corpus
import vocabulary


def specs(vocab):
    fixture = str(vocabulary.HERE / "fixture" / "tokenizer.json")
    found = [
        {"kind": "bytes", "learned_families": []},
        {"kind": "independent-bpe", "name": "fixture-bpe", "path": fixture,
         "learned_families": []},
    ]
    if vocab:
        # Trained on external sources before this corpus existed, so no fixture family.
        found.insert(0, {"kind": "reference", "path": vocab, "learned_families": []})
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--embed-dim", type=int, required=True)
    parser.add_argument("--split", default="development", choices=corpus.HELD_OUT)
    parser.add_argument("--vocab", help="the pinned tokenizer.json (needs the tokenizers library)")
    args = parser.parse_args(argv)
    report = compare.compare(
        corpus.load(), specs(args.vocab), args.split, embed_dim=args.embed_dim)
    print(json.dumps(report, indent=2))
    return 0 if all(c["status"] == "ok" for c in report["candidates"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
