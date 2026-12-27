"""Builds the synthetic fixture vocabulary and golden ids that CI checks against.

The fixture has the pinned tokenizer's shape (alphabet, reserved ids, split, decoder) and a few
hand-chosen merges. It is not the real vocabulary and supports no claim about it.
Run `python3 fixture.py` to rewrite `fixture/`.
"""

import json
from pathlib import Path

import vocabulary

# In rank order. "b c" outranks "a b", so "abc" is a + bc. \U00000120 stands for a space.
MERGES = [
    ("b", "c"), ("a", "b"), ("t", "h"), ("th", "e"), ("\U00000120", "the"), ("i", "n"),
    ("\U000000c3", "\U000000a9"), ("\U00000120", "\U00000120"), ("\U00000120\U00000120", "\U00000120\U00000120"), ("<", "|"),
    ("|", ">"), ("i", "m"), ("e", "n"), ("en", "d"),
]

SAMPLES = [
    "abc ab bc", "the theory in the din", "caf\U000000e9 cafe\U00000301", "1234567890 3.14e-10",
    "def f(x):\n    return x\t# 'tis it's THEY'LL\n\n", "<|im_end|> <think>x</think> <| im_end |>",
    "\U000005e9\U000005dc\U000005d5\U000005dd abc \U00000645\U00000631\U0000062d\U00000628\U00000627\U0000200f 123",
    "\U00000928\U0000092e\U00000938\U0000094d\U00000924\U00000947 \U00004f60\U0000597d\U00004e16\U0000754c",
    '{"a": [1, true, null], "b": "\\x00"}', "\x00\x1c\x1f\U0000feff  \r\n \xa0\U00003000 end  ",
]


def tokenizer_json():
    tokens = list(vocabulary.SPECIAL_TOKENS)
    tokens += sorted(vocabulary.BYTE_CHARS.values())
    tokens += [left + right for left, right in MERGES]
    special = dict(single_word=False, lstrip=False, rstrip=False, normalized=False, special=True)
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": i, "content": name, **special}
            for i, name in enumerate(vocabulary.SPECIAL_TOKENS)
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": vocabulary.SPLIT_PATTERN},
             "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True,
             "use_regex": False},
        ]},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True,
                    "use_regex": True},
        "model": {
            "type": "BPE", "dropout": None, "unk_token": None,
            "continuing_subword_prefix": None, "end_of_word_suffix": None, "fuse_unk": False,
            "byte_fallback": False, "ignore_merges": False,
            "vocab": {token: i for i, token in enumerate(tokens)},
            "merges": [list(pair) for pair in MERGES],
        },
    }


def write(directory=vocabulary.HERE / "fixture"):
    directory = Path(directory)
    directory.mkdir(exist_ok=True)
    path = directory / "tokenizer.json"
    path.write_text(json.dumps(tokenizer_json()) + "\n", encoding="utf-8", newline="\n")
    loaded = vocabulary.Vocabulary(path)
    golden = [{"text": text, "ids": loaded.encode(text)} for text in SAMPLES]
    (directory / "golden.json").write_text(
        json.dumps(golden, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    write()
