"""Writes the synthetic fixture corpus. Changing a document changes the frozen digest on purpose."""

import json

import corpus

# id, family, language, task, split, text
DOCUMENTS = [
    ("en-notes", "weather-notes", "en", "prose", "train",
     "The river rose in the night and the lower field is under water again.\n"),
    ("py-sum", "arithmetic-code", "python", "code", "train",
     "def total(values):\n    result = 0\n    for value in values:\n        result += value\n"
     "    return result\n"),
    ("fr-market", "market-notes", "fr", "prose", "development",
     "Le march\U000000e9 ouvre \U000000e0 huit heures; le marche\U00000301 ferme \U000000e0 midi.\n"),
    ("ar-en-sign", "station-signs", "ar-en", "mixed-direction", "development",
     "\U00000627\U00000644\U00000642\U00000637\U00000627\U00000631 (train 12) \U0000064a\U00000635\U00000644 \U00000627\U00000644\U00000633\U00000627\U00000639\U00000629 7:45\U0000200f.\n"
     "\U000005e8\U000005e6\U000005d9\U000005e3 3 \U00002067platform B\U00002069\n"),
    ("json-order", "order-records", "json", "structured", "development",
     '{"order": 1042, "items": [{"sku": "A-7", "qty": 3}], "note": "keep  two spaces\\n"}\n'),
    ("hi-lesson", "school-lessons", "hi", "prose", "confirmation",
     "\U00000928\U0000092e\U00000938\U0000094d\U00000924\U00000947, \U00000906\U0000091c \U00000939\U0000092e \U0000092a\U00000922\U0000093c\U00000947\U00000902\U00000917\U00000947\U00000964 "
     "Z\U00000351\U0000036bt\U00000308e\U00000301xt\n"),
    ("zh-ja-recipe", "kitchen-cards", "zh-ja", "prose", "confirmation",
     "\U00007c73\U0000996d\U00008981\U000084b8\U00004e8c\U00005341\U00005206\U0000949f\U00003002\U0000304a\U00007c73\U0000306f\U00005148\U0000306b\U00006d17\U00003044\U0000307e\U00003059\U00003002\n"),
    ("py-tree", "tree-code", "python", "code", "confirmation",
     "class Node:\n\tdef walk(self):\n\t\tif self.left:\n\t\t\tyield from self.left.walk()  \n"
     "\t\tyield self\n\n"),
    ("literals", "literal-tables", "none", "literal", "confirmation",
     "0x7fff 1_000_000 3.14159e-10 -0 NaN \"\\x00\" 'it''s' 2026-12-27T09:05:00Z\n"),
    ("markers", "chat-transcripts", "en", "literal", "confirmation",
     "Write <|im_end|> or < |im_end|> and <think>x</think>; a<tool_call>b is text.\n"),
]


def data():
    documents = [
        dict(zip(("id", "family", "language", "task", "split", "text"), row)) for row in DOCUMENTS
    ]
    return {"provenance": "synthetic fixtures written for this harness",
            "frozen_sha256": corpus.freeze_digest(documents), "documents": documents}


if __name__ == "__main__":
    (corpus.HERE / "corpus.json").write_text(
        json.dumps(data(), indent=1) + "\n", encoding="utf-8", newline="\n")
