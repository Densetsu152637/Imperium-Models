# Archived constrained-score packing result

An index to an old result about encoding greedy choices among 8 candidates under changing masks.
It is kept findable and nothing more. It is outside the active experiments and excluded from
current architecture and speed comparisons. It adds no candidate packer or proposal source to the
current pilot, and the opt-in hold `N-PACK-GO` stays: any device work needs a new owner decision
and a revised scope.

## Where the originals are

The implementation, its parameters and its CPU fixtures are in an unpublished local archive. They
are not in this repository, so this index identifies them by digest instead of linking to a file.
[`index.json`](index.json) records:

- `archive`: the SHA-256 and size of the archive;
- `implementation`: size and SHA-256 of the CPU program, its helper modules and its count output;
- `fixtures`: size and SHA-256 of each recorded score-row file and its run metadata;
- `parameters`: the settings of the check;
- `score_source`: the [public revision of this repository](https://github.com/Densetsu152637/Imperium-Models/tree/09194fcd2d056539a188bb9e76bba77ad006e594)
  whose initialized models produced the recorded scores. The packing program is not part of it.

With the archive, verify its digest, then find each file by its SHA-256.

## Tie and mask coverage

CPU counts over all recorded rows. Ties resolve to the lowest original column.

| CPU count | Value |
| --- | ---: |
| Strict candidate orders enumerated | 40,320 |
| Order and mask decisions checked | 10,281,600 |
| Recorded score rows replayed | 21,504 |
| Rows with a tied top score | 629 |
| Queries under each rule's legal masks | 164,864 |
| Queries under every nonempty mask (255 masks) | 5,483,520 |

The mask sweep is a counterfactual check of recorded scores and adds no model evaluations.

Per rule, with CPU counts for coverage and theoretical bounds for sizes:

| Rule | Masks (CPU count) | Tied rows | All-mask queries | Index bits per row | Bytes per 32 rows | Table bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rule-1 | 14 | 90 | 1,827,840 | 6 | 24 | 840 |
| rule-2 | 8 | 123 | 1,827,840 | 11 | 44 | 8,736 |
| rule-3 | 1 | 416 | 1,827,840 | 3 | 12 | 8 |

Theoretical bound for any nonempty mask: 16 bits per row, 64 bytes per 32 rows.

## What the historical numbers include

Each entry of `numbers` in `index.json` states true or false for score collection, masks, tables,
padding, synchronization, transport, decode and state restoration. True means the number accounts
for that cost.

- Enumeration counts account for none of them. They count checks, and say nothing about cost.
- Index and block sizes account for none of them. They leave out candidate identities, validity
  indications, lookup structures, alignment and protocol overhead.
- Table sizes account for the lookup table alone.

Choice parity was checked on the CPU against a direct masked maximum. The archive holds no device
parity and no timing of packing, so none of these numbers supports a speed claim.

## Check

```sh
python3 experiments/princeps-pack/check.py
python3 -m unittest discover -s experiments/princeps-pack -p 'test_*.py' -v
```

CI runs both on every pull request. The check rejects an index entry that is anything but a CPU
count or a theoretical bound, or that carries a speed claim. It also reads tracked Markdown. A
paragraph or table is checked, together with the headings above it, when it has one of the large
counts, an index or block size written with its unit, or any size in bits or bytes under this
directory or beside the name of this result. It must then be called a CPU count or theoretical
bound and use none of the check's performance or hardware words.

This is a wording check, and these pass it:

- a claim worded without the listed words, such as one about production use or a run time;
- a claim in a neighbouring paragraph rather than in the same block or a heading above it;
- a number that is rounded or written in words;
- outside this directory, a bound that neither carries its unit as above nor stands beside the
  result's name, including a table size, and the count of strict orders;
- headings underlined or written in HTML, and anything outside tracked Markdown.

It can also reject unrelated text that happens to repeat one of the large counts beside those
words. It does not verify the counts themselves: that needs the unpublished archive.
