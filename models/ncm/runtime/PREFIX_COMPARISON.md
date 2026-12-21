# Comparing prefix cache hits

In the NCM CI job, open **Project checks** and search for
`packing | cache hits | requests`. After the workspace tests, the
[check script](../scripts/check.sh) reruns just this fixture with
`--show-output` so a successful run prints its table.

To reproduce the capture from the repository root, use the following commands.
The capture procedure is unverified until the test runs.

```sh
git rev-parse HEAD
cd models/ncm
cargo test --locked -p ncm-server --test prefix_comparison -- --show-output
```

Keep the revision, printed table and test verdict together.

[The fixture](tests/prefix_comparison.rs) sends the same system turn, lookup tool
and 50 user turns in order to two fresh, single-slot CPU engines. User text grows
from one to 50 copies of `x` with the byte tokenizer. Each request asks for one
greedy token. A hit means `GenStats.cached_tokens > 0`. The first cold request
counts in each denominator.

The baseline explicitly prepends enough pad tokens to round the full rendered
prompt up to a concept boundary. It can cache every complete concept in the
padded system and tool prefix. The aligned arm uses `encode_aligned_prefix`
and its returned boundary. This synthetic comparison measures cache reuse only.
It does not establish latency or trained-model quality.
