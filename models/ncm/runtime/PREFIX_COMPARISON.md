# Comparing prefix cache hits

Runtime maintainers can capture the P2 table from the repository root with the
following command. The capture procedure is unverified until the test runs.

```sh
git rev-parse HEAD
cargo test --manifest-path models/ncm/Cargo.toml --locked -p ncm-server --test prefix_comparison -- --show-output
```

Keep the revision, printed table and test verdict together. The regular workspace
test run captures successful test output by default.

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
