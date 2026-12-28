
# Cursus baseline trainer

The workspace tests exercise the ordinary dense decoder, the fixed shared middle and both
untied controls on hosted Flex CPU. The trainer library consumes a versioned baseline
manifest and externally pinned input, evidence, exclusions and grants. The exact raw run digest also comes from the independent approval. The synthetic
manifest in `fixtures/input-v1.json` defines the producer contract for record shards and
ordered little-endian token shards. A content-addressed staging reader is authorized
separately and delivers exact immutable shard objects. Manifests contain no filesystem
paths for the trainer to open. Development evaluation, tuning, training and tokenizer
use have independent grants. Confirmation and final partitions stay sealed.

`Trainer::start_cpu` and `resume_cpu` check authority before model allocation. The CUDA
entry requires an independent fit hook, a persisted peak ledger and Cursus guard telemetry.
The fit-check implementation owns the exclusive window, device identity, driver and
invocation approval. Synthetic grants cannot authorize the library outside its own tests.

Token ranges represent individual causal sequences after record assembly. The optimizer accumulates summed observed next-token gradients and divides by the
number of observed targets, never the padded area. A stable per-tensor mask controls
Adam updates. Completed steps persist an exact checkpoint containing optimizer moments,
cursor, data RNG and budget counters. Checkpoint paths and their containing directories
belong to the operator. A stopped trainer retains the previous complete step and records
the attempt separately. The checkpoint checksum and a per-path publication lock detect corruption or conflicting writers. Failed-attempt costs remain chargeable after resume. Weights can be exported in the existing Cursus loop format.
Evaluation uses request-local state and keeps the trajectory scorer outside the decoder.

`scripts/score-records.py` consumes structured post-decode observations, an independently
bound world and the seven raw probe records. It invokes the existing evidence scorer and
returns the grade and diagnoses with the raw observations. A rendered committed record also passes through the existing literal-copy scorer. A tokenizer or case adapter
must bind its interpretations to the exact committed token record.

`public-routes-v1.json` describes public routes, deferrals, reopen conditions and retained
controls. The dense 250M-class control work ledger is analytical. Its memory values
count payloads, and a device fit decision also needs observed overhead and reserve.
The fixtures supply no empirical timing, rejection prevalence, trained quality or device fit.
