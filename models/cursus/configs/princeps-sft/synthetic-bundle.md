# Hosted synthetic producer fixture

Use this fixture to test that the trainer consumes the exact producer output.
Every example is invented. The producer uses its in-memory reader and the
checked-in synthetic BPE. The output contains no source read permission for
live inputs. The test exporter is compiled only in the cursus-sft test
harness.

From `models/cursus`, set `CURSUS_PILOT_SYNTHETIC_SCRATCH` to a fresh single
directory name under the system temporary root. The name must begin with
`princeps-pilot-` and have a suffix of 1 to 64 ASCII letters, digits, or
hyphens. For example, a hosted shell can use the following command. The
command is pending hosted verification.

```sh
CURSUS_PILOT_SYNTHETIC_SCRATCH=princeps-pilot-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT} \
  cargo test -p cursus-sft --locked pilot::tests::export::export_pilot_fixture_bundle \
  -- --ignored --exact --nocapture
```

The exporter prints the absolute path and SHA-256 of a deterministic
`bundle.json`. It exclusively creates the named directory and file. On hosted Unix it requests private modes at
creation (0700 for the directory and 0600 for the file). A repeated export
to the same location fails. The
hosted consumer keeps the file only for the test job and receives the bundle
hash from the trusted producer job output. Bind the exact producer revision
and bundle hash at the join. The consumer verifies the raw bytes against that
independent hash before parsing. Changing any exported pin or grant and then
rehashing the presented file does not update the approved hash.

## Bundle and sidecar

`princeps-pilot-fixture/1` contains exact UTF-8 JSON strings in
`run_json`, `input_json`, `receipt_json`, `preregistration_json`,
`positions_json`, and `grant_json`. Recover their bytes directly, without
reserializing the embedded JSON. The fixture supplies the synthetic
`now_unix`, independent `pins`, and ordered `staged_objects` with each
whole-object SHA-256 and byte array. The train objects have unequal lengths.
The grant applies only to train, and the trainer's regular dependency build
refuses the synthetic stage.

`positions_json` is a `princeps-pilot-positions/1` sidecar. It binds the
raw input digest, checked input pin, and canonical evidence digest. Its
`train` entries use the trainer's input shard index and carry the matching
object SHA-256, half-open byte range, and token count. The sidecar records
each internal document start as a zero-based token position, with the
implicit first start of zero omitted. The shifted-target `observed` array
has one boolean per query position with a successor. It is false across
each document boundary. The fixture exporter uses the exact positions from
the checked producer and adds one invented exclusion within the first
document. The `princeps-pilot-input-preregistration/1` data record binds
`checked_input_sha256`, `positions_sha256` and `grant_ids`, and the run
binds the exact preregistration bytes. The standard InputManifest v1 stays
strict. The runtime verifier's signed references are issued separately.

The normal cursus-sft suite checks deterministic bytes and demonstrates that
changing either a document boundary or the masked target with the same token
objects changes the independently pinned sidecar digest. The later trainer
unit fixture owns actual authorized staging, denial, and selected-step
consumption of the bundle. It can use the exported test file without
depending on cursus-sft.
