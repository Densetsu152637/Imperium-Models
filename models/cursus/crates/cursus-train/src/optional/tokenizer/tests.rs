use serde_json::{Map, Value, json};

use super::*;

const SAMPLE: &[u8] = "ab λ <|im_end|>\r\n".as_bytes();

#[derive(Default)]
struct Observation {
    phases: Vec<Phase>,
    unobserved: bool,
}

impl Meter for Observation {
    fn measure<T>(
        &mut self,
        phase: Phase,
        limit: u64,
        run: impl FnOnce() -> Result<T>,
    ) -> (Result<T>, u64) {
        assert_eq!(limit, 16_000_000);
        self.phases.push(phase);
        let peak = match phase {
            Phase::Parse { input_bytes, simultaneous_bpe_instances, cache_slots_per_instance } => {
                assert_eq!(simultaneous_bpe_instances, 2);
                assert_eq!(cache_slots_per_instance, 10_000);
                1_000_000 + input_bytes as u64
            }
            Phase::Encode { input_bytes, cache_slots_per_instance } => {
                assert_eq!(input_bytes, SAMPLE.len());
                assert_eq!(cache_slots_per_instance, 10_000);
                700_000
            }
        };
        (run(), if self.unobserved { 0 } else { peak })
    }
}

#[test]
fn tokenizer_arm_same_bytes() {
    let control = artifact(CONTROL_VOCAB, false);
    let alternative = artifact(273, true);
    let mut observed = Observation::default();
    let mut work = PairWork::default();
    let proof =
        pair(&control, &alternative, SAMPLE, CachePolicy::Cold, &mut observed, &mut work).unwrap();
    assert_eq!(proof.source_sha256(), sha256(SAMPLE));
    assert_eq!(proof.reference().ids()[..2], [16 + b'a' as u32, 16 + b'b' as u32]);
    assert_eq!(proof.alternative().ids()[0], 272);
    assert_eq!(&proof.reference().ids()[2..], &proof.alternative().ids()[1..]);
    assert!(!proof.reference().ids().contains(&3));
    assert!(
        proof
            .require_pair(
                &sha256(SAMPLE),
                (&sha256(&control), proof.reference().ids()),
                (&sha256(&alternative), proof.alternative().ids()),
            )
            .is_ok()
    );
    assert!(
        proof
            .require_pair(
                &sha256(SAMPLE),
                (&sha256(&control), proof.reference().ids()),
                (&sha256(&alternative), proof.reference().ids()),
            )
            .is_err()
    );
    assert_eq!(work.reference.encode_calls, 1);
    assert_eq!(work.alternative.encode_calls, 1);
    assert_eq!(work.reference.parse_peak_bytes, 1_000_000 + control.len() as u64);
    assert_eq!(work.alternative.parse_peak_bytes, 1_000_000 + alternative.len() as u64);

    let mut warm_work = PairWork::default();
    let warm =
        pair(&control, &alternative, SAMPLE, CachePolicy::Warm, &mut observed, &mut warm_work)
            .unwrap();
    assert_eq!(warm.reference().ids(), proof.reference().ids());
    assert_eq!(warm.alternative().ids(), proof.alternative().ids());
    assert_eq!(warm_work.reference.encoded_bytes, 2 * SAMPLE.len());
    assert_eq!(warm_work.alternative.encoded_bytes, 2 * SAMPLE.len());
    assert_eq!(observed.phases.len(), 10);
    refuses_spliced_pair(&control, &alternative, &proof);
    refusals(&control, &alternative);
}

fn pair(
    control: &[u8],
    alternative: &[u8],
    sample: &[u8],
    cache: CachePolicy,
    meter: &mut Observation,
    work: &mut PairWork,
) -> Result<SameBytes> {
    compare(
        PairRequest {
            reference: Artifact { bytes: control, sha256: &sha256(control), vocab: CONTROL_VOCAB },
            alternative: Artifact { bytes: alternative, sha256: &sha256(alternative), vocab: 273 },
            source: sample,
            source_sha256: &sha256(SAMPLE),
            cache,
            peak_limit: 16_000_000,
        },
        meter,
        work,
    )
}

fn refuses_spliced_pair(control: &[u8], alternative: &[u8], first: &SameBytes) {
    let second_bytes = "ac λ <|im_end|>\r\n".as_bytes();
    let control_digest = sha256(control);
    let alternative_digest = sha256(alternative);
    let second = compare(
        PairRequest {
            reference: Artifact { bytes: control, sha256: &control_digest, vocab: CONTROL_VOCAB },
            alternative: Artifact { bytes: alternative, sha256: &alternative_digest, vocab: 273 },
            source: second_bytes,
            source_sha256: &sha256(second_bytes),
            cache: CachePolicy::Cold,
            peak_limit: 16_000_000,
        },
        &mut Observation::default(),
        &mut PairWork::default(),
    )
    .unwrap();
    assert!(
        second
            .require_pair(
                &sha256(second_bytes),
                (&control_digest, second.reference().ids()),
                (&alternative_digest, second.alternative().ids()),
            )
            .is_ok()
    );
    assert!(
        first
            .require_pair(
                &sha256(SAMPLE),
                (&control_digest, first.reference().ids()),
                (&alternative_digest, second.alternative().ids()),
            )
            .is_err()
    );
}

fn refusals(control: &[u8], alternative: &[u8]) {
    let mut meter = Observation::default();
    let mut work = PairWork::default();
    let err = pair(control, alternative, b"ab", CachePolicy::Cold, &mut meter, &mut work);
    assert!(matches!(
        err,
        Err(Error::Invalid("tokenizer pair does not match its independent pins"))
    ));
    assert!(meter.phases.is_empty());

    let mut lossy: Value = serde_json::from_slice(alternative).unwrap();
    lossy["model"]["vocab"].as_object_mut().unwrap().remove(&byte_char(0x0a).to_string());
    lossy["model"]["vocab"]["unreachable-newline"] = json!(26);
    let lossy = serde_json::to_vec(&lossy).unwrap();
    let result = pair(control, &lossy, SAMPLE, CachePolicy::Cold, &mut meter, &mut work);
    assert!(matches!(result, Err(Error::Invalid("literal bytes did not round trip"))));

    let mut missing = Observation { unobserved: true, ..Observation::default() };
    assert!(matches!(
        pair(
            control,
            alternative,
            SAMPLE,
            CachePolicy::Cold,
            &mut missing,
            &mut PairWork::default()
        ),
        Err(Error::Invalid("tokenizer peak absent or over limit"))
    ));
}

fn byte_char(byte: u8) -> char {
    let direct =
        |byte| (b'!'..=b'~').contains(&byte) || (0xa1..=0xac).contains(&byte) || byte >= 0xae;
    if direct(byte) {
        char::from(byte)
    } else {
        char::from_u32(256 + (0..byte).filter(|&other| !direct(other)).count() as u32).unwrap()
    }
}

fn artifact(size: usize, merge: bool) -> Vec<u8> {
    let mut vocab = Map::new();
    let specials: Vec<_> = cursus_data::tokenizer::SPECIAL_TOKENS
        .iter()
        .enumerate()
        .map(|(id, token)| {
            vocab.insert((*token).into(), json!(id));
            json!({
                "id": id, "content": token, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true
            })
        })
        .collect();
    for byte in 0..=255_u8 {
        vocab.insert(byte_char(byte).to_string(), json!(16 + usize::from(byte)));
    }
    if merge {
        vocab.insert("ab".into(), json!(272));
    }
    for id in vocab.len()..size {
        vocab.insert(format!("unreachable-{id}"), json!(id));
    }
    let merges = if merge { json!([["a", "b"]]) } else { json!([]) };
    serde_json::to_vec(&json!({
        "version": "1.0", "truncation": null, "padding": null, "normalizer": null,
        "added_tokens": specials, "post_processor": null,
        "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false },
        "decoder": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false },
        "model": { "type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false, "ignore_merges": false, "vocab": vocab, "merges": merges }
    })).unwrap()
}
