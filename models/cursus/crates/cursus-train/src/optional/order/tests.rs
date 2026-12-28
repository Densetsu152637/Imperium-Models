use burn::tensor::Device;
use cursus_model::verification::{Control, Request, Sampling, Verify, VerifyWork};
use serde_json::json;

use super::*;
use crate::{
    manifest::sha256,
    optional::fixture::{REJECT, TOP, VOCAB, mask, model, values},
};

fn artifact(kind: &str) -> (Vec<u8>, String) {
    // N-PAIR v1's canonical hash covers just the canonical header and little-endian body.
    let canonical = format!(
        "{{\"ambiguous_starts\": [0, 6, 8, 14, 16, 22, 24, 30], \"codes\": 4, \
         \"dim\": 2, \"gain\": 0.25, \"kind\": \"{kind}\", \"span\": 32, \"version\": 1}}"
    );
    let body: Vec<_> = [0.0_f32, 0.0, 4.0, 0.0, -4.0, 0.0, 4.0, 0.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let digest = sha256(&[canonical.as_bytes(), &body].concat());
    let mut header: serde_json::Value = serde_json::from_str(&canonical).unwrap();
    header["sha256"] = json!(digest);
    header["enabled"] = json!(false);
    let mut bytes = serde_json::to_vec(&header).unwrap();
    bytes.push(b'\n');
    bytes.extend(body);
    (bytes, digest)
}

fn pin(sha256: &str, kind: TableKind) -> TablePin<'_> {
    TablePin { sha256, kind, codes: 4, width: 2 }
}

fn logits(
    model: &cursus_model::looped::LoopLm,
    arm: Arm<'_>,
    ids: &[usize],
) -> (Vec<f32>, OrderWork) {
    let mut work = OrderWork::default();
    let logits = values(arm.logits(model, ids, &mut work).unwrap());
    (logits, work)
}

#[test]
fn completed_order_arm() {
    let (blob, digest) = artifact("signed");
    let signed = PairTable::load(&blob, pin(&digest, TableKind::Signed)).unwrap();
    let (mean_blob, mean_digest) = artifact("mean");
    let mean = PairTable::load(&mean_blob, pin(&mean_digest, TableKind::Mean)).unwrap();
    assert!(PairTable::load(&blob, pin(&digest, TableKind::Mean)).is_err());
    let mut damaged = blob;
    *damaged.last_mut().unwrap() ^= 4;
    assert!(PairTable::load(&damaged, pin(&digest, TableKind::Signed)).is_err());
    nearest_pairs(&signed, &mean);

    let model = model(&Device::flex());
    let mut ids = vec![TOP; SPAN * 2];
    ids[1] = REJECT;
    ids[SPAN + 1] = REJECT;
    let (ordinary, ordinary_work) = logits(&model, Arm::Identity, &ids);
    let (changed, work) = logits(&model, Arm::Signed(&signed), &ids);
    let (sham, sham_work) = logits(&model, Arm::WorkSham(&signed), &ids);
    assert_eq!(ordinary, sham);
    assert_eq!(work, sham_work);
    assert_eq!(work.completed_spans, 2);
    assert_eq!(ordinary_work.distance_terms, 0);
    assert!(work.distance_terms > 0);
    assert_eq!(&ordinary[..(SPAN - 1) * VOCAB], &changed[..(SPAN - 1) * VOCAB]);
    assert_ne!(ordinary[(SPAN - 1) * VOCAB + TOP], changed[(SPAN - 1) * VOCAB + TOP]);
    assert_eq!(changed, logits(&model, Arm::SignedPermutation(&signed), &ids).0);
    assert_ne!(changed, logits(&model, Arm::Mean(&mean), &ids).0);
    assert_ne!(ordinary, logits(&model, Arm::SignedHalves, &ids).0);
    assert!(Arm::Mean(&signed).logits(&model, &ids, &mut OrderWork::default()).is_err());

    ids[SPAN + 1] = TOP;
    let (other_future, _) = logits(&model, Arm::Signed(&signed), &ids);
    assert_eq!(&changed[..SPAN * VOCAB], &other_future[..SPAN * VOCAB]);
    interleaved_framing(&model, &signed);
    verify_rollback(&model, &signed);
}

fn nearest_pairs(signed: &PairTable, mean: &PairTable) {
    let mut input = [0.0; SPAN * 2];
    input[0] = 2.0;
    input[2] = -2.0;
    let basis = span::basis();
    let positive = span::pairs(signed, &input, &basis, false);
    assert_eq!(positive[..4], [1.0, 0.0, -1.0, -0.0]);
    input.swap(0, 2);
    let reversed = span::pairs(signed, &input, &basis, false);
    assert_eq!(reversed[..4], [-1.0, 0.0, 1.0, -0.0]);
    assert!(span::pairs(mean, &input, &basis, false).iter().all(|&value| value == 0.0));
    // The matching positive dictionary rows collide; midway between negative and zero retains zero.
    assert_eq!(signed.code(&[-0.5, 0.0], false), &[0.0, 0.0]);
}

fn verify_rollback(model: &cursus_model::looped::LoopLm, signed: &PairTable) {
    let mut prompt = vec![TOP; SPAN - 1];
    prompt[1] = REJECT;
    let request =
        Request { id: 101, max_positions: 80, draft_limit: 4, sampling: Sampling::Greedy };
    let control = Control::new(mask(&[TOP]), None, None);
    let mut lane = VerifiedLane::new(model, request, control.clone(), &prompt).unwrap();
    let before = values(lane.logits(Arm::Signed(signed), &mut OrderWork::default()).unwrap());
    let options = Verify { budget: 3, bonus: false };
    let mut verify = VerifyWork::default();
    let rejected = lane.check_cancelled(&[REJECT, TOP, REJECT], options, &mut verify).unwrap();
    assert!(rejected.corrected);
    assert_eq!(rejected.tokens, [TOP]);
    assert_eq!(verify.examined, 1);
    assert_eq!(prompt.as_slice(), lane.committed());
    assert_eq!(
        before,
        values(lane.logits(Arm::Signed(signed), &mut OrderWork::default()).unwrap())
    );

    let mut other_prompt = prompt.clone();
    other_prompt[1] = TOP;
    let mut other =
        VerifiedLane::new(model, Request { id: 102, ..request }, control.clone(), &other_prompt)
            .unwrap();
    other.commit_verified(&[TOP], options, &mut verify).unwrap();
    let mut work = OrderWork::default();
    assert_eq!(before, values(lane.logits(Arm::Signed(signed), &mut work).unwrap()));
    assert_eq!(work.completed_spans, 0);

    lane.commit_verified(&[REJECT, REJECT], options, &mut verify).unwrap();
    let mut closed = OrderWork::default();
    lane.logits(Arm::Signed(signed), &mut closed).unwrap();
    assert_eq!(closed.completed_spans, 1);
    assert_eq!(lane.committed().last(), Some(&TOP));
    assert_eq!(lane.committed().len(), SPAN);
    let edited = VerifiedLane::new(model, request, control, &lane.committed()[..SPAN - 1]).unwrap();
    assert_eq!(
        before,
        values(edited.logits(Arm::Signed(signed), &mut OrderWork::default()).unwrap())
    );
}

fn interleaved_framing(model: &cursus_model::looped::LoopLm, table: &PairTable) {
    let mut text = vec![TOP; 2 * SPAN];
    for position in [1, SPAN - 1, SPAN + 1] {
        text[position] = REJECT;
    }
    let mut framed = text.clone();
    framed.insert(SPAN, 3);
    framed.insert(2 * SPAN - 2, 2);
    let (text_base, _) = logits(model, Arm::Identity, &text);
    let (text_order, _) = logits(model, Arm::Signed(table), &text);
    let (framed_base, _) = logits(model, Arm::Identity, &framed);
    let (framed_order, work) = logits(model, Arm::Signed(table), &framed);
    assert_eq!(work.completed_spans, 2);
    for (ordinal, position) in [(32, 33), (62, 64), (63, 65)] {
        let feature = text_order[ordinal * VOCAB + TOP] - text_base[ordinal * VOCAB + TOP];
        let measured = framed_order[position * VOCAB + TOP] - framed_base[position * VOCAB + TOP];
        assert!(feature.abs() > 0.5);
        assert!((measured - feature).abs() < 1e-5);
    }
    for position in [SPAN, 2 * SPAN - 2] {
        let row = position * VOCAB..(position + 1) * VOCAB;
        assert_eq!(&framed_order[row.clone()], &framed_base[row]);
    }
}
