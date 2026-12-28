use super::{Case, connect, no_cost};
use crate::{
    admission::Purpose,
    arms::{ArmOptions, ArmSpec, Control, ExitRoute, Mechanism, SelectedExit, SelectedWork},
    checkpoint::{Checkpoint, TensorState},
    ledger::evidence::SelectedAttemptLog,
    manifest::{ArmId, sha256},
    state::AttemptRecord,
};

#[derive(Clone)]
struct Observation {
    run: String,
    layout: String,
    sidecar: String,
    arm: ArmId,
    spec: ArmSpec,
    initialized: Vec<TensorState>,
    receipt: AttemptRecord,
}

#[derive(Debug, PartialEq, Eq)]
enum PairError {
    Treatment,
    Identity,
    Samples,
    Work,
    Gates,
}

impl Observation {
    fn work(&self) -> &SelectedWork {
        self.receipt.selected_work.as_ref().unwrap()
    }

    fn validate_pair(&self, control: &Self, treatment: Control) -> Result<(), PairError> {
        if self.spec.control.is_some()
            || control.spec.control != Some(treatment)
            || treatment == Control::FixedSharedMiddle
            || self.receipt.selection_sha256 == control.receipt.selection_sha256
        {
            return Err(PairError::Treatment);
        }
        let same_parameters = match (&self.spec.options, &control.spec.options) {
            (
                ArmOptions::AdaptiveHalting { policy: a, .. },
                ArmOptions::AdaptiveHalting { policy: b, .. },
            ) => a == b,
            (a, b) => a == b,
        };
        if !same_parameters
            || self.run != control.run
            || self.layout != control.layout
            || self.sidecar != control.sidecar
            || self.arm != control.arm
            || self.initialized != control.initialized
        {
            return Err(PairError::Identity);
        }
        if self.receipt.samples.is_empty() || self.receipt.samples != control.receipt.samples {
            return Err(PairError::Samples);
        }
        let work = |receipt: &AttemptRecord| {
            let dense = receipt.work;
            let selected = receipt.selected_work.as_ref().unwrap();
            (
                dense.target_tokens,
                dense.padded_positions,
                dense.applied_blocks,
                dense.forward_macs,
                dense.legal_attention_pairs,
                dense.executed_attention_slots,
                selected.gate_macs,
                selected.feedback_macs,
                selected.mix_macs,
            )
        };
        if self.receipt.work.target_tokens == 0 || work(&self.receipt) != work(&control.receipt) {
            return Err(PairError::Work);
        }
        if treatment == Control::WorkMatchedFixedDepth {
            self.validate_gate_pair(control)?;
        }
        Ok(())
    }

    fn validate_gate_pair(&self, control: &Self) -> Result<(), PairError> {
        let active = &self.work().exits;
        let fixed = &control.work().exits;
        if self.work().gate_macs == 0
            || active.is_empty()
            || active.len() != fixed.len()
            || active.iter().zip(fixed).any(|(a, b)| {
                let position = |exit: &SelectedExit| {
                    (exit.microbatch, exit.shard_index, exit.segment, exit.position, exit.depth)
                };
                position(a) != position(b)
                    || a.gate_evaluations != 1
                    || b.gate_evaluations != 1
                    || a.route != ExitRoute::Stop
                    || b.route != ExitRoute::Fixed
            })
        {
            return Err(PairError::Gates);
        }
        Ok(())
    }
}

#[test]
fn all_selected_mechanisms_and_controls_use_metered_steps() {
    use Control::*;
    for (mechanism, controls) in [
        (Mechanism::DelayedFeedback, &[ZeroInjection, NormMatchedShallow, ComputeAndDiscard][..]),
        (Mechanism::OneCorrection, &[ZeroInjection, NormMatchedShallow, ComputeAndDiscard]),
        (Mechanism::DepthMixing, &[Identity, EarlierInputWeights, ComputeAndDiscard]),
    ] {
        let selected = observed(mechanism, None, Draw::Standard, true);
        for &treatment in controls {
            let control = observed(mechanism, Some(treatment), Draw::Standard, true);
            assert_eq!(
                selected.validate_pair(&control, treatment),
                Ok(()),
                "{mechanism:?} {treatment:?}"
            );
        }
    }
    let active = observed(Mechanism::AdaptiveHalting, None, Draw::Standard, true);
    let fixed =
        observed(Mechanism::AdaptiveHalting, Some(WorkMatchedFixedDepth), Draw::Standard, true);
    assert_eq!(active.validate_pair(&fixed, WorkMatchedFixedDepth), Ok(()));
    let ordinary =
        observed(Mechanism::AdaptiveHalting, Some(FixedSharedMiddle), Draw::Standard, true);
    // The gate-off reference executed full depth with no score to match.
    assert_eq!(ordinary.work().gate_macs, 0);
    assert_ne!(active.receipt.work.forward_macs, ordinary.receipt.work.forward_macs);
    assert_eq!(active.validate_pair(&ordinary, FixedSharedMiddle), Err(PairError::Treatment));
}

#[test]
fn selected_pairs_refuse_confounded_order_work_and_depth() {
    use Control::*;
    let continued = observed(Mechanism::AdaptiveHalting, None, Draw::Standard, false);
    let shallow =
        observed(Mechanism::AdaptiveHalting, Some(WorkMatchedFixedDepth), Draw::Standard, false);
    assert_eq!(continued.validate_pair(&shallow, WorkMatchedFixedDepth), Err(PairError::Work));
    let mixing = observed(Mechanism::DepthMixing, None, Draw::Standard, true);
    let changed_inputs = observed(Mechanism::DepthMixing, Some(Identity), Draw::Alternate, true);
    assert_ne!(mixing.receipt.samples, changed_inputs.receipt.samples);
    assert_eq!(mixing.validate_pair(&changed_inputs, Identity), Err(PairError::Identity));

    let active = observed(Mechanism::AdaptiveHalting, None, Draw::Standard, true);
    let fixed =
        observed(Mechanism::AdaptiveHalting, Some(WorkMatchedFixedDepth), Draw::Standard, true);
    let mut edited = fixed.clone();
    edited.receipt.samples.reverse();
    assert_eq!(active.validate_pair(&edited, WorkMatchedFixedDepth), Err(PairError::Samples));
    edited.clone_from(&fixed);
    edited.receipt.work.forward_macs += 1;
    assert_eq!(active.validate_pair(&edited, WorkMatchedFixedDepth), Err(PairError::Work));
    edited.clone_from(&fixed);
    edited.receipt.selected_work.as_mut().unwrap().exits[0].depth += 1;
    assert_eq!(active.validate_pair(&edited, WorkMatchedFixedDepth), Err(PairError::Gates));
    edited.clone_from(&fixed);
    edited.receipt.selected_work.as_mut().unwrap().exits[0].gate_evaluations = 0;
    assert_eq!(active.validate_pair(&edited, WorkMatchedFixedDepth), Err(PairError::Gates));
}

#[derive(Clone, Copy)]
enum Draw {
    Standard,
    Alternate,
}

impl Draw {
    fn fixture(self) -> (u64, u64, [(usize, usize); 2]) {
        // Seed, first draw, and (shard, length) order from the three training objects.
        match self {
            Self::Standard => (17, 9_260_656_408_219_841_379, [(0, 4), (1, 3)]),
            Self::Alternate => (18, 1_234_184_003_990_712_370, [(1, 3), (2, 5)]),
        }
    }
}

fn observed(mechanism: Mechanism, control: Option<Control>, draw: Draw, stop: bool) -> Observation {
    let (seed, expected_draw, samples) = draw.fixture();
    let case = Case::small_with_recipe(mechanism, control, seed, stop);
    let cfg = &case.plan.run().arm(case.arm).model;
    assert_eq!(
        [cfg.vocab, cfg.width, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.ff],
        [16, 8, 2, 1, 4, 12]
    );
    assert_eq!((cfg.middle_passes, cfg.window), (2, Some(3)));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("selected");
    let grants = [case.grant()];
    let auth = case.authority(&grants);
    let fit = connect(&case.issuer()).unwrap();
    let mut trainer = case.launch(&auth, &fit, &path, false).unwrap();
    let initialized = trainer.checkpoint(&auth, &mut no_cost).unwrap();
    assert_eq!(initialized.header.state.step, 0);
    assert!(initialized.tensors.iter().all(|tensor| tensor.moment_step == 0));
    let staged = case.stage(&mut trainer, &auth, Purpose::Train).unwrap();
    trainer.step(&auth, &staged, &mut no_cost).unwrap();
    let checkpoint = Checkpoint::read(&path).unwrap();
    let expected_active = match mechanism {
        Mechanism::AdaptiveHalting => false,
        Mechanism::DelayedFeedback | Mechanism::OneCorrection => {
            matches!(control, None | Some(Control::NormMatchedShallow))
        }
        Mechanism::DepthMixing => control.is_none(),
    };
    assert_eq!(
        checkpoint.header.selected.as_ref().unwrap().active_steps,
        u64::from(expected_active)
    );
    let audit = SelectedAttemptLog::read(&case.plan, case.inputs(), &auth, &fit, &path).unwrap();
    let receipt = audit.records().last().unwrap();
    assert!(receipt.commits_step());
    assert_eq!(receipt.next_step, 1);
    assert_eq!(receipt, &trainer.attempts()[0]);
    assert_eq!(receipt.selection_sha256.as_deref(), Some(audit.selection_sha256()));
    assert_eq!(receipt.samples.len(), samples.len());
    for (read, (index, tokens)) in receipt.samples.iter().zip(samples) {
        assert_eq!((read.index, read.tokens, read.draw), (index, tokens, expected_draw));
    }
    assert_independent_work(receipt, samples, mechanism, control, stop);
    Observation {
        run: case.plan.digest().into(),
        layout: sha256(&case.positions),
        sidecar: sha256(&case.arm_manifest),
        arm: case.arm,
        spec: serde_json::from_slice(&case.arm_spec).unwrap(),
        initialized: initialized.tensors,
        receipt: receipt.clone(),
    }
}

fn assert_independent_work(
    receipt: &AttemptRecord,
    samples: [(usize, usize); 2],
    mechanism: Mechanism,
    control: Option<Control>,
    stop: bool,
) {
    let positions = samples.iter().map(|(_, count)| *count as u128).sum::<u128>();
    let targets = positions - 2;
    let (depth, gate, route) = match (mechanism, control) {
        (Mechanism::AdaptiveHalting, Some(Control::FixedSharedMiddle)) => {
            (2, 0, ExitRoute::Disabled)
        }
        (Mechanism::AdaptiveHalting, Some(Control::WorkMatchedFixedDepth)) => {
            (1, 1, ExitRoute::Fixed)
        }
        (Mechanism::AdaptiveHalting, None) if stop => (1, 1, ExitRoute::Stop),
        (Mechanism::AdaptiveHalting, None) => (2, 1, ExitRoute::Continue),
        _ => (2, 0, ExitRoute::Disabled),
    };
    // Width 8, FF 12, two query heads, one KV head, head width 4, vocabulary 16.
    // Per block, projections and rotation cost 480 and 48 MACs. Attention uses
    // 16 MACs for each key per position across both heads. The readout costs 128.
    let keys: u128 = samples
        .iter()
        .map(|&(_, count)| {
            if mechanism == Mechanism::DepthMixing {
                (count * count) as u128
            } else {
                // The streaming score kernel also evaluates the oldest masked row.
                (0..count).map(|position| (position.min(3) + 1) as u128).sum()
            }
        })
        .sum();
    let ordinary = depth as u128 + 2;
    let provisional = if mechanism == Mechanism::OneCorrection { ordinary - 1 } else { 0 };
    let feedback = match mechanism {
        Mechanism::DelayedFeedback => (2 * positions - 2) * 16,
        Mechanism::OneCorrection => 2 * positions * 16,
        _ => 0,
    };
    let mixing = if mechanism == Mechanism::DepthMixing { 3 * positions * (128 + 48) } else { 0 };
    let gate_macs = positions * 32 * gate as u128;
    let block_macs = positions * (480 + 48) + keys * 16;
    let expected_forward =
        block_macs * (ordinary + provisional) + positions * 128 + feedback + mixing + gate_macs;
    let selected = receipt.selected_work.as_ref().unwrap();
    assert_eq!(selected.stratum, "literal-copy");
    assert_eq!(receipt.work.target_tokens, targets);
    assert_eq!(receipt.work.padded_positions, positions);
    assert_eq!(receipt.work.applied_blocks, positions * (ordinary + provisional));
    assert_eq!(receipt.work.executed_attention_slots, keys * 2 * (ordinary + provisional));
    assert_eq!(receipt.work.forward_macs, expected_forward);
    assert_eq!(selected.feedback_macs, feedback);
    assert_eq!(selected.feedback_provisional_blocks, provisional * positions);
    assert_eq!(selected.mix_macs, mixing);
    assert_eq!(selected.gate_macs, gate_macs);
    if mechanism == Mechanism::AdaptiveHalting {
        let expected: Vec<_> = samples
            .into_iter()
            .flat_map(|(shard_index, count)| {
                (0..count).map(move |position| SelectedExit {
                    microbatch: 0,
                    shard_index,
                    segment: 0,
                    position,
                    depth,
                    gate_evaluations: gate,
                    route,
                })
            })
            .collect();
        assert_eq!(selected.exits, expected);
        assert_eq!(selected.skipped_middle, (2 - depth) as u128 * positions);
        assert_eq!(selected.full_depth_macs, block_macs * 4 + positions * 128);
    } else {
        assert!(selected.exits.is_empty());
    }
}
