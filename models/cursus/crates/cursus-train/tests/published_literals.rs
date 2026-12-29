//! External compile witness for the v2/v3 public checkpoint and receipt literals.
use cursus_train::{
    arms::SelectedWork,
    checkpoint::{Checkpoint, Header, SelectedFrame},
    ledger::{Cost, Work},
    manifest::{ArmId, Selection, WeightMask},
    state::{Rng, State},
};

#[test]
fn published_checkpoint_and_selected_work_literals_remain_constructible() {
    let frame = Checkpoint {
        header: Header {
            version: 3,
            manifest_sha256: String::new(),
            protocol_revision: String::new(),
            arm: ArmId::FixedSharedMiddle,
            mask: WeightMask { version: 1, selection: Selection::All },
            capacity: [1, 2],
            state: State {
                step: 0,
                cursor: 0,
                rng: Rng { state: 0, draws: 0 },
                cost: Cost::default(),
                work: Work::default(),
            },
            selected: Some(SelectedFrame { selection_sha256: String::new(), active_steps: 0 }),
        },
        tensors: Vec::new(),
    };
    let work = SelectedWork {
        gate_macs: 0,
        skipped_middle: 0,
        full_depth_macs: 0,
        feedback_macs: 0,
        feedback_provisional_blocks: 0,
        feedback_control_ops: 0,
        mix_macs: 0,
        mix_element_ops: 0,
        stratum: String::new(),
        exits: Vec::new(),
    };
    let Checkpoint { header, tensors } = frame;
    let SelectedFrame { selection_sha256, active_steps } = header.selected.unwrap();
    assert!(selection_sha256.is_empty());
    assert_eq!(active_steps, 0);
    assert!(tensors.is_empty());
    assert!(work.exits.is_empty());
}
