use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use burn::backend::ExecutionError;
use burn::tensor::{DType, FloatDType};
use serde_json::{Map, Value, json};

use crate::looped::offload::{OffloadError, OffloadLm, SplitExecution, VocabularyPlacement};
use crate::looped::{LoopError, MiddleWeights};

use super::fixture::{Fixture, SEAM, SUFFIX, TIED, VOCAB, WIDTH};
use super::{Hooks, UploadRecord};

#[test]
fn split_checkpoint_placement() {
    let fixture = Fixture::new(MiddleWeights::Shared);
    let placement =
        VocabularyPlacement::Split { cpu_suffix: SUFFIX, execution: SplitExecution::Concurrent };
    let uploads = Arc::new(Mutex::new(Vec::new()));
    let starts = Arc::new(AtomicUsize::new(0));
    let hooks = Hooks {
        uploads: Some(uploads.clone()),
        worker_starts: Some(starts.clone()),
        ..Hooks::default()
    };
    let mut model = fixture.mixed(placement, hooks.clone());
    assert_eq!(starts.load(Ordering::Relaxed), 1);
    let footprint = model.footprint();
    let counts = fixture.config.weights().unwrap();
    assert_eq!(footprint.host_staging_bytes, 4 * counts.unique);
    assert_eq!(footprint.cpu_tied_bytes, 4 * SUFFIX * WIDTH);
    assert_eq!(footprint.primary_tied_bytes, 4 * SEAM * WIDTH);
    assert_eq!(footprint.primary_weights_bytes, 4 * (counts.unique - SUFFIX * WIDTH));
    assert!(footprint.load_host_peak_bytes > footprint.host_staging_bytes);
    assert!(footprint.row_host_buffer_bytes < footprint.load_host_peak_bytes);
    verify_uploads(&uploads.lock().unwrap(), footprint.primary_weights_bytes);

    let ticket = crate::looped::offload::worker::Ticket {
        request: 9,
        position: 0,
        schedule: fixture.schedule,
        serial: 0,
    };
    for &id in &[0, SEAM - 1, SEAM, VOCAB - 1] {
        assert_eq!(
            super::fixture::values(&model.embedding(id, ticket, &AtomicBool::new(false)).unwrap()),
            TIED[id]
        );
    }
    let mut state = model.new_state(10, 4).unwrap();
    assert!(model.step(&mut state, VOCAB, true, &AtomicBool::new(false)).is_err());
    assert_eq!(state.position(), 0);
    uploads.lock().unwrap().clear();
    let layout =
        super::super::layout::Layout::new(&fixture.config, fixture.options(placement)).unwrap();
    let mut oversized = vec![1.0; VOCAB * WIDTH];
    oversized.truncate(SEAM * WIDTH);
    assert_eq!(oversized.capacity(), VOCAB * WIDTH);
    assert!(matches!(
        super::super::placement::reject_tied_backing_probe(
            oversized,
            layout,
            footprint,
            &fixture.device,
            &hooks
        ),
        Err(OffloadError::Model(LoopError::Weights(_)))
    ));
    verify_denied_inputs(&fixture, placement, &hooks);
    assert!(uploads.lock().unwrap().is_empty());
    check_second_placement_sync_loss(&fixture, placement);
    check_bf16_staging();
}

fn check_second_placement_sync_loss(fixture: &Fixture, placement: VocabularyPlacement) {
    use super::super::health::retained_on_loss;

    let uploads = Arc::new(Mutex::new(Vec::new()));
    let syncs = Arc::new(AtomicUsize::new(0));
    let starts = Arc::new(AtomicUsize::new(0));
    let hooks = Hooks {
        uploads: Some(uploads.clone()),
        worker_starts: Some(starts.clone()),
        placement_sync: Some(Arc::new({
            let syncs = syncs.clone();
            move || {
                if syncs.fetch_add(1, Ordering::Relaxed) == 1 {
                    return Err(ExecutionError::device_poisoned("scripted second placement sync"));
                }
                Ok(())
            }
        })),
        ..Hooks::default()
    };
    let before = retained_on_loss();
    let result = OffloadLm::load(
        &fixture.path,
        &fixture.config,
        fixture.options(placement),
        &fixture.device,
        &fixture.device,
        hooks,
    );
    assert!(
        matches!(result, Err(OffloadError::DeviceLost(reason)) if reason == "scripted second placement sync")
    );
    assert_eq!(syncs.load(Ordering::Relaxed), 2);
    assert_eq!(starts.load(Ordering::Relaxed), 0);
    let uploads = uploads.lock().unwrap();
    assert_eq!(uploads.len(), 2);
    assert_eq!(uploads[0].tied_backing, Some(SEAM * WIDTH * 4));
    assert_eq!(uploads[1].tied_backing, None);
    // The failed destination and the partially placed model holding the tied prefix.
    assert_eq!(retained_on_loss() - before, 2);
}

fn verify_uploads(records: &[UploadRecord], total: usize) {
    assert!(records.iter().all(|item| item.dtype == DType::F32));
    assert_eq!(records.iter().map(|item| item.bytes).sum::<usize>(), total);
    let tied: Vec<_> = records.iter().filter(|item| item.tied_backing.is_some()).collect();
    assert_eq!(tied.len(), 1);
    assert_eq!(tied[0].shape, [SEAM, WIDTH]);
    assert_eq!(tied[0].bytes, SEAM * WIDTH * 4);
    assert_eq!(tied[0].tied_backing, Some(SEAM * WIDTH * 4));
    assert!(!records.iter().any(|item| item.shape == [VOCAB, WIDTH]));
}

fn verify_denied_inputs(fixture: &Fixture, placement: VocabularyPlacement, hooks: &Hooks) {
    for (index, fault) in [
        Fault::Missing,
        Fault::Extra,
        Fault::Shape,
        Fault::Dtype,
        Fault::NonFinite,
        Fault::Truncated,
    ]
    .into_iter()
    .enumerate()
    {
        let path = corrupted_checkpoint(fixture, index, fault);
        let result = OffloadLm::load(
            &path,
            &fixture.config,
            fixture.options(placement),
            &fixture.device,
            &fixture.device,
            hooks.clone(),
        );
        assert!(matches!(result, Err(OffloadError::Model(LoopError::Weights(_)))), "{fault:?}");
    }
    let options = fixture.options(placement);
    let overflow = corrupted_checkpoint(fixture, 9, Fault::Bf16Overflow);
    assert!(matches!(
        OffloadLm::load(
            &overflow,
            &fixture.config,
            super::super::OffloadOptions { dtype: FloatDType::BF16, ..options },
            &fixture.device,
            &fixture.device,
            hooks.clone(),
        ),
        Err(OffloadError::Model(LoopError::Weights(_)))
    ));
    let too_small = super::super::OffloadOptions { max_load_host_bytes: 1, ..options };
    for options in [
        too_small,
        fixture.options(VocabularyPlacement::Split {
            cpu_suffix: 0,
            execution: SplitExecution::Serial,
        }),
        fixture.options(VocabularyPlacement::Split {
            cpu_suffix: VOCAB,
            execution: SplitExecution::Serial,
        }),
    ] {
        assert!(matches!(
            OffloadLm::load(
                &fixture.path,
                &fixture.config,
                options,
                &fixture.device,
                &fixture.device,
                hooks.clone(),
            ),
            Err(OffloadError::Configuration(_))
        ));
    }
    let mut too_big = fixture.config.clone();
    too_big.vocab = usize::MAX;
    assert!(matches!(
        OffloadLm::load(
            &fixture.path,
            &too_big,
            options,
            &fixture.device,
            &fixture.device,
            hooks.clone(),
        ),
        Err(OffloadError::Model(LoopError::Bounds))
    ));
    if let Err(OffloadError::Model(LoopError::WeightDescriptor)) = OffloadLm::load(
        &fixture.path,
        &crate::looped::LoopConfig { window: None, ..fixture.config.clone() },
        options,
        &fixture.device,
        &fixture.device,
        hooks.clone(),
    ) {
        // Same parameter shapes, different configuration authority.
    } else {
        panic!("checkpoint configuration mismatch was not rejected");
    }
}

fn check_bf16_staging() {
    let mut tied = TIED;
    let half_step = 1.0f32 / 256.0;
    let down = 1.0 + half_step;
    let up = 1.0 + 3.0 * half_step;
    let halves = [down, up, -down, -up];
    tied[SEAM - 1] = halves;
    tied[SEAM] = [halves[1], halves[0], halves[3], halves[2]];
    let fixture = Fixture::with_tied(MiddleWeights::Shared, tied);
    let options = super::super::OffloadOptions {
        dtype: FloatDType::BF16,
        ..fixture.options(VocabularyPlacement::Split {
            cpu_suffix: SUFFIX,
            execution: SplitExecution::Serial,
        })
    };
    let layout = super::super::layout::Layout::new(&fixture.config, options).unwrap();
    let (prefix, suffix) = super::super::placement::tied_probe(fixture.ordinary(), layout);
    assert_eq!(prefix.dtype(), DType::BF16);
    assert_eq!(prefix.shape().as_slice(), [SEAM, WIDTH]);
    let prefix: Vec<_> = prefix.convert::<f32>().try_into_vec::<f32>().unwrap();
    assert_eq!(prefix[1], 0.30078125);
    assert_eq!(&prefix[(SEAM - 1) * WIDTH..], &[1.0, 1.015625, -1.0, -1.015625]);
    assert_eq!(&suffix[..WIDTH], &[1.015625, 1.0, -1.015625, -1.0]);
    assert_eq!(suffix[WIDTH * SUFFIX - 2], -2.015625);
}

#[derive(Clone, Copy, Debug)]
enum Fault {
    Missing,
    Extra,
    Shape,
    Dtype,
    NonFinite,
    Bf16Overflow,
    Truncated,
}

fn corrupted_checkpoint(fixture: &Fixture, index: usize, fault: Fault) -> PathBuf {
    let source = std::fs::read(&fixture.path).unwrap();
    let header_end = 8 + u64::from_le_bytes(source[..8].try_into().unwrap()) as usize;
    let mut headers: Map<String, Value> = serde_json::from_slice(&source[8..header_end]).unwrap();
    let mut rebuilt = Map::new();
    rebuilt.insert("__metadata__".into(), headers.remove("__metadata__").unwrap());
    let mut payload = Vec::new();
    for (name, mut entry) in headers {
        let offsets = entry["data_offsets"].as_array().unwrap();
        let start = header_end + offsets[0].as_u64().unwrap() as usize;
        let end = header_end + offsets[1].as_u64().unwrap() as usize;
        let mut data = source[start..end].to_vec();
        if name == "emb.weight" {
            match fault {
                Fault::Missing => continue,
                Fault::Extra => {
                    let mut extra = entry.clone();
                    extra["data_offsets"] = json!([payload.len(), payload.len() + data.len()]);
                    payload.extend_from_slice(&data);
                    rebuilt.insert("extra.weight".into(), extra);
                }
                Fault::Shape => entry["shape"] = json!([WIDTH, VOCAB]),
                Fault::Dtype => entry["dtype"] = json!("I32"),
                Fault::NonFinite => data[..4].copy_from_slice(&f32::INFINITY.to_le_bytes()),
                Fault::Bf16Overflow => data[..4].copy_from_slice(&f32::MAX.to_le_bytes()),
                Fault::Truncated => {}
            }
        }
        entry["data_offsets"] = json!([payload.len(), payload.len() + data.len()]);
        payload.extend_from_slice(&data);
        rebuilt.insert(name, entry);
    }
    if matches!(fault, Fault::Truncated) {
        payload.pop();
    }
    let mut header = serde_json::to_vec(&rebuilt).unwrap();
    header.resize((header.len() + 7) & !7, b' ');
    let mut output = (header.len() as u64).to_le_bytes().to_vec();
    output.extend(header);
    output.extend(payload);
    let destination = fixture.directory.path().join(format!("corrupted-{index}.safetensors"));
    std::fs::write(&destination, output).unwrap();
    destination
}
