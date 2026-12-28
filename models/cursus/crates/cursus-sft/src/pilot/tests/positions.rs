use cursus_train::manifest::{Partition, sha256};
use serde_json::{Value, json};

use super::super::PilotError;
use super::fixture::{Fixture, MODEL, Origins, SHORT, TRAIN};
use super::wire::Wire;

#[test]
fn pilot_positions_bind_document_boundaries_even_when_ids_are_unchanged() {
    let pilot = Fixture::new(Origins::Human).build().unwrap();
    let wire = Wire::new(&pilot);
    let plan = wire.plan().unwrap();
    let output: Value = serde_json::from_slice(pilot.positions_bytes()).unwrap();
    assert_eq!(output["version"], "princeps-pilot-positions/1");
    assert_eq!(output["input_sha256"], sha256(pilot.manifest_bytes()));
    assert_eq!(output["checked_input_sha256"], pilot.checked_input_sha256());
    assert_eq!(output["evidence_sha256"], wire.receipt["receipt"]);
    assert_eq!(pilot.positions_sha256(), sha256(pilot.positions_bytes()));
    let original = serde_json::to_vec(&output).unwrap();
    assert_eq!(original.as_slice(), pilot.positions_bytes());
    pilot.verify_positions_bytes(&original).unwrap();

    let train = output["train"].as_array().unwrap();
    let shards = &plan.input().token_shards;
    assert_eq!(train.len(), 2);
    for position in train {
        let index = position["shard_index"].as_u64().unwrap() as usize;
        let shard = &shards[index];
        assert_eq!(shard.partition, Partition::Train);
        assert_eq!(
            shard.records.as_slice(),
            std::slice::from_ref(&plan.input().record_shards[0].sha256)
        );
        assert_eq!(position["object_sha256"], shard.sha256);
        assert_eq!(position["range"], json!(shard.range));
    }
    assert_eq!(shards[2].partition, Partition::Development);
    assert_eq!(
        shards[2].records.as_slice(),
        std::slice::from_ref(&plan.input().record_shards[1].sha256)
    );
    assert_eq!(train[0]["shard_index"], 0);
    assert_eq!(train[1]["shard_index"], 1);
    assert_eq!(train[1]["segment_starts"], json!([]));

    let starts = train[0]["segment_starts"].as_array().unwrap();
    assert_eq!(starts.len(), 1);
    let boundary = starts[0].as_u64().unwrap() as usize;
    let observed = train[0]["observed"].as_array().unwrap();
    assert_eq!(observed.len() + 1, train[0]["tokens"].as_u64().unwrap() as usize);
    assert!(boundary > 2 && boundary < observed.len());
    assert!(
        observed
            .iter()
            .enumerate()
            .all(|(query, flag)| { flag.as_bool() == Some(query != boundary - 1) })
    );
    assert!(
        train[1]["observed"].as_array().unwrap().iter().all(|flag| flag.as_bool() == Some(true))
    );

    // Only change metadata, retaining the exact input object, digest, order and IDs.
    let mut forged_start = output.clone();
    forged_start["train"][0]["segment_starts"][0] = json!(boundary + 1);
    forged_start["train"][0]["observed"][boundary - 1] = json!(true);
    forged_start["train"][0]["observed"][boundary] = json!(false);
    let mut forged_boundary_mask = output.clone();
    forged_boundary_mask["train"][0]["observed"][boundary - 1] = json!(true);
    let mut forged_inner_mask = output;
    forged_inner_mask["train"][0]["observed"][1] = json!(false);
    for candidate in [forged_start, forged_boundary_mask, forged_inner_mask] {
        let candidate = serde_json::to_vec(&candidate).unwrap();
        assert_ne!(candidate, original);
        assert!(matches!(
            pilot.verify_positions_bytes(&candidate),
            Err(PilotError::Refused("positions differ from the checked pilot"))
        ));
    }
    // The positions oracle uses the builder's exact private pack metadata, never the token IDs.
    let checkpoint = pilot.into_private_checkpoint();
    let packed: Value = serde_json::from_slice(&checkpoint.manifest).unwrap();
    let records = packed["shards"][0]["records"].as_array().unwrap();
    assert_eq!(records[0]["id"], MODEL);
    assert_eq!(records[1]["id"], TRAIN);
    assert_eq!(records[0]["tokens"], boundary);
    assert_eq!(records[1]["first_token"], boundary);
}

#[test]
fn pilot_positions_keep_interleaved_indices_and_single_token_document_edges() {
    let mut fixture = Fixture::new(Origins::Human);
    fixture.replace_text(SHORT, "x");
    fixture.approve_sources();

    // Pack the one-token document next to another train document; keep a development shard
    // between the two training objects so their original indices are noncontiguous.
    let singleton = fixture.plan.shards[1].records.pop().unwrap();
    let second_train = fixture.plan.shards[0].records.pop().unwrap();
    fixture.plan.shards[0].records.insert(0, singleton);
    fixture.plan.shards[1].records.push(second_train);
    fixture.plan.shards.swap(1, 2);

    for (singleton_index, expected_edges) in [(0, [false, true]), (1, [true, false])] {
        let pilot = fixture.build().unwrap();
        let plan = Wire::new(&pilot).plan().unwrap();
        assert_eq!(plan.input().token_shards[1].partition, Partition::Development);
        let positions: Value = serde_json::from_slice(pilot.positions_bytes()).unwrap();
        let train = positions["train"].as_array().unwrap();
        let indices: Vec<_> =
            train.iter().map(|lane| lane["shard_index"].as_u64().unwrap()).collect();
        assert_eq!(indices, [0, 2]);

        let observed = train[0]["observed"].as_array().unwrap();
        assert!(observed.len() > 1);
        let boundary = if singleton_index == 0 { 1 } else { observed.len() };
        assert_eq!(train[0]["segment_starts"], json!([boundary]));
        assert_eq!(observed.first().unwrap().as_bool(), Some(expected_edges[0]));
        assert_eq!(observed.last().unwrap().as_bool(), Some(expected_edges[1]));
        assert!(observed.iter().any(|flag| flag.as_bool() == Some(true)));

        let checkpoint = pilot.into_private_checkpoint();
        let packed: Value = serde_json::from_slice(&checkpoint.manifest).unwrap();
        let record = &packed["shards"][0]["records"][singleton_index];
        assert_eq!(record["id"], SHORT);
        assert_eq!(record["tokens"], 1);

        fixture.plan.shards[0].records.swap(0, 1);
    }
}
