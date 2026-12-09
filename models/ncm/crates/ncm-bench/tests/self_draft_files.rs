//! The files `ncm-train self-draft` writes are the files `ncm-bench predict` reads: the rounds
//! file parses as [`SelfDraftRounds`] (with the adapter's rank), the histogram file as N2b's
//! [`Histograms`], both from the same report.

use ncm_bench::predict::{Histograms, SelfDraftRounds};
use ncm_model::hybrid::BlockStats;
use ncm_train::eval::decode::SelfDraftReport;
use serde_json::json;

#[test]
fn the_self_draft_files_read_back_by_predict() {
    let block =
        |rounds: Vec<(usize, usize)>| BlockStats { draft_rounds: rounds, ..BlockStats::default() };
    let stats = vec![block(vec![(0, 3), (4, 6), (7, 8)]), block(vec![(0, 8)])];
    let report = SelfDraftReport::from_stats(&stats, 8, 16, 0.0).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let rounds_file = dir.path().join("rounds.json");
    let hist_file = dir.path().join("histogram.json");
    std::fs::write(&rounds_file, serde_json::to_vec(&report.histogram_json()).unwrap()).unwrap();
    std::fs::write(
        &hist_file,
        serde_json::to_vec(&json!({ "block": report.block, "first": report.first })).unwrap(),
    )
    .unwrap();

    let read = |p: &std::path::Path| -> serde_json::Value {
        serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
    };
    let rounds = SelfDraftRounds::from_json(&read(&rounds_file)).unwrap();
    assert_eq!(rounds.block, 8);
    assert_eq!(rounds.draft_rank, Some(16));
    assert_eq!(rounds.blocks, vec![vec![(0, 3), (4, 6), (7, 8)], vec![(0, 8)]]);
    assert!((rounds.mean_accepted_drafts() - report.mean_accepted_drafts).abs() < 1e-12);
    assert!((rounds.mean_accepted() - report.mean_accepted).abs() < 1e-12);
    let hist = Histograms::from_json(&read(&hist_file)).unwrap();
    assert_eq!(hist.block, 8);
    assert_eq!(hist.first.iter().sum::<f64>(), 2.0);
    assert!(hist.second.is_none(), "a self-draft histogram has no second pass");
    // The rounds file is also a valid N2b `first`-only histogram.
    assert!(Histograms::from_json(&read(&rounds_file)).is_ok());
}
