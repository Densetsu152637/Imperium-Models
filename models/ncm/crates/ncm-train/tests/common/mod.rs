//! Checks shared by the decode-metrics tests.

use ncm_train::eval::decode::{DecodeConfig, DecodeReport};

pub fn check_cells(report: &DecodeReport, cfg: &DecodeConfig, windows: usize, l: usize) {
    let cells = cfg.modes.len() * cfg.temperatures.len() * cfg.zsources.len();
    assert_eq!(report.cells.len(), cells);
    for c in &report.cells {
        let key = c.key();
        let blocks = (windows * cfg.reply_blocks) as u64;
        assert_eq!(c.blocks, blocks, "{key}");
        assert_eq!(c.first.len(), l + 1, "{key}");
        assert_eq!(c.first.iter().sum::<u64>(), blocks, "{key}: the first pass sees every block");
        assert!((0.0..=l as f64).contains(&c.mean_accepted), "{key}: {}", c.mean_accepted);
        let weighted: u64 = c.first.iter().enumerate().map(|(a, n)| a as u64 * n).sum();
        assert!((c.mean_accepted - weighted as f64 / blocks as f64).abs() < 1e-12, "{key}");
        assert!((c.whole_block_share - c.first[l] as f64 / blocks as f64).abs() < 1e-12);
        // A rejection at `a` with at least `redecode_min` positions left re-decodes, so its
        // second-pass row holds exactly those blocks; a whole block and a late rejection none.
        for a in 0..l {
            let left = l - a - 1;
            let row: u64 = c.second[a].iter().sum();
            let expect = if left >= cfg.redecode_min && left > 0 { c.first[a] } else { 0 };
            assert_eq!(row, expect, "{key}: second-pass row {a}");
            assert_eq!(c.second[a].len(), left + 1, "{key}");
        }
        let redecoded: u64 = c.second.iter().flatten().sum();
        assert!((c.redecode_share - redecoded as f64 / blocks as f64).abs() < 1e-12, "{key}");
        let marginal = c.second_by_position();
        assert_eq!(marginal.iter().sum::<u64>(), redecoded, "{key}");
        // The file `ncm-bench predict --histogram` reads.
        let j = c.histogram_json();
        assert_eq!(j["block"], l);
        assert_eq!(j["first"].as_array().unwrap().len(), l + 1);
        if c.zsource == ncm_train::eval::decode::ZSource::Teacher {
            assert!(j.get("second").is_none(), "{key}: a teacher cell prices no second pass");
        } else {
            assert_eq!(j["second"].as_array().unwrap().len(), l);
        }
    }
}
