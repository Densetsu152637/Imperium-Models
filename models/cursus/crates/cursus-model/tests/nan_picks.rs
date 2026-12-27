//! Token picks from NaN logits: a valid index, and a note that the runtime turns into an error.

use burn::tensor::{Device, Tensor, TensorData};
use cursus_model::fused::argmax_last;
use cursus_model::nan_picks;

fn pick(rows: &[[f32; 3]]) -> Vec<i64> {
    let data = TensorData::new(rows.concat(), [rows.len(), 3]);
    let picked = argmax_last(Tensor::<2>::from_data(data, &Device::flex()));
    picked.into_data().convert::<i64>().try_to_vec().unwrap()
}

#[test]
fn a_nan_is_noted_once_and_the_pick_stays_in_range() {
    let device = Device::flex();
    assert_eq!(pick(&[[0.0, 2.0, 1.0], [f32::NEG_INFINITY; 3]])[0], 1);
    assert!(!nan_picks::take(&device), "finite and masked logits are not reported");
    for row in [[f32::NAN; 3], [0.0, f32::NAN, 1.0]] {
        assert!((0..3).contains(&pick(&[row])[0]));
        assert!(nan_picks::take(&device));
        assert!(!nan_picks::take(&device), "taking clears the note");
    }
    nan_picks::note_host(&[1.0, 2.0]);
    assert!(!nan_picks::take(&device));
    nan_picks::note_host(&[1.0, f32::NAN]);
    assert!(nan_picks::take(&device));
}

/// The CUDA kernels cannot run here, so this reads their source: no index a kernel starts from
/// may lie outside the row and reach its output, since an unchecked lookup consumes it.
#[test]
fn the_pick_kernels_never_write_a_sentinel() {
    let argmax = include_str!("../src/kernels/argmax.rs");
    assert!(argmax.contains("let mut at = u32::new(0);") && !argmax.contains("u32::MAX"));
    let sample = include_str!("../src/sample.rs");
    let write = sample.find("out[row] = i32::cast_from(pick);").expect("the output write");
    let guard = "let pick = select(pick == u32::new(0x7FFF_FFFF), u32::new(0), pick);";
    assert!(sample[..write].trim_end().ends_with(guard), "the sentinel is replaced just before");
    assert_eq!(sample.matches("out[row] =").count(), 1);
}
