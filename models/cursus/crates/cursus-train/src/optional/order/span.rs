use super::{AMBIGUOUS_STARTS, PairTable, SPAN, TableKind, table::coordinate};

// The historical earlier position-pooling operators. Only their joint row space matters.
const EARLY_LEVELS: [usize; 5] = [1, 2, 4, 8, 12];

pub(super) fn basis() -> Vec<[f64; SPAN]> {
    let mut basis: Vec<[f64; SPAN]> = Vec::new();
    for bins in EARLY_LEVELS {
        for bin in 0..bins {
            let lo = bin * SPAN / bins;
            let hi = ((bin + 1) * SPAN).div_ceil(bins);
            let mut row = [0.0; SPAN];
            row[lo..hi].fill(1.0);
            for unit in &basis {
                let dot = row.iter().zip(unit).map(|(x, y)| x * y).sum::<f64>();
                for (x, y) in row.iter_mut().zip(unit) {
                    *x -= dot * y;
                }
            }
            let norm = row.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 1e-10 {
                row.iter_mut().for_each(|x| *x /= norm);
                basis.push(row);
            }
        }
    }
    basis
}

fn remove_early(rows: &[f32], width: usize, basis: &[[f64; SPAN]]) -> Vec<f64> {
    let mut residual: Vec<_> = rows.iter().map(|&value| f64::from(value)).collect();
    for unit in basis {
        for column in 0..width {
            let dot: f64 = rows
                .chunks_exact(width)
                .zip(unit)
                .map(|(row, weight)| f64::from(row[column]) * weight)
                .sum();
            for (row, weight) in residual.chunks_exact_mut(width).zip(unit) {
                row[column] -= dot * weight;
            }
        }
    }
    residual
}

pub(super) fn pairs(
    table: &PairTable,
    rows: &[f32],
    basis: &[[f64; SPAN]],
    permute: bool,
) -> Vec<f32> {
    let width = table.width;
    let residual = remove_early(rows, width, basis);
    let mut values = Vec::with_capacity(SPAN * width);
    for (pair, input) in residual.chunks_exact(width * 2).enumerate() {
        let (a, b) = input.split_at(width);
        let sign = if table.kind == TableKind::Signed && AMBIGUOUS_STARTS.contains(&(2 * pair)) {
            -1.0
        } else {
            1.0
        };
        let mut query = vec![0.0; width];
        for (i, (a, b)) in a.iter().zip(b).enumerate() {
            let (column, direction) = coordinate(width, i, permute);
            query[column] = direction * (a + sign * b) * 0.5;
        }
        let code = table.code(&query, permute);
        values.extend(code.iter().map(|&value| value as f32));
        values.extend(code.iter().map(|&value| (sign * value) as f32));
    }
    values
}

pub(super) fn signed_halves(rows: &[f32], width: usize) -> Vec<f32> {
    let scale = (SPAN as f64).sqrt();
    let cue: Vec<_> = (0..width)
        .map(|column| {
            let total: f64 =
                rows.chunks_exact(width)
                    .enumerate()
                    .map(|(i, row)| {
                        if i < SPAN / 2 { f64::from(row[column]) } else { -f64::from(row[column]) }
                    })
                    .sum();
            (total / scale) as f32
        })
        .collect();
    cue.repeat(SPAN)
}
