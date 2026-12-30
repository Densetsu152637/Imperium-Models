use crate::{
    Error, Result,
    accounting::JOURNAL_LIMIT,
    arms::{ArmOptions, selected::SelectedRun},
    ledger::MemoryLedger,
    parameters::shapes,
};

use super::{super::resources::Bytes, CheckedSelectedCase, SelectedCudaPhases};

mod draft;
mod geometry;

use self::geometry::{Geometry, ParameterPeak, add, product, sum};

pub(super) fn frame_bytes(case: &CheckedSelectedCase) -> Result<u64> {
    let plan = &case.plan;
    let selected = plan.selected.as_deref().ok_or(Error::Invalid("no arm selected"))?;
    let [batch, tokens] = case.shape;
    let dense = MemoryLedger::calculate(plan.run().arm(case.arm), batch, tokens)?;
    // Preserve the existing CPU frame, selected export and draft sidecar reservation.
    Ok(selected.cpu_ledger(plan, dense, case.shape)?.save)
}

pub(super) fn forecast(case: &CheckedSelectedCase, frame: u64) -> Result<SelectedCudaPhases> {
    let plan = &case.plan;
    let selected = plan.selected.as_deref().ok_or(Error::Invalid("no arm selected"))?;
    let arm = plan.run().arm(case.arm);
    let geometry = Geometry::new(&arm.model, case.shape)?;
    let dense = ParameterPeak::new(
        shapes(&arm.model)?
            .iter()
            .map(|(name, dims)| (dims.as_slice(), arm.mask.selection.contains(name))),
    )?;
    let architecture = Architecture::new(selected, &geometry, plan.run().accumulation)?;
    let evaluation = (case.schedule.evaluations != 0)
        .then(|| {
            let options =
                if selected.draft.is_some() { None } else { Some(&selected.arm_spec()?.options) };
            geometry.evaluation(options)
        })
        .transpose()?;
    let side = selected.inventory(&arm.model);
    let extra =
        ParameterPeak::new(side.values().map(|dims| (dims.as_slice(), architecture.side_active)))?;
    let draft = draft::Draft::new(selected)?;
    if case.schedule.exports != 0 && selected.draft.is_none() {
        crate::arms::check_export_header(&selected.manifest, selected.arm_spec()?)?;
    }
    let storage = sum(&[
        product(&[2, frame])?,
        3 * JOURNAL_LIMIT,
        32,
        product(&[case.schedule.exports, frame])?,
    ])?;
    // One stage lease per partition with the stream buffer. The two decoded copies
    // cover the trainer's retained log and a reopened journal beside the byte buffers.
    // Two stage lane tables each hold a 64-bit Box pointer and length per shard.
    let stage_tables = product(&[32, plan.input().token_shards.len() as u64])?;
    let host_base = sum(&[
        plan.input_residency()?,
        stage_tables,
        selected.metadata_bytes,
        5 * JOURNAL_LIMIT,
        product(&[case.schedule.captures, frame])?,
    ])?;
    let common = Footprint {
        dense,
        extra,
        draft,
        host_base,
        storage,
        frame,
        geometry,
        architecture,
        evaluation,
    };
    common.phases(case)
}

struct Architecture {
    device_graph: u64,
    host_trace: u64,
    side_active: bool,
}

impl Architecture {
    fn new(selected: &SelectedRun, geometry: &Geometry<'_>, accumulation: usize) -> Result<Self> {
        if selected.draft.is_some() {
            let (device, host) = geometry.rotary(geometry.tokens, 1)?;
            return Ok(Self {
                device_graph: add(geometry.dense_graph()?, device)?,
                host_trace: host,
                side_active: false,
            });
        }
        let spec = selected.arm_spec()?;
        let adaptive = matches!(spec.options, ArmOptions::AdaptiveHalting { .. });
        // The validated controls preserve their matched compute even when the side
        // gradient is disconnected. Earlier delayed sums may survive inactive batches.
        let side_active = spec.side_gradients(true);
        let (device_graph, host_graph) = geometry.arm_graph(&spec.options, selected.positions())?;
        let positions = geometry.positions;
        let layers = geometry.layers;
        // Original/staged/restored cache handles and source trace at one token.
        let cache = product(&[positions, layers, 1_024])?;
        let trace = product(&[layers, 2_048, add(geometry.keys, 1)?])?;
        let host_trace = if adaptive {
            let microbatches = accumulation as u64;
            let scorer = product(&[64, add(geometry.width, 1)?])?;
            let exits = product(&[positions, 512, add(microbatches, 1)?])?;
            sum(&[cache, trace, scorer, exits, product(&[microbatches, 160])?])?
        } else {
            add(cache, trace)?
        };
        Ok(Self { device_graph, host_trace: add(host_trace, host_graph)?, side_active })
    }
}

struct Footprint<'a> {
    dense: ParameterPeak,
    extra: ParameterPeak,
    draft: Option<draft::Draft>,
    host_base: u64,
    storage: u64,
    frame: u64,
    geometry: Geometry<'a>,
    architecture: Architecture,
    evaluation: Option<(u64, u64)>,
}

impl Footprint<'_> {
    fn phase(&self, device: u64, host_extra: u64) -> Result<Bytes> {
        Ok(Bytes { device, host: add(self.host_base, host_extra)?, storage: self.storage })
    }

    fn phases(&self, case: &CheckedSelectedCase) -> Result<SelectedCudaPhases> {
        let accumulated = case.plan.run().accumulation > 1;
        let (transfer_device, transfer_host) = self.geometry.transfers()?;
        let draft_held = self.draft.as_ref().map_or(Ok(0), |draft| draft.held(accumulated))?;
        let draft_blobs = self.draft.as_ref().map_or(Ok(0), |draft| product(&[3, draft.blob]))?;
        let largest = self.dense.wire_largest.max(self.extra.wire_largest);
        let staging = add(product(&[3, largest])?, 16_384)?;
        let batch_host = sum(&[self.architecture.host_trace, transfer_host, draft_blobs])?;
        let backward = self.phase(
            sum(&[
                self.dense.backward(accumulated)?,
                if self.architecture.side_active {
                    self.extra.backward(accumulated)?
                } else {
                    self.extra.native
                },
                self.architecture.device_graph,
                transfer_device,
                draft_held,
            ])?,
            batch_host,
        )?;
        let update = self.phase(
            sum(&[
                self.dense.update()?,
                if self.architecture.side_active {
                    self.extra.update()?
                } else {
                    self.extra.native
                },
                self.draft.as_ref().map_or(Ok(0), draft::Draft::update)?,
            ])?,
            add(batch_host, staging)?,
        )?;
        let start = self.phase(
            sum(&[
                self.dense.native,
                self.dense.flat,
                self.dense.largest,
                self.extra.native,
                draft_held,
            ])?,
            add(staging, draft_blobs)?,
        )?;
        let export = if case.schedule.exports != 0 { product(&[2, self.frame])? } else { 0 };
        let capture_or_publish = self.phase(
            sum(&[
                self.dense.publication()?,
                self.extra.publication()?,
                self.draft.as_ref().map_or(Ok(0), draft::Draft::publication)?,
            ])?,
            sum(&[self.frame, staging, draft_blobs, export])?,
        )?;
        let restore = (case.schedule.resumes != 0)
            .then(|| {
                self.phase(
                    sum(&[
                        self.dense.restore()?,
                        self.extra.restore()?,
                        self.draft.as_ref().map_or(Ok(0), draft::Draft::restore)?,
                    ])?,
                    sum(&[self.frame, staging, draft_blobs])?,
                )
            })
            .transpose()?;
        let evaluate = self
            .evaluation
            .map(|(device, host)| {
                self.phase(
                    sum(&[
                        self.dense.resident()?,
                        self.extra.resident()?,
                        draft_held,
                        device,
                        transfer_device,
                    ])?,
                    add(batch_host, host)?,
                )
            })
            .transpose()?;
        let draft =
            self.draft.as_ref().map(|draft| draft.forecast(case, self, batch_host)).transpose()?;
        Ok(SelectedCudaPhases {
            start,
            backward,
            update,
            draft,
            evaluate,
            capture_or_publish,
            restore,
        })
    }
}

#[cfg(test)]
mod tests {
    use cursus_model::looped::{LoopConfig, MiddleWeights};

    use super::{Geometry, ParameterPeak, shapes};
    use crate::ledger::dense_250m;

    #[test]
    fn selected_cuda_full_f32_250m_exceeds_training_envelope_before_allocation() {
        let config = LoopConfig {
            vocab: 32_000,
            width: 1_536,
            heads: 24,
            kv_heads: 8,
            head_dim: 64,
            ff: 13_056,
            middle_passes: 4,
            middle_weights: MiddleWeights::Shared,
            window: None,
            rope_base: 10_000_000.0,
            rope_scale: 1.0,
            norm_eps: 1e-5,
        };
        let geometry = Geometry::new(&config, [1, 512]).unwrap();
        let stabilized = dense_250m().unwrap();
        assert_eq!(geometry.layers, 6);
        // Two independently rounded 512 x 64 x F32 tables. Host retains one bounce each.
        assert_eq!(geometry.rotary(512, 1).unwrap(), (262_144, 524_288));
        assert_eq!(stabilized.baseline.weights, 248_523_264);
        // Tied embedding, three stored blocks, final RMS. Six applications still keep
        // the complete padded backward graph. These payloads align without pitch loss.
        let parameters = shapes(&config).unwrap();
        let all =
            ParameterPeak::new(parameters.values().map(|shape| (shape.as_slice(), true))).unwrap();
        let narrow = ParameterPeak::new(
            parameters.iter().map(|(name, shape)| (shape.as_slice(), name == "norm.gamma")),
        )
        .unwrap();
        assert_eq!(all.native, 994_093_056);
        assert_eq!(all.update().unwrap(), 17_893_675_008);
        assert!(all.update().unwrap() > 16 * 1024 * 1024 * 1024, "full F32 update exceeds 16 GiB");
        assert_eq!(narrow.trainable, 6_144);
        assert_eq!(narrow.update().unwrap(), 3_976_458_240);
        // The next microbatch retains a complete dense accumulation plus a rematerialized sum.
        assert_eq!(
            all.backward(true).unwrap() - all.backward(false).unwrap(),
            narrow.backward(true).unwrap() - narrow.backward(false).unwrap()
        );
        assert_eq!(narrow.backward(true).unwrap() - narrow.backward(false).unwrap(), 1_190_701_056);
        assert!(geometry.dense_graph().unwrap() > geometry.forward_cache().unwrap());
    }
}
