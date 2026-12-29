use std::collections::BTreeSet;
use std::io::Read;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::{
    Error, Result,
    arms::{
        SelectedInputs,
        selected::{CpuLayout, SelectedRun},
    },
    manifest::{ArmId, InputManifest, Origin, Partition, RunManifest, Source, Stage, sha256},
};

#[cfg(test)]
use crate::cpu_fit_control::{Fault, active};

mod receipt;
mod staging;

use receipt::EvidenceReceipt;
pub use receipt::OpenTextPins;
#[cfg(test)]
pub(crate) use receipt::digest as test_evidence_digest;
pub(crate) use staging::StageEvent;

pub(crate) const SELECTED_RECEIPT_METADATA_UNITS: usize = 12;

/// Independent pins supplied by the operator rather than the presented run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ManifestPins {
    pub run_sha256: String,
    pub protocol_sha256: String,
    pub exclusion_sha256: String,
    pub preregistration_sha256: String,
    pub receipt_sha256: String,
    pub evidence_sha256: String,
    pub checker_revision: String,
    pub code_revision: String,
    pub control_sha256: String,
    pub input_sha256: String,
    /// Independent checker and builder evidence. Renewing the run envelope does not renew this pin.
    pub checked_input_sha256: String,
    pub open_text: Option<OpenTextPins>,
}

/// The receipt's expected digest is provided by the independent clearance store.
#[derive(Clone, Copy)]
pub struct TrustedGrant<'a> {
    pub bytes: &'a [u8],
    pub expected_sha256: &'a str,
}

/// A borrowed snapshot obtained from the independently operated authority provider.
#[derive(Clone, Copy)]
pub struct Authority<'a> {
    pub pins: &'a ManifestPins,
    pub grants: &'a [TrustedGrant<'a>],
    pub now_unix: u64,
}

/// Provides fresh independent approvals and revocations without touching input or device state.
pub trait AuthorityProvider {
    /// Returns a fresh snapshot. Any resolution error refuses the operation.
    fn current(&self) -> Result<Authority<'_>>;
}

#[cfg(test)]
impl AuthorityProvider for Authority<'_> {
    fn current(&self) -> Result<Authority<'_>> {
        Ok(*self)
    }
}

impl Authority<'_> {
    pub(crate) fn time(self, stage: Stage) -> Result<u64> {
        if stage == Stage::Synthetic && cfg!(test) {
            return Ok(self.now_unix);
        }
        let wall = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| Error::Admission("invalid trusted clock"))?;
        Ok(self.now_unix.max(wall.as_secs()))
    }
}

/// Separately granted use and its sealed partition.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Purpose {
    Train,
    Tune,
    Tokenizer,
    Evaluate,
}

impl Purpose {
    pub(crate) fn partition(self) -> Partition {
        match self {
            Self::Train | Self::Tokenizer => Partition::Train,
            Self::Tune | Self::Evaluate => Partition::Development,
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(deny_unknown_fields)]
/// One permitted purpose and its specific partition.
pub struct GrantUse {
    pub purpose: Purpose,
    pub partition: Partition,
}

/// Current consent and independently verified provenance for one exact input.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GrantRecord {
    pub version: u32,
    pub id: String,
    pub stage: Stage,
    pub expires_unix: u64,
    pub receipt_sha256: String,
    pub evidence_sha256: String,
    pub exclusion_sha256: String,
    pub input_sha256: String,
    pub sources: Vec<Source>,
    pub uses: Vec<GrantUse>,
}

/// A matched run, input and receipt; selection and sampling also require current authority.
#[derive(Clone)]
pub struct Plan {
    run: Arc<RunManifest>,
    input: Arc<InputManifest>,
    digest: String,
    checked_input_sha256: String,
    open_text: Option<OpenTextPins>,
    cpu_layout: Option<CpuLayout>,
    pub(crate) selected: Option<Arc<SelectedRun>>,
}

/// In-memory immutable staging. Trainer reads serve only the verified bytes of selected ranges.
pub struct StagedShards {
    plan_sha256: String,
    purpose: Purpose,
    shards: Vec<Option<Box<[u8]>>>,
    _lease: Option<Arc<()>>,
    cpu_restricted: bool,
}

impl StagedShards {
    pub(crate) fn retain_for_session(&mut self, lease: Arc<()>, cpu_restricted: bool) {
        self._lease = Some(lease);
        self.cpu_restricted = cpu_restricted;
    }

    pub(crate) fn session_lease(&self) -> Option<&Arc<()>> {
        self._lease.as_ref()
    }
}

pub(crate) struct SampleSource<'a> {
    pub(crate) staged: &'a StagedShards,
    pub(crate) cpu_lease: Option<&'a std::sync::Weak<()>>,
}

impl<'a> From<&'a StagedShards> for SampleSource<'a> {
    fn from(staged: &'a StagedShards) -> Self {
        Self { staged, cpu_lease: None }
    }
}

impl Plan {
    /// Parses and cross-checks the exact N-EVIDENCE receipt against its run and shard manifest.
    pub fn parse(run_bytes: &[u8], input_bytes: &[u8], receipt_bytes: &[u8]) -> Result<Self> {
        let run = RunManifest::parse(run_bytes)?;
        let input = InputManifest::parse(input_bytes)?;
        let receipt: EvidenceReceipt = serde_json::from_slice(receipt_bytes)?;
        if run.input_sha256 != sha256(input_bytes)
            || run.receipt_sha256 != sha256(receipt_bytes)
            || run.control_sha256 != input.control_sha256
            || run.tokenizer != input.tokenizer
            || run.shards != input.token_shards
            || input
                .token_shards
                .iter()
                .any(|shard| (shard.range.end - shard.range.start) / 4 > run.trial.length)
        {
            return Err(Error::Admission("run and input identities differ"));
        }
        let open_text = receipt.check(&run, &input)?;
        let checked_input_sha256 = receipt::checked_input(&run.evidence_sha256, &input)?;
        Ok(Self {
            run: Arc::new(run),
            input: Arc::new(input),
            digest: sha256(run_bytes),
            checked_input_sha256,
            open_text,
            cpu_layout: None,
            selected: None,
        })
    }

    /// Attaches the checked producer preregistration and positions for CPU-only FIT.
    ///
    /// The plan retains only the result of the bounded compatibility check. CPU-only
    /// start and resume refuse independently pinned layouts the dense kernel cannot use.
    pub fn with_cpu_layout(&self, preregistration: &[u8], positions: &[u8]) -> Result<Self> {
        let cpu_layout = CpuLayout::parse(self, preregistration, positions)?;
        Ok(Self { cpu_layout: Some(cpu_layout), ..self.clone() })
    }

    pub(crate) fn require_cpu_layout(&self) -> Result<()> {
        #[cfg(test)]
        if self.cpu_layout.is_none() && active(Fault::MissingLayout) {
            return Ok(());
        }
        match self.cpu_layout {
            Some(CpuLayout::Compatible) => Ok(()),
            Some(CpuLayout::Unsupported(reason)) => Err(Error::Admission(reason)),
            None => Err(Error::Admission("CPU FIT requires checked producer positions")),
        }
    }

    pub(crate) fn with_selection(&self, inputs: SelectedInputs<'_>) -> Result<Self> {
        let selected = SelectedRun::parse(self, inputs)?;
        Ok(Self { selected: Some(Arc::new(selected)), ..self.clone() })
    }

    pub(crate) fn shared_run(&self) -> Arc<RunManifest> {
        Arc::clone(&self.run)
    }

    pub(crate) fn checked_input_sha256(&self) -> &str {
        &self.checked_input_sha256
    }

    pub(crate) fn step_receipt_units(&self, [batch, tokens]: [usize; 2]) -> Result<usize> {
        let lanes = batch.min(self.training_shards().count());
        let adaptive = match &self.selected {
            Some(selected) => selected.has_adaptive_receipts()?,
            None => false,
        };
        // Each adaptive exit has at most a 256-byte compact JSON representation.
        let units_per_lane =
            if adaptive { tokens.checked_mul(2).and_then(|n| n.checked_add(1)) } else { Some(1) };
        units_per_lane
            .and_then(|units| units.checked_mul(lanes))
            .and_then(|units| units.checked_mul(self.run.accumulation))
            .and_then(|units| {
                let overhead =
                    self.selected.as_ref().map_or(0, |_| SELECTED_RECEIPT_METADATA_UNITS);
                units.checked_add(overhead)
            })
            .ok_or(Error::Stop(crate::state::StopReason::Resource))
    }

    pub(crate) fn journal_digest(&self) -> &str {
        self.selected.as_ref().map_or(self.digest(), |selected| &selected.digest)
    }

    /// Returns the exact approved run configuration for this plan.
    pub fn run(&self) -> &RunManifest {
        &self.run
    }
    /// Returns the checked input description without reading source bytes.
    pub fn input(&self) -> &InputManifest {
        &self.input
    }
    /// SHA-256 identity of the exact raw run manifest.
    pub fn digest(&self) -> &str {
        &self.digest
    }

    /// Validates all presented grant IDs and the exact stage, ancestry and intended use.
    pub fn authorize(&self, authority: &dyn AuthorityProvider, purpose: Purpose) -> Result<()> {
        self.authorized_time(authority, purpose).map(|_| ())
    }

    pub(crate) fn authorized_time(
        &self,
        authority: &dyn AuthorityProvider,
        purpose: Purpose,
    ) -> Result<u64> {
        let authority = authority.current()?;
        self.check_pins(authority.pins)?;
        if (self.run.stage == Stage::Synthetic && !cfg!(test))
            || (self.run.stage != Stage::Synthetic
                && self
                    .input
                    .sources
                    .iter()
                    .any(|source| source.origin == Origin::IndependentSynthetic))
        {
            return Err(Error::Admission("synthetic grants are restricted to test builds"));
        }
        if !self.input.token_shards.iter().any(|shard| shard.partition == purpose.partition()) {
            return Err(Error::Admission("no shard for the requested partition"));
        }
        let now = authority.time(self.run.stage)?;
        let mut seen = BTreeSet::new();
        let mut allows_use = false;
        for candidate in authority.grants {
            if sha256(candidate.bytes) != candidate.expected_sha256 {
                return Err(Error::Admission("untrusted grant bytes"));
            }
            let grant: GrantRecord = serde_json::from_slice(candidate.bytes)?;
            allows_use |= self.check_grant(&grant, now, purpose)?;
            if !seen.insert(grant.id) {
                return Err(Error::Admission("duplicate grant ID"));
            }
        }
        if !allows_use
            || seen.len() != self.run.grant_ids.len()
            || self.run.grant_ids.iter().any(|id| !seen.contains(id))
        {
            return Err(Error::Admission("required grant or separate permission is absent"));
        }
        Ok(now)
    }

    fn check_pins(&self, pins: &ManifestPins) -> Result<()> {
        if pins.checked_input_sha256 != self.checked_input_sha256 {
            return Err(Error::Admission("independently checked input binding differs"));
        }
        let run = &self.run;
        if pins.run_sha256 != self.digest
            || pins.protocol_sha256 != run.protocol_sha256
            || pins.input_sha256 != run.input_sha256
            || pins.exclusion_sha256 != run.exclusion_sha256
            || pins.receipt_sha256 != run.receipt_sha256
            || pins.evidence_sha256 != run.evidence_sha256
            || pins.open_text != self.open_text
            || pins.preregistration_sha256 != run.preregistration_sha256
            || pins.checker_revision != run.checker_revision
            || pins.control_sha256 != run.control_sha256
            || pins.code_revision != run.code_revision
        {
            return Err(Error::Admission("independent manifest pins differ"));
        }
        Ok(())
    }

    fn check_grant(&self, grant: &GrantRecord, now: u64, purpose: Purpose) -> Result<bool> {
        if grant.version != 1
            || grant.stage != self.run.stage
            || grant.expires_unix <= now
            || grant.receipt_sha256 != self.run.receipt_sha256
            || grant.evidence_sha256 != self.run.evidence_sha256
            || grant.exclusion_sha256 != self.run.exclusion_sha256
            || grant.input_sha256 != self.run.input_sha256
            || grant.sources != self.input.sources
            || grant.uses.is_empty()
            || grant.uses.iter().any(|entry| entry.partition != entry.purpose.partition())
            || grant.uses.iter().collect::<BTreeSet<_>>().len() != grant.uses.len()
        {
            return Err(Error::Admission("grant identity, provenance, stage or validity differs"));
        }
        Ok(grant.uses.contains(&GrantUse { purpose, partition: purpose.partition() }))
    }

    /// Authorizes metadata before calling a separately approved, content-addressed staging reader.
    /// The reader supplies a complete immutable object by digest. It resolves no paths from the
    /// manifest. The trainer verifies the object before exposing any sample bytes.
    #[cfg(test)]
    pub(crate) fn stage<R: Read>(
        &self,
        authority: &dyn AuthorityProvider,
        purpose: Purpose,
        open: impl FnMut(&str, usize) -> std::io::Result<R>,
    ) -> Result<StagedShards> {
        self.stage_metered(authority, purpose, open, |_| Ok(()))
    }

    pub(crate) fn stage_metered<R: Read>(
        &self,
        authority: &dyn AuthorityProvider,
        purpose: Purpose,
        mut open: impl FnMut(&str, usize) -> std::io::Result<R>,
        mut meter: impl FnMut(StageEvent) -> Result<()>,
    ) -> Result<StagedShards> {
        self.authorize(authority, purpose)?;
        let chosen =
            || self.input.token_shards.iter().filter(|s| s.partition == purpose.partition());
        let resident = staging::resident_bytes(chosen())?;
        if ArmId::ALL.into_iter().any(|arm| {
            let budget = self.run.budget(arm);
            resident > budget.host_bytes || chosen().any(|s| s.bytes as u64 > budget.ssd_bytes)
        }) {
            return Err(Error::Admission("input staging exceeds an arm resource ceiling"));
        }
        let mut shards = Vec::with_capacity(self.input.token_shards.len());
        for shard in &self.input.token_shards {
            if shard.partition != purpose.partition() {
                shards.push(None);
                continue;
            }
            self.authorize(authority, purpose)?;
            meter(StageEvent::Boundary)?;
            let reader = open(&shard.sha256, shard.bytes)?;
            self.authorize(authority, purpose)?;
            meter(StageEvent::Boundary)?;
            let bytes = staging::retain(shard, reader, |event| {
                if matches!(event, StageEvent::Boundary) {
                    self.authorize(authority, purpose)?;
                }
                meter(event)
            })?;
            shards.push(Some(bytes));
        }
        self.authorize(authority, purpose)?;
        Ok(StagedShards {
            plan_sha256: self.journal_digest().into(),
            purpose,
            shards,
            _lease: None,
            cpu_restricted: false,
        })
    }

    /// Rechecks independent identity and use before releasing one exact range.
    #[cfg(test)]
    pub(crate) fn sample<T>(
        &self,
        authority: &dyn AuthorityProvider,
        purpose: Purpose,
        staged: &StagedShards,
        index: usize,
        read: impl FnOnce(&[u8]) -> T,
    ) -> Result<T> {
        self.sample_metered(authority, purpose, staged.into(), index, || Ok(()), read)
    }

    /// Releases a retained range only after the live fit boundary.
    pub(crate) fn sample_metered<T>(
        &self,
        authority: &dyn AuthorityProvider,
        purpose: Purpose,
        source: SampleSource<'_>,
        index: usize,
        before_release: impl FnOnce() -> Result<()>,
        read: impl FnOnce(&[u8]) -> T,
    ) -> Result<T> {
        let SampleSource { staged, cpu_lease } = source;
        let restricted = staged.cpu_restricted
            && !staged
                .session_lease()
                .zip(cpu_lease)
                .is_some_and(|(origin, consumer)| consumer.ptr_eq(&Arc::downgrade(origin)));
        #[cfg(test)]
        let relaxed = if cpu_lease.is_some() {
            active(Fault::CrossSession)
        } else {
            active(Fault::LegacyStaging)
        };
        #[cfg(test)]
        let restricted = if restricted && relaxed {
            crate::cpu_fit_control::record_boundary(if cpu_lease.is_some() {
                Fault::CrossSession
            } else {
                Fault::LegacyStaging
            });
            false
        } else {
            restricted
        };
        if restricted {
            return Err(Error::Admission("CPU FIT staging belongs to another session"));
        }
        self.authorize(authority, purpose)?;
        if staged.plan_sha256 != self.journal_digest() || staged.purpose != purpose {
            return Err(Error::Admission("staged plan or purpose differs"));
        }
        let bytes = staged
            .shards
            .get(index)
            .and_then(Option::as_deref)
            .ok_or(Error::Admission("the selected shard does not belong to this partition"))?;
        before_release()?;
        Ok(read(bytes))
    }

    pub(crate) fn input_residency(&self) -> Result<u64> {
        staging::resident_bytes(self.input.token_shards.iter())
    }

    pub(crate) fn training_shards(&self) -> impl Iterator<Item = usize> + '_ {
        self.input
            .token_shards
            .iter()
            .enumerate()
            .filter_map(|(index, shard)| (shard.partition == Partition::Train).then_some(index))
    }
}
