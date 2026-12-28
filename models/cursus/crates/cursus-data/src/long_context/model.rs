//! Input declarations and authority taken from the caller's separate records.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{invalid, sha256};
use crate::error::Result;

/// A family is assigned to one partition before its material or packing is read.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Partition {
    Training,
    Development,
    Confirmation,
    Final,
}

/// Independent lineages that must stay together across versions and renamed copies.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Family {
    pub partition: Partition,
    pub repository: Option<String>,
    pub template: Option<String>,
    pub near_duplicate: Option<String>,
}

/// Origin is retained even when the material has been assembled or transformed.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    IndependentHuman,
    IndependentSynthetic,
    OpenModelCorpus,
    ModelWritten,
    TeacherOutput,
    DistillationTarget,
    Ratio,
    LegacyEmperor,
    TokenEra,
    Unknown,
}

/// The expected exact UTF-8 content, including physical LF-delimited row count.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ContentPin {
    pub sha256: String,
    pub bytes: u64,
    pub rows: u64,
}

/// A portable local path and the byte identity that its grant covers.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LocalFile {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
}

/// The only supported source-to-document operations. Both preserve input order.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Join {
    Verbatim,
    LineFeed,
}

/// Local UTF-8 bytes or a reproducible transformation over identified inputs.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Storage {
    File { path: String, inputs: Vec<String> },
    Concatenate { parts: Vec<String>, join: Join },
}

impl Storage {
    pub(super) fn inputs(&self) -> &[String] {
        match self {
            Self::File { inputs, .. } => inputs,
            Self::Concatenate { parts, .. } => parts,
        }
    }
}

/// Plain corpus text has no workflow graph. Declared workflows keep their graph fingerprints.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Form {
    PlainText,
    Workflow { ops: BTreeMap<String, String>, edges: Vec<[String; 2]> },
}

/// One item with its immutable identity, rights, origin and complete input declaration.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Material {
    pub family: String,
    pub source: String,
    pub revision: String,
    pub licence: String,
    pub origin: Origin,
    pub content: ContentPin,
    pub transforms: Vec<String>,
    pub form: Form,
    pub storage: Storage,
}

/// Exact order and relative sampling weights of records in a private token shard.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Shard {
    pub partition: Partition,
    pub records: Vec<Sample>,
}

/// A packed document and its integer weight. No token quota is imposed.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    pub material: String,
    pub weight: u32,
}

/// A historical evidence gap remains an explicit reason, with no synthetic replacement.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Unavailable {
    pub status: UnavailableStatus,
    pub reason: String,
}

/// Status of historical evidence that the builder cannot reconstruct.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum UnavailableStatus {
    Unavailable,
}

/// Permission purpose. Corpus training never inherits evaluation access or tokenizer access.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionUse {
    Training,
    Evaluation,
    Build,
}

/// Stage constrains the purpose of a particular exact fingerprint.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Pretraining,
    DevelopmentEvaluation,
    PilotPretraining,
    PilotDevelopment,
    Tokenizer,
}

/// Complete declared data assembly. The grant and exclusion trust anchors live separately.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub tokenizer: LocalFile,
    pub training_stage: Stage,
    pub development_stage: Stage,
    pub families: BTreeMap<String, Family>,
    pub materials: BTreeMap<String, Material>,
    pub shards: Vec<Shard>,
    pub historical_evidence: BTreeMap<String, Unavailable>,
}

impl Plan {
    /// Combine raw plans with matching tokenizer and stages. The result needs a fresh build.
    pub fn merge(mut self, other: Self) -> Result<Self> {
        if self.tokenizer != other.tokenizer
            || self.training_stage != other.training_stage
            || self.development_stage != other.development_stage
        {
            return Err(invalid("merge has different tokenizer or permission stages"));
        }
        merge_entries(&mut self.families, other.families, "family")?;
        merge_entries(&mut self.materials, other.materials, "material")?;
        merge_entries(&mut self.historical_evidence, other.historical_evidence, "gap")?;
        self.shards.extend(other.shards);
        Ok(self)
    }

    /// Scope of a material's declared partition. Sealed partitions have no available scope.
    pub(crate) fn scope(&self, partition: Partition) -> Result<(PermissionUse, Stage)> {
        match partition {
            Partition::Training => Ok((PermissionUse::Training, self.training_stage)),
            Partition::Development => Ok((PermissionUse::Evaluation, self.development_stage)),
            Partition::Confirmation | Partition::Final => {
                Err(invalid("confirmation and final partitions are sealed"))
            }
        }
    }
}

fn merge_entries<T: Eq>(
    current: &mut BTreeMap<String, T>,
    incoming: BTreeMap<String, T>,
    kind: &str,
) -> Result<()> {
    for (id, item) in incoming {
        match current.entry(id) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(item);
            }
            std::collections::btree_map::Entry::Occupied(entry) if entry.get() == &item => {}
            std::collections::btree_map::Entry::Occupied(entry) => {
                return Err(invalid(format!("merge changes declared {kind} {}", entry.key())));
            }
        }
    }
    Ok(())
}

/// Exact grant identity for the narrow open model corpus policy.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelIdentity {
    pub source: String,
    pub revision: String,
    pub licence: String,
    pub content_sha256: String,
}

impl From<&Material> for ModelIdentity {
    fn from(material: &Material) -> Self {
        Self {
            source: material.source.clone(),
            revision: material.revision.clone(),
            licence: material.licence.clone(),
            content_sha256: material.content.sha256.clone(),
        }
    }
}

/// One independently authorized fingerprint, purpose, stage, and expiry (UTC seconds).
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Grant {
    pub fingerprint: String,
    pub permission_use: PermissionUse,
    pub stage: Stage,
    pub expires_unix: u64,
    pub model_corpus: Option<ModelIdentity>,
}

/// Separate grant file. The caller pins its exact byte digest outside the build plan.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GrantRecord {
    pub version: String,
    pub entries: Vec<Grant>,
}

/// Independently supplied approvals, implementation pins and current UTC time.
pub struct Trusted<'a> {
    pub grants: &'a [u8],
    pub grants_sha256: &'a str,
    pub exclusion: &'a Value,
    pub exclusion_sha256: &'a str,
    pub checker_revision: &'a str,
    pub builder_revision: &'a str,
    pub clock: &'a dyn Fn() -> u64,
}

impl Trusted<'_> {
    pub(super) fn now_unix(&self) -> u64 {
        (self.clock)()
    }
}

/// Current UTC seconds for a live build. An invalid system clock expires all grants.
pub fn utc_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(u64::MAX, |elapsed| elapsed.as_secs())
}

/// Fingerprint an immutable declaration, its family and all resolved ordered inputs.
pub fn material_fingerprint(plan: &Plan, id: &str) -> Result<String> {
    fingerprint_materials(plan)?.remove(id).ok_or_else(|| invalid(format!("missing material {id}")))
}

/// Compute all grant fingerprints in dependency order with one pass over the material graph.
pub fn fingerprint_materials(plan: &Plan) -> Result<BTreeMap<String, String>> {
    Ok(material_bindings(plan)?
        .by_id
        .into_iter()
        .map(|(id, material)| (id.to_owned(), material.fingerprint))
        .collect())
}

pub(super) struct MaterialBinding {
    pub(super) fingerprint: String,
    pub(super) declaration: String,
}

pub(super) struct Bindings<'a> {
    pub(super) order: Vec<&'a str>,
    pub(super) by_id: BTreeMap<&'a str, MaterialBinding>,
}

pub(super) fn material_bindings(plan: &Plan) -> Result<Bindings<'_>> {
    let mut graph = Dependencies::default();
    for (id, material) in &plan.materials {
        let inputs: BTreeSet<_> = material.storage.inputs().iter().map(String::as_str).collect();
        if let Some(missing) = inputs.iter().find(|&&input| !plan.materials.contains_key(input)) {
            return Err(invalid(format!("{id}: missing lineage material {missing}")));
        }
        graph.add(id, inputs);
    }
    let order = graph.order()?;
    let mut by_id = BTreeMap::<&str, MaterialBinding>::new();
    for &id in &order {
        let item = &plan.materials[id];
        let family = plan
            .families
            .get(&item.family)
            .ok_or_else(|| invalid(format!("missing family {}", item.family)))?;
        let parents: Vec<_> = item
            .storage
            .inputs()
            .iter()
            .map(|parent| (parent, &by_id[parent.as_str()].fingerprint))
            .collect();
        let declaration =
            serde_json::to_string(&("princeps-material/2", id, item, family, parents))?;
        let fingerprint = sha256(declaration.as_bytes());
        by_id.insert(id, MaterialBinding { fingerprint, declaration });
    }
    Ok(Bindings { order, by_id })
}

/// Fingerprint the exact separate tokenizer read.
pub fn tokenizer_fingerprint(tokenizer: &LocalFile) -> Result<String> {
    Ok(sha256(tokenizer_binding(tokenizer)?.as_bytes()))
}

pub(super) fn tokenizer_binding(tokenizer: &LocalFile) -> Result<String> {
    Ok(serde_json::to_string(&("princeps-tokenizer/1", tokenizer))?)
}

#[derive(Default)]
struct Dependencies<'a> {
    pending: BTreeMap<&'a str, usize>,
    successors: BTreeMap<&'a str, Vec<&'a str>>,
}

impl<'a> Dependencies<'a> {
    fn add(&mut self, id: &'a str, parents: BTreeSet<&'a str>) {
        self.pending.insert(id, parents.len());
        for parent in parents {
            self.successors.entry(parent).or_default().push(id);
        }
    }

    fn order(mut self) -> Result<Vec<&'a str>> {
        let mut order = Vec::new();
        let mut ready: BTreeSet<_> =
            self.pending.iter().filter_map(|(&id, &count)| (count == 0).then_some(id)).collect();
        while let Some(id) = ready.pop_first() {
            order.push(id);
            for child in self.successors.remove(id).into_iter().flatten() {
                let count =
                    self.pending.get_mut(child).ok_or_else(|| invalid("missing lineage node"))?;
                *count -= 1;
                if *count == 0 {
                    ready.insert(child);
                }
            }
        }
        if order.len() != self.pending.len() {
            return Err(invalid("cyclic material ancestry"));
        }
        Ok(order)
    }
}
