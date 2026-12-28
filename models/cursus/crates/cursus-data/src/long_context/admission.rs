//! Validate complete lineage, partition assignment and permissions before source I/O.

use std::collections::{BTreeMap, BTreeSet};

use super::authority::{Approval, Grants, local_path};
use super::model::{
    Form, Material, ModelIdentity, Origin, Partition, PermissionUse, Plan, Stage, Storage,
    material_fingerprint, tokenizer_fingerprint,
};
use super::{invalid, valid_sha256};
use crate::error::Result;

pub(super) struct Admission<'a> {
    pub(super) order: Vec<&'a str>,
    pub(super) groups: BTreeMap<&'a str, Partition>,
    pub(super) materials: BTreeMap<&'a str, Approval>,
    pub(super) tokenizer: Approval,
}

impl Admission<'_> {
    pub(super) fn require_live(&self, now: u64) -> Result<()> {
        self.tokenizer.require_live("tokenizer", now)?;
        for (&id, &approval) in &self.materials {
            approval.require_live(id, now)?;
        }
        Ok(())
    }
}

pub(super) fn validate<'a>(plan: &'a Plan, grants: &Grants) -> Result<Admission<'a>> {
    check_stages(plan)?;
    let groups = check_packing(plan)?;
    let mut keys = BTreeMap::new();
    let mut graph = Dependencies::default();
    let mut materials = BTreeMap::new();
    for (&id, &partition) in &groups {
        let material = &plan.materials[id];
        validate_material(id, material)?;
        for key in identity_keys(plan, material)? {
            if keys.insert(key, partition).is_some_and(|previous| previous != partition) {
                return Err(invalid(format!("{id}: lineage overlaps another partition")));
            }
        }
        graph.add(id, validated_parents(plan, id, material)?);
        let model =
            (material.origin == Origin::OpenModelCorpus).then(|| ModelIdentity::from(material));
        let scope = plan.scope(partition)?;
        if model.is_some() && !matches!(scope.1, Stage::PilotPretraining | Stage::PilotDevelopment)
        {
            return Err(invalid(format!(
                "{id}: open model corpus requires a permitted pilot stage"
            )));
        }
        let approval =
            grants.require(id, &material_fingerprint(plan, id)?, scope, model.as_ref())?;
        materials.insert(id, approval);
    }
    if !local_path(&plan.tokenizer.path)
        || plan.tokenizer.bytes == 0
        || !valid_sha256(&plan.tokenizer.sha256)
    {
        return Err(invalid("missing or invalid local tokenizer identity"));
    }
    let tokenizer = grants.require(
        "tokenizer",
        &tokenizer_fingerprint(&plan.tokenizer)?,
        (PermissionUse::Build, Stage::Tokenizer),
        None,
    )?;
    for (key, gap) in &plan.historical_evidence {
        if !known(key) || gap.reason.trim().is_empty() {
            return Err(invalid("historical evidence gap requires a reason"));
        }
    }
    Ok(Admission { order: graph.order()?, groups, materials, tokenizer })
}

fn check_stages(plan: &Plan) -> Result<()> {
    if !matches!(plan.training_stage, Stage::Pretraining | Stage::PilotPretraining)
        || !matches!(plan.development_stage, Stage::DevelopmentEvaluation | Stage::PilotDevelopment)
    {
        return Err(invalid("stage does not match its training or evaluation use"));
    }
    Ok(())
}

fn check_packing(plan: &Plan) -> Result<BTreeMap<&str, Partition>> {
    for (name, family) in &plan.families {
        if !known(name) {
            return Err(invalid("missing family identifier"));
        }
        plan.scope(family.partition)?;
    }
    let mut pending = Vec::new();
    let mut packed = BTreeSet::new();
    for shard in &plan.shards {
        plan.scope(shard.partition)?;
        if shard.records.is_empty() {
            return Err(invalid("empty packing shard"));
        }
        for item in &shard.records {
            if item.weight == 0 || !packed.insert(item.material.as_str()) {
                return Err(invalid(format!(
                    "{}: zero weight or repeated packing record",
                    item.material
                )));
            }
            pending.push((item.material.as_str(), shard.partition));
        }
    }
    if pending.is_empty() {
        return Err(invalid("packing requires at least one record"));
    }
    let mut reached = BTreeMap::new();
    while let Some((id, partition)) = pending.pop() {
        let item = plan
            .materials
            .get(id)
            .ok_or_else(|| invalid(format!("{id}: missing lineage material")))?;
        if plan.families.get(&item.family).map(|family| family.partition) != Some(partition) {
            return Err(invalid(format!(
                "{id}: family crosses partitions or has no prior assignment"
            )));
        }
        if reached.insert(id, partition).is_some() {
            continue;
        }
        pending.extend(item.storage.inputs().iter().map(|parent| (parent.as_str(), partition)));
    }
    if reached.len() != plan.materials.len() {
        let id = plan.materials.keys().find(|id| !reached.contains_key(id.as_str()));
        return Err(invalid(format!(
            "unused material declaration: {}",
            id.map_or("unknown", String::as_str)
        )));
    }
    Ok(reached)
}

fn validate_material(id: &str, item: &Material) -> Result<()> {
    if !known(id) || !known(&item.source) || !immutable_revision(&item.revision) {
        return Err(invalid(format!("{id}: missing source or immutable revision")));
    }
    if !open_licence(&item.licence) {
        return Err(invalid(format!("{id}: missing or unsupported open rights")));
    }
    if !matches!(
        item.origin,
        Origin::IndependentHuman | Origin::IndependentSynthetic | Origin::OpenModelCorpus
    ) {
        return Err(invalid(format!("{id}: ineligible {:?} origin", item.origin)));
    }
    if item.content.bytes == 0 || item.content.rows == 0 || !valid_sha256(&item.content.sha256) {
        return Err(invalid(format!("{id}: missing content digest, byte length or row count")));
    }
    if item.transforms.is_empty() || item.transforms.iter().any(|name| !known(name)) {
        return Err(invalid(format!("{id}: missing transformation chain")));
    }
    match &item.storage {
        Storage::File { path, .. } if !local_path(path) => {
            return Err(invalid(format!("{id}: non-local or invalid source path")));
        }
        Storage::Concatenate { parts, .. } if parts.is_empty() => {
            return Err(invalid(format!("{id}: missing concatenation inputs")));
        }
        _ => {}
    }
    if let Form::Workflow { ops, edges } = &item.form
        && (ops.is_empty()
            || ops.keys().any(|name| !known(name) || name == "$content")
            || ops.values().any(|label| !known(label))
            || edges.iter().any(|[from, to]| !ops.contains_key(from) || !ops.contains_key(to)))
    {
        return Err(invalid(format!("{id}: malformed workflow graph")));
    }
    Ok(())
}

fn known(value: &str) -> bool {
    !value.trim().is_empty()
        && !value.chars().any(char::is_control)
        && !matches!(value.trim().to_ascii_lowercase().as_str(), "unknown" | "unavailable")
}

fn immutable_revision(value: &str) -> bool {
    matches!(value.len(), 40 | 64)
        && value.bytes().all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
}

fn open_licence(value: &str) -> bool {
    matches!(
        value,
        "0BSD"
            | "Apache-2.0"
            | "BSD-2-Clause"
            | "BSD-3-Clause"
            | "CC-BY-4.0"
            | "CC0-1.0"
            | "ISC"
            | "MIT"
            | "Unlicense"
    )
}

pub(super) fn identity_keys(plan: &Plan, material: &Material) -> Result<BTreeSet<String>> {
    let family = &plan.families[&material.family];
    let mut keys = BTreeSet::from([
        format!("family:{}", material.family),
        format!("source:{}", material.source),
        format!("content:{}", material.content.sha256),
    ]);
    for (kind, value) in [
        ("repository", &family.repository),
        ("template", &family.template),
        ("near_duplicate", &family.near_duplicate),
    ] {
        if let Some(value) = value {
            if !known(value) {
                return Err(invalid(format!(
                    "invalid {kind} lineage in family {}",
                    material.family
                )));
            }
            keys.insert(format!("{kind}:{value}"));
        }
    }
    if let Storage::File { path, .. } = &material.storage {
        keys.insert(format!("local:{}", path.to_ascii_lowercase()));
    }
    Ok(keys)
}

fn validated_parents<'a>(
    plan: &'a Plan,
    id: &str,
    item: &'a Material,
) -> Result<BTreeSet<&'a str>> {
    let inputs = item.storage.inputs();
    if inputs.is_empty() {
        return Ok(BTreeSet::new());
    }
    let inherits_model =
        inputs.iter().any(|parent| plan.materials[parent].origin == Origin::OpenModelCorpus);
    if matches!(item.form, Form::PlainText)
        && inputs.iter().any(|parent| matches!(plan.materials[parent].form, Form::Workflow { .. }))
    {
        return Err(invalid(format!("{id}: transformation concealed a workflow graph")));
    }
    if inherits_model && item.origin != Origin::OpenModelCorpus
        || matches!(item.storage, Storage::Concatenate { .. })
            && item.origin == Origin::OpenModelCorpus
            && !inherits_model
    {
        return Err(invalid(format!(
            "{id}: open model corpus ancestry was changed by transformation"
        )));
    }
    Ok(inputs.iter().map(String::as_str).collect())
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
