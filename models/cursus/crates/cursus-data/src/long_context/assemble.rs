//! Materialize valid inputs while retaining the full ancestry of assembled records.

use std::collections::{BTreeMap, BTreeSet};

use super::admission::{Admission, identity_keys};
use super::authority::{Reader, checked_read};
use super::model::{Join, LocalFile, Material, Plan, Storage, Trusted};
use super::{invalid, sha256};
use crate::error::Result;

pub(super) struct Document {
    pub(super) content: String,
    pub(super) ancestry: BTreeSet<String>,
    pub(super) lineage_keys: BTreeSet<String>,
}

pub(super) fn assemble<'a>(
    plan: &'a Plan,
    admitted: &Admission<'a>,
    reader: &impl Reader,
    trusted: &Trusted<'_>,
) -> Result<BTreeMap<&'a str, Document>> {
    let mut documents = BTreeMap::new();
    for &id in &admitted.bindings.order {
        let item = &plan.materials[id];
        let mut lineage_keys = identity_keys(plan, item)?;
        let mut ancestry = BTreeSet::from([id.to_owned()]);
        for parent in item.storage.inputs() {
            let input: &Document = &documents[parent.as_str()];
            ancestry.extend(input.ancestry.iter().cloned());
            lineage_keys.extend(input.lineage_keys.iter().cloned());
        }
        let content = match &item.storage {
            Storage::File { path, .. } => {
                let file = LocalFile {
                    path: path.clone(),
                    sha256: item.content.sha256.clone(),
                    bytes: item.content.bytes,
                };
                String::from_utf8(checked_read(reader, &file, id, admitted.materials[id], trusted)?)
                    .map_err(|_| invalid(format!("{id}: source is not UTF-8")))?
            }
            Storage::Concatenate { parts, join } => {
                let mut content = String::new();
                for (position, parent) in parts.iter().enumerate() {
                    let input: &Document = &documents[parent.as_str()];
                    if position != 0 && *join == Join::LineFeed {
                        append(id, &mut content, "\n", item.content.bytes)?;
                    }
                    append(id, &mut content, &input.content, item.content.bytes)?;
                }
                content
            }
        };
        check_document(id, item, &content)?;
        documents.insert(id, Document { content, ancestry, lineage_keys });
    }
    Ok(documents)
}

fn append(id: &str, output: &mut String, content: &str, limit: u64) -> Result<()> {
    if (output.len() as u64).saturating_add(content.len() as u64) > limit {
        return Err(invalid(format!("{id}: assembled byte length changed")));
    }
    output.push_str(content);
    Ok(())
}

fn check_document(id: &str, item: &Material, content: &str) -> Result<()> {
    if content.trim().is_empty()
        || content.split_terminator('\n').count() as u64 != item.content.rows
    {
        return Err(invalid(format!("{id}: missing or truncated source rows")));
    }
    if content.len() as u64 != item.content.bytes
        || sha256(content.as_bytes()) != item.content.sha256
    {
        return Err(invalid(format!("{id}: assembled content digest or byte length changed")));
    }
    Ok(())
}
