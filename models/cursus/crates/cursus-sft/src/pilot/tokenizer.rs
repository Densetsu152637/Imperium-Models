use cursus_train::manifest::{Tokenizer, sha256};
use serde_json::Value;

use super::{Mode, PilotError, Result};

const TEXT_PIN: &str = include_str!("../../../../../../experiments/princeps-text/pin.json");

pub(super) fn identity(bytes: &[u8], file_sha256: &str, mode: Mode) -> Result<Tokenizer> {
    if sha256(bytes) != file_sha256 {
        return Err(PilotError::Refused("tokenizer file digest differs"));
    }
    let config: Value = serde_json::from_slice(bytes)?;
    let model = &config["model"];
    if model["type"] != "BPE" {
        return Err(PilotError::Refused("expected a byte BPE tokenizer"));
    }
    let vocab = model["vocab"].as_object().ok_or(PilotError::Refused("BPE vocabulary missing"))?;
    let mut ids = vocab
        .iter()
        .map(|(token, id)| {
            Ok((token, id.as_u64().ok_or(PilotError::Refused("invalid vocabulary ID"))?))
        })
        .collect::<Result<Vec<_>>>()?;
    ids.sort_unstable_by_key(|(_, id)| *id);
    if ids.is_empty() || ids.iter().enumerate().any(|(index, (_, id))| *id != index as u64) {
        return Err(PilotError::Refused("BPE IDs must be unique and dense"));
    }
    let merges = &model["merges"];
    if !merges.is_array() {
        return Err(PilotError::Refused("BPE merge order missing"));
    }
    // Vocabulary.identity uses compact UTF-8 JSON. Merges retain their original list representation.
    let identity = Tokenizer {
        sha256: file_sha256.into(),
        vocabulary_sha256: sha256(&serde_json::to_vec(&ids)?),
        merges_sha256: sha256(&serde_json::to_vec(merges)?),
        vocab: ids.len(),
    };
    if matches!(mode, Mode::Production) {
        check_reference(&identity)?;
    }
    Ok(identity)
}

fn check_reference(tokenizer: &Tokenizer) -> Result<()> {
    let pin: Value = serde_json::from_str(TEXT_PIN)?;
    let identity = &pin["identity"];
    if identity["file_sha256"] != tokenizer.sha256
        || identity["vocab_sha256"] != tokenizer.vocabulary_sha256
        || identity["merges_sha256"] != tokenizer.merges_sha256
        || identity["vocab_size"] != tokenizer.vocab as u64
    {
        return Err(PilotError::Refused("pinned 32k tokenizer identity differs"));
    }
    Ok(())
}
