use serde_json::Value;

use crate::{Error, Result, manifest::sha256};

pub const PUBLIC_ROUTES: &str = include_str!("../public-routes-v1.json");

const REGISTER_SHA256: &str = "56a7ea0f5de6c8c619e315d389c87d566cb267ec651249014408d097797e7e8d";
const ROUTES_SHA256: &str = "e6568ee2a20f7326cbaff0670d772801a6c20b26c4093f669f7fee8d06e897b2";

/// The reviewed public rows, deferrals and arm controls are immutable for this version. Both
/// the external register pin and this independent public digest must be revised in review.
pub fn validate(bytes: &str) -> Result<()> {
    if sha256(PUBLIC_ROUTES.replace("\r\n", "\n").as_bytes()) != ROUTES_SHA256 {
        return Err(Error::Invalid("public route contract does not match its version pin"));
    }
    let expected: Value = serde_json::from_str(PUBLIC_ROUTES)?;
    let candidate: Value = serde_json::from_str(bytes)?;
    if candidate["register_sha256"].as_str() != Some(REGISTER_SHA256) || candidate != expected {
        return Err(Error::Invalid("route IDs, destinations, deferrals or controls differ"));
    }
    Ok(())
}
