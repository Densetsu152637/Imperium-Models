use serde::Deserialize;

use crate::{Error, Result, manifest::sha256};

/// Canonical public routing document checked against its committed digest.
pub const PUBLIC_ROUTES: &str = include_str!("../public-routes-v1.json");

const REGISTER_SHA256: &str = "56a7ea0f5de6c8c619e315d389c87d566cb267ec651249014408d097797e7e8d";
const ROUTES_SHA256: &str = "9f2fae93044d2943551b8dfb6542386521e44773b6f862377f980ee97b37a5a0";

#[derive(Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
struct PublicContract {
    version: u32,
    register_sha256: String,
    routes: Vec<Route>,
    measurements: Vec<Route>,
    decisions: Vec<Route>,
    arms: Vec<Arm>,
}

#[derive(Deserialize, Eq, PartialEq)]
#[serde(untagged)]
enum Route {
    Check(Check),
    Deferred(Deferred),
}

#[derive(Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
struct Check {
    id: String,
    node: String,
    test: String,
}

#[derive(Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
struct Deferred {
    id: String,
    node: String,
    reason: String,
    reopen: String,
}

#[derive(Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
struct Arm {
    id: String,
    prerequisite: String,
    negative_controls: Vec<String>,
}

/// Both independent pins and every reviewed route, deferral and negative control must match.
/// Typed parsing rejects repeated object fields without collapsing them into a map.
pub fn validate(bytes: &str) -> Result<()> {
    if sha256(PUBLIC_ROUTES.replace("\r\n", "\n").as_bytes()) != ROUTES_SHA256 {
        return Err(Error::Invalid("public route contract does not match its version pin"));
    }
    let expected: PublicContract = serde_json::from_str(PUBLIC_ROUTES)?;
    let candidate: PublicContract = serde_json::from_str(bytes)?;
    if candidate.register_sha256 != REGISTER_SHA256 || candidate != expected {
        return Err(Error::Invalid("route IDs, destinations, deferrals or controls differ"));
    }
    Ok(())
}
