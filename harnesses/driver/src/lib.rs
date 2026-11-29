//! Runs the Ratio harnesses on Ratio's scripted host: loads `consul`, `emperor` and the `drive`
//! scenarios from this repository, runs one scenario with queued model replies, and returns what
//! it returned and the system prompt of every model call it made.
//!
//! Ratio's scripted host answers model calls in the order they are made. The order follows
//! Ratio's scheduler and is deterministic, so every test that routes replies by position asserts
//! that order first.

use std::path::Path;
use std::sync::Arc;

use ratio::frame::{Card, Location, Scope};
use ratio::host::{Host, ModelCard};
use ratio::{CancelToken, Labels, Limits, Outcome};

/// What a scenario did.
pub struct Ran {
    /// The returned value as JSON text, or the raised error's kind and message.
    pub outcome: Result<String, String>,
    /// Each model call's full system prompt, in call order.
    pub systems: Vec<String>,
}

impl Ran {
    /// The returned JSON value, decoded (scenarios return `json.stringify` of a critique).
    pub fn json(&self) -> serde_json::Value {
        let text = self.outcome.as_ref().unwrap_or_else(|e| panic!("raised: {e}"));
        let inner: String = serde_json::from_str(text).expect("a JSON string");
        serde_json::from_str(&inner).expect("a JSON critique")
    }
}

fn add_dir(reg: &mut ratio::MemoryRegistry, pkg: &ratio::PackageId, dir: &Path) {
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.extension().is_some_and(|x| x == "ratio") {
            let name = p.file_name().unwrap().to_str().unwrap().to_string();
            let rel = ratio::RelPath::parse(&name).unwrap();
            if name == "main.ratio" {
                reg.set_entry(pkg, rel.clone());
            }
            reg.add_file(pkg, rel, std::fs::read(&p).unwrap());
        }
    }
}

fn package(name: &str) -> ratio::PackageId {
    ratio::PackageId::new(ratio::Source::User, ratio::names::PackageName::parse(name).unwrap())
}

/// Runs the scenario `func` of `driver/drive/main.ratio` with these model replies.
pub fn run(func: &str, replies: &[&str]) -> Ran {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut reg = ratio::MemoryRegistry::new();
    for name in ["consul", "emperor", "aedile", "apparitor", "quaestor"] {
        add_dir(&mut reg, &package(name), &root.join(name));
    }
    add_dir(&mut reg, &package("drive"), &root.join("driver/drive"));
    let builtin = ratio::MemoryRegistry::new();
    let loaded = ratio::Loader::new(&reg, &builtin).load(&ratio::QualifiedName::parse("user:drive").unwrap());
    assert!(loaded.is_clean(), "load: {:?}", loaded.diagnostics);
    let checked = ratio::check(&loaded);
    let diags: Vec<String> = checked.diagnostics.iter().map(ToString::to_string).collect();
    assert!(checked.is_clean(), "check: {diags:#?}");
    let program = ratio::lower(&loaded, &checked).expect("lowers");
    let prepared = ratio::prepare(&program).expect("prepares");
    let host = Arc::new(ratio::ScriptedHost::new("turn", Scope::session()));
    for name in ["princeps", "default"] {
        host.card(ModelCard {
            name: Arc::from(name),
            location: Location::Local,
            card: Card { max_output: Some(4000), window: Some(32768), prices: None, local: true },
        });
    }
    // Engine reads and effects besides model calls, answered as often as asked. No tools, and a
    // headless run (so precedent's live web search is skipped, as in eval H2).
    for _ in 0..200 {
        host.op("tools.has", Ok(ratio::Value::bool(false)));
        host.op("eval.is_headless", Ok(ratio::Value::bool(true)));
        host.op("model.window", Ok(ratio::Value::int(32768)));
        for op in ["eval.metric", "eval.label", "log.info", "log.warn", "log.debug", "session.notify"] {
            host.op(op, Ok(ratio::Value::unit()));
        }
    }
    for r in replies {
        host.reply(r, Labels::NONE);
    }
    host.load(&prepared);
    let session = host.session();
    let entry = prepared.find("main.ratio", func).unwrap_or_else(|| panic!("no scenario {func}"));
    let eval = ratio::evaluate_with(
        Arc::clone(&prepared), entry, vec![], Limits::default(), CancelToken::new(), &session,
        Arc::clone(&host) as Arc<dyn Host>,
    )
    .expect("starts");
    let fin = ratio::block_on(eval);
    let outcome = match &fin.outcome {
        Outcome::Returned(v) => Ok(ratio::interp::to_json_text(&prepared, v)),
        Outcome::Raised(e) => Err(format!("{} {}", e.kind(&prepared), e.message().unwrap_or_default())),
    };
    let systems = host.model_calls().iter().map(|m| m.rendered.system_text().to_string()).collect();
    Ran { outcome, systems }
}
