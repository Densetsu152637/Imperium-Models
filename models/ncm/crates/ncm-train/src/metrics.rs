//! JSONL metrics: one JSON object per line, flushed per line so a crashed run keeps its trail.
//! Every line has an `event` (`start`, `step`, `eval`, `checkpoint`, `phase`, `end`) and the
//! run's `step`, `tokens` and `seconds` where they apply.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;

use serde_json::{Value, json};

use crate::error::{IoContext, Result};

pub struct Metrics {
    file: File,
}

impl Metrics {
    /// Opens `path` for appending (a resumed run continues the file).
    pub fn open(path: &Path) -> Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .ctx(format!("opening {}", path.display()))?;
        Ok(Self { file })
    }

    pub fn write(&mut self, event: &str, fields: Value) -> Result<()> {
        let mut line = json!({ "event": event });
        if let (Some(base), Value::Object(extra)) = (line.as_object_mut(), fields) {
            base.extend(extra);
        }
        writeln!(self.file, "{line}").ctx("writing metrics")?;
        self.file.flush().ctx("flushing metrics")
    }
}
