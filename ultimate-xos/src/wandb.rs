use std::io::Write;
use std::os::unix::process::CommandExt;
use std::process::{Child, ChildStdin, Command, Stdio};

use serde_json::Value;

const PYTHON: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/.venv/bin/python");
const SCRIPT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/wandb_log.py");

/// A Weights & Biases run. There is no wandb library for Rust, so results go to a Python
/// script that passes them on. If that fails, training carries on without it.
///
/// wandb's own environment variables work, e.g. `WANDB_MODE=disabled` or `offline`.
pub struct WandbRun {
    process: Child,
    /// None once writing has failed
    stdin: Option<ChildStdin>,
}

impl WandbRun {
    pub fn start(config: Value) -> Option<Self> {
        let process = Command::new(PYTHON)
            .arg(SCRIPT)
            .stdin(Stdio::piped())
            // Its own group, so that Ctrl-C stops training but lets it finish uploading
            .process_group(0)
            .spawn();
        let mut process = match process {
            Ok(process) => process,
            Err(error) => {
                eprintln!("Not reporting to wandb: couldn't run {PYTHON}: {error}");
                return None;
            }
        };
        let stdin = process.stdin.take();
        let mut run = Self { process, stdin };
        run.log(config);
        Some(run)
    }

    pub fn log(&mut self, results: Value) {
        if let Some(stdin) = &mut self.stdin {
            if let Err(error) = writeln!(stdin, "{results}") {
                eprintln!("No longer reporting to wandb: {error}");
                self.stdin = None;
            }
        }
    }
}

impl Drop for WandbRun {
    /// Waits for the last results to upload.
    fn drop(&mut self) {
        self.stdin = None; // closes the pipe, which tells the script to finish
        let _ = self.process.wait();
    }
}
