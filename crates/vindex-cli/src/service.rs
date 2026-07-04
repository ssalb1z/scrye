//! Locating, launching, and health-checking the Python inference service
//! (DESIGN.md §7, open question §10.0).
//!
//! Models are multi-GB and slow to load, so the service is a persistent local
//! process that loads them once and serves both `build` and `search`. The CLI
//! either connects to an already-running instance or, if none answers,
//! **auto-spawns one** (detached, so it outlives the CLI and is reused by the
//! next command) and waits on `/health`. `vindex serve` runs it in the
//! foreground instead.

use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use vindex_core::infer::{Health, InferClient};

/// How long to wait for an auto-spawned service to answer `/health` before
/// giving up (uvicorn startup + the top-level imports; models load lazily on
/// first embed, so `/health` responds well before that).
const SPAWN_TIMEOUT: Duration = Duration::from_secs(45);
const POLL_INTERVAL: Duration = Duration::from_millis(250);

/// Where the inference service lives and how to run it. Overridable via
/// `VINDEX_INFER_DIR` (default `infer/`) and `VINDEX_PYTHON` (default the venv
/// interpreter under that dir).
pub struct ServiceLocation {
    pub dir: PathBuf,
    pub python: PathBuf,
    pub server: PathBuf,
}

impl ServiceLocation {
    pub fn discover() -> Self {
        // Absolutize the dir: we spawn with `current_dir(dir)` (so the server's
        // `import models` resolves), and a Command resolves a *relative* program
        // path against that child cwd — so a relative `infer/.venv/bin/python`
        // would wrongly become `infer/infer/...`. Absolute paths sidestep this.
        let dir = absolutize(
            std::env::var_os("VINDEX_INFER_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("infer")),
        );
        let python = match std::env::var_os("VINDEX_PYTHON") {
            // A bare command name (no separator) is a PATH lookup — leave it be;
            // an explicit path is absolutized like the dir.
            Some(p) if PathBuf::from(&p).components().count() > 1 => absolutize(PathBuf::from(p)),
            Some(p) => PathBuf::from(p),
            None => dir.join(".venv/bin/python"),
        };
        let server = dir.join("server.py");
        Self {
            dir,
            python,
            server,
        }
    }

    /// Fail early (with actionable guidance) if the service files are missing.
    fn check(&self) -> Result<()> {
        if !self.server.exists() {
            bail!(
                "inference server not found at {} \
                 (set VINDEX_INFER_DIR to the repo's infer/ directory)",
                self.server.display()
            );
        }
        // A bare interpreter name (e.g. `python3.12`) is resolved on PATH, so
        // only validate an explicit path.
        if self.python.components().count() > 1 && !self.python.exists() {
            bail!(
                "python interpreter not found at {} \
                 (create the venv per infer/README.md, or set VINDEX_PYTHON)",
                self.python.display()
            );
        }
        Ok(())
    }
}

/// Resolve `p` to an absolute path against the current working directory
/// (without requiring it to exist, so error messages can still name it).
fn absolutize(p: PathBuf) -> PathBuf {
    if p.is_absolute() {
        p
    } else {
        std::env::current_dir().map(|c| c.join(&p)).unwrap_or(p)
    }
}

/// Parse a `host:port` (optionally with an `http://` scheme and trailing path)
/// into its parts.
pub fn parse_hostport(s: &str) -> Result<(String, u16)> {
    let rest = s
        .strip_prefix("http://")
        .or_else(|| s.strip_prefix("https://"))
        .unwrap_or(s);
    let hostport = rest.split('/').next().unwrap_or(rest);
    let (host, port) = hostport
        .rsplit_once(':')
        .ok_or_else(|| anyhow!("address {s:?} must be host:port"))?;
    let port: u16 = port
        .parse()
        .with_context(|| format!("address {s:?}: {port:?} is not a valid port"))?;
    Ok((host.to_string(), port))
}

/// Run the inference service in the foreground (for `vindex serve`), inheriting
/// stdio so its logs stream to the terminal. Blocks until it exits.
pub fn serve(addr: &str) -> Result<()> {
    let loc = ServiceLocation::discover();
    loc.check()?;
    let (host, port) = parse_hostport(addr)?;
    println!(
        "starting inference service on {host}:{port}  ({} {})",
        loc.python.display(),
        loc.server.display()
    );
    let status = Command::new(&loc.python)
        .arg(&loc.server)
        .args(["--host", &host, "--port", &port.to_string()])
        .current_dir(&loc.dir)
        .status()
        .with_context(|| format!("running {}", loc.python.display()))?;
    if !status.success() {
        bail!("inference service exited with {status}");
    }
    Ok(())
}

/// Ensure the service at `url` is reachable, returning its `/health`. If nothing
/// answers, auto-spawn a detached instance and poll until it comes up (unless
/// `VINDEX_NO_SPAWN` is set, in which case fail with manual instructions).
pub fn ensure(client: &InferClient, url: &str) -> Result<Health> {
    if let Ok(h) = client.health() {
        return Ok(h);
    }
    if std::env::var_os("VINDEX_NO_SPAWN").is_some() {
        bail!(
            "inference service not reachable at {url} and VINDEX_NO_SPAWN is set\n\
             start it with: vindex serve  (or: cd infer && .venv/bin/python server.py)"
        );
    }

    let loc = ServiceLocation::discover();
    loc.check().map_err(|e| {
        anyhow!("inference service not reachable at {url}, and can't auto-start it: {e}")
    })?;
    let (host, port) = parse_hostport(url)?;
    let log_path = spawn_detached(&loc, &host, port)?;
    eprintln!(
        "inference service not reachable at {url}; started it (logs → {})",
        log_path.display()
    );

    let deadline = Instant::now() + SPAWN_TIMEOUT;
    loop {
        if let Ok(h) = client.health() {
            return Ok(h);
        }
        if Instant::now() >= deadline {
            bail!(
                "auto-started inference service didn't answer /health within {}s — \
                 check the log at {}",
                SPAWN_TIMEOUT.as_secs(),
                log_path.display()
            );
        }
        std::thread::sleep(POLL_INTERVAL);
    }
}

/// Spawn the service detached from the CLI's process group (so it survives the
/// CLI exiting and isn't killed by a Ctrl-C to the foreground group), with its
/// output redirected to a log file. Returns the log path.
fn spawn_detached(loc: &ServiceLocation, host: &str, port: u16) -> Result<PathBuf> {
    let log_path = std::env::temp_dir().join("vindex-infer.log");
    let log = std::fs::File::create(&log_path)
        .with_context(|| format!("creating service log {}", log_path.display()))?;
    let log_err = log.try_clone().context("cloning service log handle")?;

    Command::new(&loc.python)
        .arg(&loc.server)
        .args(["--host", host, "--port", &port.to_string()])
        .current_dir(&loc.dir)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(log_err))
        .process_group(0) // new process group → detached from the CLI's
        .spawn()
        .with_context(|| format!("spawning inference service via {}", loc.python.display()))?;
    Ok(log_path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hostport_variants() {
        assert_eq!(parse_hostport("127.0.0.1:8000").unwrap(), ("127.0.0.1".into(), 8000));
        assert_eq!(
            parse_hostport("http://localhost:9000").unwrap(),
            ("localhost".into(), 9000)
        );
        assert_eq!(
            parse_hostport("http://127.0.0.1:8000/").unwrap(),
            ("127.0.0.1".into(), 8000)
        );
        assert!(parse_hostport("no-port").is_err());
        assert!(parse_hostport("host:notaport").is_err());
    }
}
