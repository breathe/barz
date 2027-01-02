//! Unshipped host developer tool for barz (`regen`, `ios`, `mirror`).
//! Pure `std` with zero external crates so Nix builds and checks it directly in ~1 s.

mod ios;
mod ios_device;
mod mirror;
mod regen;

use std::env;
use std::ffi::OsStr;
use std::fmt::Display;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

const USAGE: &str = "\
usage: nix run .#barz-dev -- <command> ...
  regen flatc|litert|mlx                       regenerate FlatBuffers / bindgen Rust bindings
  ios provision|app|device-tests|run-on-device iOS tools and tests
  mirror build|run|selftest                    build, launch, or self-test BarzMirror.app";

pub(crate) type Result<T> = std::result::Result<T, (u8, String)>;

pub(crate) fn err(msg: impl Into<String>) -> (u8, String) {
    (1, msg.into())
}

pub(crate) fn usage(msg: impl Into<String>) -> (u8, String) {
    (2, msg.into())
}

pub(crate) trait Ctx<T> {
    fn ctx(self, what: impl Display) -> Result<T>;
}

impl<T, E: Display> Ctx<T> for std::result::Result<T, E> {
    fn ctx(self, what: impl Display) -> Result<T> {
        self.map_err(|e| err(format!("{what}: {e}")))
    }
}

fn main() -> ExitCode {
    match dispatch(&env::args().skip(1).collect::<Vec<_>>()) {
        Ok(()) => ExitCode::SUCCESS,
        Err((code, msg)) => {
            eprintln!("error: {msg}");
            ExitCode::from(code)
        }
    }
}

fn dispatch(args: &[String]) -> Result<()> {
    let strs: Vec<&str> = args.iter().map(String::as_str).collect();
    match strs.as_slice() {
        ["--version" | "-V"] => {
            println!("barz-dev {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        ["--help" | "-h"] => {
            println!("{USAGE}");
            Ok(())
        }
        ["regen", rest @ ..] => regen::run(rest),
        ["ios", rest @ ..] => ios::run(rest),
        ["mirror", rest @ ..] => mirror::run(rest),
        _ => Err(usage(USAGE)),
    }
}

pub(crate) fn repo_root() -> Result<PathBuf> {
    let mut dir = env::current_dir().ctx("current_dir")?;
    while !(dir.join("Cargo.toml").is_file() && dir.join("crates").is_dir()) {
        if !dir.pop() {
            return Err(err(
                "run barz-dev inside a barz checkout (Cargo.toml + crates/ not found)",
            ));
        }
    }
    Ok(dir)
}

pub(crate) fn home_dir() -> Result<PathBuf> {
    env::var_os("HOME")
        .map(PathBuf::from)
        .ok_or_else(|| err("HOME is not set"))
}

/// Runs Xcode and macOS system tools in a clean environment so Nix SDK/compiler variables do not leak.
pub(crate) fn clean_cmd(program: impl AsRef<OsStr>) -> Result<Command> {
    let mut cmd = Command::new(program);
    cmd.env_clear()
        .env("HOME", home_dir()?)
        .env("PATH", "/usr/bin:/bin:/usr/sbin:/sbin");
    if let Some(user) = env::var_os("USER") {
        cmd.env("USER", user);
    }
    Ok(cmd)
}

pub(crate) fn run_ok(cmd: &mut Command) -> Result<()> {
    let st = cmd.status().ctx(format!("spawn {:?}", cmd.get_program()))?;
    st.success()
        .then_some(())
        .ok_or_else(|| err(format!("{:?} exited with {st}", cmd.get_program())))
}

pub(crate) fn capture(cmd: &mut Command) -> Result<String> {
    let out = cmd
        .stderr(Stdio::inherit())
        .output()
        .ctx(format!("spawn {:?}", cmd.get_program()))?;
    if !out.status.success() {
        return Err(err(format!("{:?} exited with {}", cmd.get_program(), out.status)));
    }
    String::from_utf8(out.stdout)
        .map(|s| s.trim().to_owned())
        .ctx(format!("non-UTF-8 output from {:?}", cmd.get_program()))
}

pub(crate) fn build_entry(root: &Path, entry: &str) -> Result<PathBuf> {
    let path = capture(Command::new(root.join("scripts/build-path.sh")).arg(entry))?;
    Ok(PathBuf::from(path))
}

pub(crate) fn nix_build(root: &Path, attr: &str) -> Result<PathBuf> {
    let out = capture(Command::new("nix").args(["build", "--inputs-from"]).arg(root).args([
        "--no-link",
        "--print-out-paths",
        attr,
    ]))?;
    Ok(PathBuf::from(out))
}

pub(crate) fn read_team() -> Result<String> {
    let path = home_dir()?.join(".barz/team");
    let raw = fs::read_to_string(&path).ctx(path.display())?;
    let team: String = raw.chars().filter(|c| !c.is_whitespace()).collect();
    (!team.is_empty())
        .then_some(team)
        .ok_or_else(|| err(format!("{} is empty", path.display())))
}

pub(crate) struct TempDir(pub(crate) PathBuf);

impl TempDir {
    pub(crate) fn new(prefix: &str) -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let (base, pid) = (env::temp_dir(), std::process::id());
        for _ in 0..64 {
            let dir = base.join(format!("{prefix}-{pid}-{}", NEXT.fetch_add(1, Ordering::Relaxed)));
            match fs::create_dir(&dir) {
                Ok(()) => return Ok(Self(dir)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(err(format!("create {}: {e}", dir.display()))),
            }
        }
        Err(err(format!("could not create temp dir under {}", base.display())))
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(crate) fn copy_dir_all(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst).ctx(dst.display())?;
    for entry in fs::read_dir(src).ctx(src.display())? {
        let entry = entry.ctx("dir entry")?;
        let to = dst.join(entry.file_name());
        if entry.file_type().ctx("file_type")?.is_dir() {
            copy_dir_all(&entry.path(), &to)?;
        } else {
            fs::copy(entry.path(), &to).ctx(to.display())?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temp_dir_is_removed_on_drop() {
        let path = {
            let td = TempDir::new("barz-dev-test").unwrap();
            assert!(td.0.is_dir());
            td.0.clone()
        };
        assert!(!path.exists());
    }

    #[test]
    fn rejects_extra_args_before_side_effects() {
        for bad in [
            vec!["ios", "provision", "--help"],
            vec!["ios", "provision", "--dry-run"],
            vec!["regen", "litert", "--help"],
            vec!["regen", "flatc", "extra"],
            vec!["mirror", "build", "--help"],
            vec!["mirror", "build", "--unknown"],
            vec!["ios", "app", "build", "--help"],
            vec!["ios", "app", "install", "--help"],
            vec!["ios", "app", "launch", "dev"],
            vec!["ios", "app", "records", "dev", "out"],
            vec!["ios", "app", "selftest", "dev"],
        ] {
            let owned: Vec<String> = bad.into_iter().map(str::to_owned).collect();
            let err = dispatch(&owned).unwrap_err();
            assert_eq!(err.0, 2, "expected usage error for {owned:?}");
        }
    }
}
