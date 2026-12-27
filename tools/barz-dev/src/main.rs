//! Unshipped host developer tool for barz (`regen`, `ios`, `mirror`).
//! Pure `std` with zero external crates so Nix builds and checks it directly in ~1 s.

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

const USAGE: &str = "\
usage: barz-dev <command> ...
  regen flatc|litert|mlx   regenerate checked-in FlatBuffers / bindgen Rust bindings
  ios provision            register org.barz.tests and development profile for ~/.barz/team
  ios xcode-version        write host Xcode and iOS SDK versions to $GENERATED";

type Result<T> = std::result::Result<T, (u8, String)>;
fn err(msg: impl Into<String>) -> (u8, String) {
    (1, msg.into())
}
fn usage(msg: impl Into<String>) -> (u8, String) {
    (2, msg.into())
}

fn main() -> ExitCode {
    match run(env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err((code, msg)) => {
            eprintln!("error: {msg}");
            ExitCode::from(code)
        }
    }
}

fn run(args: Vec<String>) -> Result<()> {
    match args.first().map(String::as_str) {
        Some("--version" | "-V") => {
            println!("barz-dev {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Some("--help" | "-h") => {
            println!("{USAGE}");
            Ok(())
        }
        Some("regen") => regen(&args[1..]),
        Some("ios") => ios(&args[1..]),
        _ => Err(usage(USAGE)),
    }
}

fn repo_root() -> Result<PathBuf> {
    let mut dir = env::current_dir().map_err(|e| err(format!("current_dir: {e}")))?;
    while !(dir.join("flake.nix").is_file() && dir.join("Cargo.toml").is_file()) {
        if !dir.pop() {
            return Err(err("run barz-dev inside a barz checkout (flake.nix not found)"));
        }
    }
    Ok(dir)
}

fn home_dir() -> Result<PathBuf> {
    env::var_os("HOME")
        .map(PathBuf::from)
        .ok_or_else(|| err("HOME is not set"))
}

/// Runs Xcode and macOS system tools in a clean environment so Nix SDK/compiler variables do not leak.
fn clean_cmd(program: impl AsRef<OsStr>) -> Result<Command> {
    let mut cmd = Command::new(program);
    cmd.env_clear()
        .env("HOME", home_dir()?)
        .env("PATH", "/usr/bin:/bin:/usr/sbin:/sbin");
    if let Some(user) = env::var_os("USER") {
        cmd.env("USER", user);
    }
    Ok(cmd)
}

fn run_ok(cmd: &mut Command) -> Result<()> {
    let st = cmd
        .status()
        .map_err(|e| err(format!("spawn {:?}: {e}", cmd.get_program())))?;
    st.success()
        .then_some(())
        .ok_or_else(|| err(format!("{:?} exited with {st}", cmd.get_program())))
}

fn capture(cmd: &mut Command) -> Result<String> {
    let out = cmd
        .stderr(Stdio::inherit())
        .output()
        .map_err(|e| err(format!("spawn {:?}: {e}", cmd.get_program())))?;
    if !out.status.success() {
        return Err(err(format!("{:?} exited with {}", cmd.get_program(), out.status)));
    }
    String::from_utf8(out.stdout)
        .map(|s| s.trim().to_owned())
        .map_err(|e| err(format!("non-UTF-8 output from {:?}: {e}", cmd.get_program())))
}

fn nix_build(root: &Path, attr: &str) -> Result<PathBuf> {
    let mut cmd = Command::new("nix");
    cmd.args(["build", "--inputs-from"])
        .arg(root)
        .args(["--no-link", "--print-out-paths", attr]);
    Ok(PathBuf::from(capture(&mut cmd)?))
}

fn read_team() -> Result<String> {
    let path = home_dir()?.join(".barz/team");
    let raw = fs::read_to_string(&path).map_err(|e| err(format!("read {}: {e}", path.display())))?;
    let team: String = raw.chars().filter(|c| !c.is_whitespace()).collect();
    (!team.is_empty())
        .then_some(team)
        .ok_or_else(|| err(format!("{} is empty", path.display())))
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Result<Self> {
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

fn copy_dir_all(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst).map_err(|e| err(format!("mkdir {}: {e}", dst.display())))?;
    for entry in fs::read_dir(src).map_err(|e| err(format!("read_dir {}: {e}", src.display())))? {
        let entry = entry.map_err(|e| err(format!("dir entry: {e}")))?;
        let to = dst.join(entry.file_name());
        if entry.file_type().map_err(|e| err(format!("file_type: {e}")))?.is_dir() {
            copy_dir_all(&entry.path(), &to)?;
        } else {
            fs::copy(entry.path(), &to).map_err(|e| err(format!("copy to {}: {e}", to.display())))?;
        }
    }
    Ok(())
}

// --- regen ---

fn allowlist_regex(text: &str) -> String {
    let names: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    format!("^({})$", names.join("|"))
}

fn store_version(path: &Path, skip_dashes: usize) -> Result<String> {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| err(format!("invalid store path {}", path.display())))?;
    name.splitn(skip_dashes + 1, '-')
        .nth(skip_dashes)
        .map(str::to_owned)
        .ok_or_else(|| err(format!("unexpected store name {name}")))
}

fn regen(args: &[String]) -> Result<()> {
    let root = repo_root()?;
    match args.first().map(String::as_str) {
        Some("flatc") => {
            let flatc = nix_build(&root, &format!("{}#flatc", root.display()))?.join("bin/flatc");
            run_ok(Command::new(&flatc).arg("--version"))?;
            let crate_dir = root.join("crates/barz-litertlm");
            run_ok(
                Command::new(&flatc)
                    .args(["--rust", "-o"])
                    .arg(crate_dir.join("src"))
                    .arg(crate_dir.join("schema/litertlm_header_schema.fbs")),
            )?;
            println!(
                "wrote {}",
                crate_dir.join("src/litertlm_header_schema_generated.rs").display()
            );
            Ok(())
        }
        Some("litert") => {
            let crate_dir = root.join("crates/barz-litert-sys");
            let litert = nix_build(&root, &format!("{}#litert", root.display()))?;
            let ver = store_version(&litert, 2)?;
            run_bindgen(
                &root,
                &crate_dir,
                &crate_dir.join("scripts/litert.h"),
                &litert.join("include"),
                &format!("// Generated by barz-dev regen litert from LiteRT {ver}; do not edit.\n"),
                &[
                    "--allowlist-var",
                    "^(LITERT_[A-Z_]+|kLiteRt[A-Za-z0-9_]+)$",
                    "--allowlist-type",
                    "^(LiteRtHwAccelerators|LiteRtMagicNumberConfig|LiteRtMagicNumberConfigs)$",
                ],
            )
        }
        Some("mlx") => {
            let crate_dir = root.join("crates/barz-mlx-sys");
            let mlx = nix_build(&root, &format!("{}#mlx", root.display()))?;
            let ver = store_version(&mlx, 3)?;
            run_bindgen(
                &root,
                &crate_dir,
                &mlx.join("include/mlx/c/mlx.h"),
                &mlx.join("include"),
                &format!("// Generated by barz-dev regen mlx from mlx-c {ver}; do not edit.\n"),
                &[],
            )
        }
        _ => Err(usage("usage: barz-dev regen flatc|litert|mlx")),
    }
}

fn run_bindgen(
    root: &Path,
    crate_dir: &Path,
    header: &Path,
    include: &Path,
    banner: &str,
    extra: &[&str],
) -> Result<()> {
    let funcs = fs::read_to_string(crate_dir.join("scripts/functions.txt"))
        .map_err(|e| err(format!("read functions.txt: {e}")))?;
    let allow = allowlist_regex(&funcs);
    let flags = "--default-enum-style moduleconsts --no-doc-comments --use-core --merge-extern-blocks \
                 --sort-semantically --rust-target 1.85 --rust-edition 2024 --wrap-unsafe-ops";
    let body = capture(
        Command::new("nix")
            .args(["run", "--inputs-from"])
            .arg(root)
            .args(["nixpkgs#rust-bindgen", "--"])
            .arg(header)
            .args(["--allowlist-function", &allow])
            .args(extra)
            .args(flags.split_whitespace())
            .args(["--", "-I"])
            .arg(include)
            .args(["-x", "c", "-std=c11"]),
    )?;
    let out = crate_dir.join("src/bindings.rs");
    fs::write(&out, format!("{banner}{body}\n")).map_err(|e| err(format!("write {}: {e}", out.display())))?;
    println!("wrote {}", out.display());
    Ok(())
}

// --- ios ---

fn ios(args: &[String]) -> Result<()> {
    match args.first().map(String::as_str) {
        Some("provision") => ios_provision(),
        Some("xcode-version") => ios_xcode_version(),
        _ => Err(usage("usage: barz-dev ios provision|xcode-version")),
    }
}

fn ios_xcode_version() -> Result<()> {
    let generated = env::var_os("GENERATED").ok_or_else(|| err("GENERATED is not set"))?;
    let mut out = capture(clean_cmd("/usr/bin/xcodebuild")?.arg("-version"))?;
    out.push('\n');
    for sdk in ["iphoneos", "iphonesimulator"] {
        let ver = capture(clean_cmd("/usr/bin/xcrun")?.args(["--sdk", sdk, "--show-sdk-version"]))?;
        let build = capture(clean_cmd("/usr/bin/xcrun")?.args(["--sdk", sdk, "--show-sdk-build-version"]))?;
        out.push_str(&format!("{sdk} {ver} {build}\n"));
    }
    let to = PathBuf::from(generated).join("scripts/ios/xcode-version.txt");
    if let Some(parent) = to.parent() {
        fs::create_dir_all(parent).map_err(|e| err(format!("mkdir {}: {e}", parent.display())))?;
    }
    fs::write(&to, out).map_err(|e| err(format!("write {}: {e}", to.display())))
}

fn ios_provision() -> Result<()> {
    let (root, team, work) = (repo_root()?, read_team()?, TempDir::new("barz-provision")?);
    copy_dir_all(&root.join("scripts/ios/provisioning"), &work.0)?;
    run_ok(
        Command::new("nix")
            .current_dir(&work.0)
            .args(["run", "--inputs-from"])
            .arg(&root)
            .args(["nixpkgs#xcodegen", "--", "generate", "--quiet"]),
    )?;
    run_ok(
        clean_cmd("/usr/bin/xcodebuild")?
            .args(["build", "-project"])
            .arg(work.0.join("BarzProvisioning.xcodeproj"))
            .args([
                "-scheme",
                "BarzTests",
                "-configuration",
                "Debug",
                "-destination",
                "generic/platform=iOS",
            ])
            .arg("-derivedDataPath")
            .arg(work.0.join("derived"))
            .args([
                "-allowProvisioningUpdates",
                &format!("DEVELOPMENT_TEAM={team}"),
                "-quiet",
            ]),
    )?;
    println!("org.barz.tests is provisioned for team {team}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allowlist_ignores_comments_and_blanks() {
        assert_eq!(allowlist_regex("# a\n\n  Foo \nBar\n"), "^(Foo|Bar)$");
    }

    #[test]
    fn store_version_parses_litert_and_mlx() {
        let litert = Path::new("/nix/store/ivvdr7z8n8jxq7x5c7nlc5dav01vnvfc-litert-2.4.2-unstable-2026-12-17");
        let mlx = Path::new("/nix/store/yaimlzrbzgljnrcfvw4nrx5aqmlwjsvl-mlx-c-0.8.0");
        assert_eq!(store_version(litert, 2).unwrap(), "2.4.2-unstable-2026-12-17");
        assert_eq!(store_version(mlx, 3).unwrap(), "0.8.0");
    }

    #[test]
    fn temp_dir_is_removed_on_drop() {
        let path = {
            let td = TempDir::new("barz-dev-test").unwrap();
            assert!(td.0.is_dir());
            td.0.clone()
        };
        assert!(!path.exists());
    }
}
