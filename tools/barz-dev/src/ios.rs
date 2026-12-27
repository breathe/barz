use crate::{
    capture, clean_cmd, copy_dir_all, err, nix_build, read_team, repo_root, run_ok, usage, Ctx, Result, TempDir,
};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const IOS_USAGE: &str = "\
usage: nix run .#barz-dev -- ios <command> ...
  provision                                register org.barz.tests and profile for ~/.barz/team
  xcode-version                            write host Xcode and iOS SDK versions to $GENERATED
  app build|install|data|selftest|screens  build, install, copy data, or test BarzCamera
  device-tests [OPTS] [PACKAGE[.NAME]]...  run workspace iOS test binaries on attached phone
  run-on-device DEV LIB BIN [OPTS] [-- A]  wrap, sign, install, and launch one iOS test binary";

const APP_USAGE: &str = "\
usage: nix run .#barz-dev -- ios app <command> ...
  build                            build XCFrameworks and signed BarzCamera.app
  install DEVICE                   install BarzCamera.app onto DEVICE
  data DEVICE [SRC=DEST]...        copy models (or pairs) into app Documents once
  selftest DEVICE IMAGE [FRAMES]   run --selftest on IMAGE and verify 'selftest: ok'
  screens DEVICE DIR [ASK]...      run UI screen tests and export attachments to DIR";

const CAMERA_BUNDLE: &str = "org.barz.camera";

pub(crate) fn run(args: &[&str]) -> Result<()> {
    match args {
        ["provision"] => provision(),
        ["xcode-version"] => xcode_version(),
        ["app", rest @ ..] => app(rest),
        ["device-tests", rest @ ..] => crate::ios_device::device_tests(rest),
        ["run-on-device", rest @ ..] => crate::ios_device::run_on_device(rest),
        _ => Err(usage(IOS_USAGE)),
    }
}

fn xcode_version() -> Result<()> {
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
        fs::create_dir_all(parent).ctx(parent.display())?;
    }
    fs::write(&to, out).ctx(to.display())
}

fn provision() -> Result<()> {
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

pub(crate) fn devicectl(args: &[&str]) -> Result<Command> {
    let mut cmd = clean_cmd("/usr/bin/xcrun")?;
    cmd.arg("devicectl").args(args);
    Ok(cmd)
}

#[derive(Clone, Copy)]
pub(crate) enum CopySkip {
    Never,
    /// Skip only when `src` is a direct `/nix/store/<root>` copied to `Documents/data/<root>`,
    /// so destination identity includes the Nix store hash.
    StoreRoot,
    /// Skip if destination exists (used only for `ios app data` default models with an explicit hint).
    FixedWithHint(&'static str),
}

pub(crate) fn should_skip_store_root(src: &str, dest: &str) -> bool {
    let Some(root) = src.strip_prefix("/nix/store/") else {
        return false;
    };
    !root.is_empty() && !root.contains('/') && dest == format!("Documents/data/{root}")
}

pub(crate) fn check_unique_dests(pairs: &[(String, String)]) -> Result<()> {
    let mut seen = std::collections::HashSet::new();
    for (_, dest) in pairs {
        if !seen.insert(dest.as_str()) {
            return Err(usage(format!("duplicate --data destination {dest:?}")));
        }
    }
    Ok(())
}

pub(crate) fn devicectl_copy_data(
    device: &str,
    bundle_id: &str,
    pairs: &[(String, String)],
    skip: CopySkip,
) -> Result<()> {
    check_unique_dests(pairs)?;
    for (src, dest) in pairs {
        let (try_skip, hint) = match skip {
            CopySkip::Never => (false, None),
            CopySkip::StoreRoot => (should_skip_store_root(src, dest), None),
            CopySkip::FixedWithHint(h) => (true, Some(h)),
        };
        if try_skip {
            let mut check = devicectl(&[
                "device",
                "info",
                "files",
                "--device",
                device,
                "--domain-type",
                "appDataContainer",
                "--domain-identifier",
                bundle_id,
                "--subdirectory",
                dest,
            ])?;
            if check
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .ctx("devicectl info")?
                .success()
            {
                match hint {
                    Some(h) => println!("kept {dest} ({h})"),
                    None => println!("kept {dest} (already on the device)"),
                }
                continue;
            }
        }
        run_ok(
            devicectl(&[
                "device",
                "copy",
                "to",
                "--device",
                device,
                "--domain-type",
                "appDataContainer",
                "--domain-identifier",
                bundle_id,
                "--source",
                src,
                "--destination",
                dest,
            ])?
            .stdout(Stdio::null()),
        )?;
        println!("copied {src} to {dest}");
    }
    Ok(())
}

pub(crate) fn parse_pairs(raw: &[&str]) -> Result<Vec<(String, String)>> {
    raw.iter()
        .map(|s| {
            s.split_once('=')
                .map(|(a, b)| (a.to_owned(), b.to_owned()))
                .ok_or_else(|| usage(format!("expected SRC=DEST pair, got {s:?}")))
        })
        .collect()
}

fn is_noise_line(line: &str) -> bool {
    if line.starts_with("INFO ") || line.starts_with("WARNING ") {
        return true;
    }
    let b = line.as_bytes();
    b.len() >= 6 && matches!(b[0], b'I' | b'W' | b'E') && b[1..5].iter().all(u8::is_ascii_digit) && b[5] == b' '
}

fn app(args: &[&str]) -> Result<()> {
    match args {
        ["build"] => app_build(),
        ["install", dev] if !dev.starts_with('-') => app_install(dev),
        ["data", dev, rest @ ..] if !dev.starts_with('-') => app_data(dev, rest),
        ["selftest", dev, image] if !dev.starts_with('-') => app_selftest(dev, image, None),
        ["selftest", dev, image, frames] if !dev.starts_with('-') => app_selftest(dev, image, Some(frames)),
        ["screens", dev, dir, asks @ ..] if !dev.starts_with('-') => app_screens(dev, Path::new(dir), asks),
        _ => Err(usage(APP_USAGE)),
    }
}

fn app_build() -> Result<()> {
    let (root, team) = (repo_root()?, read_team()?);
    let build_sh = root.join("scripts/ios/build.sh");
    run_ok(Command::new(&build_sh).arg("xcframeworks"))?;
    run_ok(Command::new(&build_sh).args(["app", "-allowProvisioningUpdates", &format!("DEVELOPMENT_TEAM={team}")]))
}

fn app_install(dev: &str) -> Result<()> {
    let built = repo_root()?.join("target/ios/app/Build/Products/Debug-iphoneos/BarzCamera.app");
    run_ok(
        clean_cmd("/usr/bin/xcrun")?
            .args(["devicectl", "device", "install", "app", "--device", dev])
            .arg(&built)
            .stdout(Stdio::null()),
    )?;
    println!("installed {CAMERA_BUNDLE} on {dev}");
    Ok(())
}

fn app_data(dev: &str, raw: &[&str]) -> Result<()> {
    if raw.is_empty() {
        let root = repo_root()?;
        let gemma = nix_build(
            &root,
            &format!("{}#packages.aarch64-darwin.gemma-4-e2b-it-litertlm", root.display()),
        )?;
        let liftfeat = nix_build(
            &root,
            &format!("{}#packages.aarch64-darwin.liftfeat-litert", root.display()),
        )?;
        let pairs = vec![
            (
                gemma.join("model.litertlm").to_string_lossy().into(),
                "Documents/model.litertlm".into(),
            ),
            (
                liftfeat.join("liftfeat_480x640.tflite").to_string_lossy().into(),
                "Documents/liftfeat_480x640.tflite".into(),
            ),
        ];
        devicectl_copy_data(
            dev,
            CAMERA_BUNDLE,
            &pairs,
            CopySkip::FixedWithHint("already on the device; contents not compared — pass SRC=DEST to replace"),
        )
    } else {
        let pairs = parse_pairs(raw)?;
        devicectl_copy_data(dev, CAMERA_BUNDLE, &pairs, CopySkip::Never)
    }
}

fn app_selftest(dev: &str, image: &str, frames: Option<&str>) -> Result<()> {
    let mut cmd = clean_cmd("/usr/bin/xcrun")?;
    cmd.args([
        "devicectl",
        "device",
        "process",
        "launch",
        "--device",
        dev,
        "--console",
        "--terminate-existing",
        CAMERA_BUNDLE,
        "--selftest",
        image,
    ]);
    if let Some(n) = frames {
        cmd.args(["--frames", n]);
    }
    let out = cmd.output().ctx("devicectl process launch")?;
    let mut combined = String::from_utf8_lossy(&out.stdout).into_owned();
    combined.push_str(&String::from_utf8_lossy(&out.stderr));
    let clean = combined.replace('\r', "");
    for line in clean.lines() {
        if !is_noise_line(line) {
            println!("{line}");
        }
    }
    clean
        .lines()
        .any(|l| l == "selftest: ok")
        .then_some(())
        .ok_or_else(|| err("selftest did not report 'selftest: ok'"))
}

fn app_screens(dev: &str, out_dir: &Path, asks: &[&str]) -> Result<()> {
    let (root, team) = (repo_root()?, read_team()?);
    let (derived, app_dir) = (root.join("target/ios/app"), root.join("apps/ios/BarzCamera"));
    let result = derived.join("screens.xcresult");
    fs::create_dir_all(out_dir).ctx(out_dir.display())?;
    let _ = fs::remove_dir_all(&result);
    let mut xb = clean_cmd("/usr/bin/xcodebuild")?;
    xb.env("TEST_RUNNER_BARZ_ASK", asks.join("|"));
    for k in ["BARZ_PHOTO", "BARZ_EXPECT_STATES", "BARZ_EXPECT_LABEL"] {
        xb.env(format!("TEST_RUNNER_{k}"), env::var(k).unwrap_or_default());
    }
    let test_ok = xb
        .args(["test", "-project"])
        .arg(app_dir.join("BarzCamera.xcodeproj"))
        .args([
            "-scheme",
            "BarzCamera",
            "-configuration",
            "Debug",
            "-destination",
            &format!("id={dev}"),
        ])
        .arg("-derivedDataPath")
        .arg(&derived)
        .arg("-resultBundlePath")
        .arg(&result)
        .args([
            "-allowProvisioningUpdates",
            &format!("DEVELOPMENT_TEAM={team}"),
            "-quiet",
        ])
        .status()
        .ctx("xcodebuild test")?
        .success();
    // Always export screenshots taken before any failure.
    run_ok(
        clean_cmd("/usr/bin/xcrun")?
            .args(["xcresulttool", "export", "attachments", "--path"])
            .arg(&result)
            .arg("--output-path")
            .arg(out_dir)
            .stdout(Stdio::null()),
    )?;
    println!("copied the screens to {}", out_dir.display());
    test_ok
        .then_some(())
        .ok_or_else(|| err("BarzCamera screen tests failed"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_filter_matches_devicectl_and_litert_prefixes() {
        assert!(is_noise_line("INFO blah"));
        assert!(is_noise_line("WARNING blah"));
        assert!(is_noise_line("I0000 12:34:56 litert"));
        assert!(is_noise_line("W0123 warn"));
        assert!(is_noise_line("E9999 err"));
        assert!(!is_noise_line("selftest: ok"));
        assert!(!is_noise_line("INFO: without space"));
    }

    #[test]
    fn parse_pairs_rejects_missing_equals() {
        assert_eq!(parse_pairs(&["a=b"]).unwrap(), vec![("a".into(), "b".into())]);
        assert_eq!(parse_pairs(&["nope"]).unwrap_err().0, 2);
    }

    #[test]
    fn skip_only_for_direct_store_root_and_rejects_duplicate_dests() {
        assert!(should_skip_store_root("/nix/store/abc-data", "Documents/data/abc-data"));
        assert!(!should_skip_store_root(
            "/nix/store/aaa-data/file",
            "Documents/data/file"
        ));
        assert!(!should_skip_store_root(
            "/nix/store/bbb-data/file",
            "Documents/data/file"
        ));
        assert!(!should_skip_store_root(
            "/nix/store/abc-data",
            "Documents/model.litertlm"
        ));
        assert!(!should_skip_store_root("/tmp/file", "Documents/data/file"));
        assert!(check_unique_dests(&[("a".into(), "d1".into()), ("b".into(), "d2".into())]).is_ok());
        assert_eq!(
            check_unique_dests(&[("a".into(), "d1".into()), ("b".into(), "d1".into())])
                .unwrap_err()
                .0,
            2
        );
    }
}
