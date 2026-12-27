use crate::{capture, clean_cmd, copy_dir_all, err, read_team, repo_root, run_ok, usage, Ctx, Result, TempDir};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

const IOS_USAGE: &str = "usage: nix run .#barz-dev -- ios provision|xcode-version";

pub(crate) fn run(args: &[&str]) -> Result<()> {
    match args {
        ["provision"] => provision(),
        ["xcode-version"] => xcode_version(),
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
