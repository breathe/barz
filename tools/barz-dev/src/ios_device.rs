use crate::ios::{check_unique_dests, devicectl, devicectl_copy_data, parse_pairs, CopySkip};
use crate::{capture, clean_cmd, err, home_dir, read_team, repo_root, run_ok, usage, Ctx, Result, TempDir};
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const DEVICE_TESTS_USAGE: &str =
    "usage: nix run .#barz-dev -- ios device-tests [--pinned DIR] [--build] [--data VAR PATH]... [PACKAGE[.NAME]]...";
const RUN_ON_DEVICE_USAGE: &str = "usage: nix run .#barz-dev -- ios run-on-device DEVICE LITERT_LIB TEST_BINARY [--data SRC=DEST]... [--env K=V]... [-- ARGS...]";
const TESTS_BUNDLE: &str = "org.barz.tests";

#[derive(Debug)]
struct DeviceTestsOpts {
    pinned: Option<String>,
    build: bool,
    data: Vec<(String, String)>,
    env: Vec<(String, String)>,
    only: Vec<String>,
}

fn parse_device_tests(args: &[&str]) -> Result<DeviceTestsOpts> {
    let mut opts = DeviceTestsOpts {
        pinned: None,
        build: false,
        data: vec![],
        env: vec![],
        only: vec![],
    };
    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--pinned" if i + 1 < args.len() => {
                opts.pinned = Some(args[i + 1].to_owned());
                i += 2;
            }
            "--build" => {
                opts.build = true;
                i += 1;
            }
            "--data" if i + 2 < args.len() => {
                let (var, path) = (args[i + 1], args[i + 2]);
                let name = PathBuf::from(path)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .ok_or_else(|| usage(format!("invalid --data path {path:?}")))?
                    .to_owned();
                opts.data.push((path.to_owned(), format!("Documents/data/{name}")));
                opts.env.push((var.to_owned(), format!("~/Documents/data/{name}")));
                i += 3;
            }
            a if a.starts_with('-') => return Err(usage(DEVICE_TESTS_USAGE)),
            only => {
                opts.only.push(only.to_owned());
                i += 1;
            }
        }
    }
    check_unique_dests(&opts.data)?;
    Ok(opts)
}

fn not_now(msg: &str) -> (u8, String) {
    if let Some(summary) = env::var_os("SUMMARY").filter(|s| !s.is_empty()) {
        let _ = fs::write(summary, format!("not run: {msg}\n"));
    }
    (75, format!("not now: {msg}"))
}

fn device_available(list_out: &str, device: &str) -> bool {
    list_out
        .lines()
        .any(|l| l.contains(device) && l.split_whitespace().any(|w| matches!(w, "available" | "connected")))
}

fn is_passcode_required(lock_out: &str) -> bool {
    lock_out.lines().any(|l| {
        l.split_once("passcodeRequired:")
            .is_some_and(|(_, rest)| rest.trim().starts_with("true"))
    })
}

/// Last `test result: ok. N passed` or `test result: FAILED. N passed` anywhere in `log`.
fn parse_test_result(log: &str) -> Option<(bool, usize)> {
    let needle = "test result: ";
    let mut last = None;
    let mut hay = log;
    while let Some(pos) = hay.find(needle) {
        hay = &hay[pos + needle.len()..];
        let (ok, rest) = if let Some(r) = hay.strip_prefix("ok. ") {
            (true, r)
        } else if let Some(r) = hay.strip_prefix("FAILED. ") {
            (false, r)
        } else {
            continue;
        };
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        if !digits.is_empty() && rest[digits.len()..].starts_with(" passed") {
            last = Some((ok, digits.parse().unwrap_or(0)));
        }
    }
    last
}

fn is_interesting_test_line(line: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "test ",
        "running ",
        "failures:",
        "---- ",
        "thread ",
        "skipped",
        "kept ",
        "copied ",
        "App terminated",
    ];
    PREFIXES.iter().any(|p| line.starts_with(p)) && !line.ends_with("... ok")
}

fn log_shows_locked(log: &str) -> bool {
    let low = log.to_ascii_lowercase();
    low.contains("device is locked") || low.contains("device was locked") || low.contains("could not be unlocked")
}

#[derive(Debug, PartialEq, Eq)]
struct TestRow {
    pkg: String,
    name: String,
    kind: String,
    exe: String,
}

fn parse_tests_txt(content: &str) -> Result<Vec<TestRow>> {
    let mut rows = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.splitn(4, ' ');
        let (Some(pkg), Some(name), Some(kind), Some(rest)) = (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(err(format!("malformed tests.txt line {}: {line:?}", idx + 1)));
        };
        let exe = rest.trim_start();
        if pkg.is_empty() || name.is_empty() || kind.is_empty() || exe.is_empty() {
            return Err(err(format!("malformed tests.txt line {}: {line:?}", idx + 1)));
        }
        rows.push(TestRow {
            pkg: pkg.to_owned(),
            name: name.to_owned(),
            kind: kind.to_owned(),
            exe: exe.to_owned(),
        });
    }
    Ok(rows)
}

pub(crate) fn device_tests(args: &[&str]) -> Result<()> {
    let opts = parse_device_tests(args)?;
    let root = repo_root()?;
    let out_dir = env::var_os("BARZ_IOS_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("target/ios"));

    let device = env::var("BARZ_IOS_DEVICE")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| {
            fs::read_to_string(home_dir().ok()?.join(".barz/device"))
                .ok()
                .map(|s| s.chars().filter(|c| !c.is_whitespace()).collect::<String>())
                .filter(|s| !s.is_empty())
        })
        .ok_or_else(|| not_now("no phone is named (BARZ_IOS_DEVICE, or ~/.barz/device)"))?;

    let list = devicectl(&["list", "devices"])?
        .output()
        .ctx("devicectl list devices")?;
    if !device_available(&String::from_utf8_lossy(&list.stdout), &device) {
        return Err(not_now(&format!("the phone {device} is not attached")));
    }
    let lock = devicectl(&["device", "info", "lockState", "--device", &device])?
        .output()
        .ctx("devicectl lockState")?;
    if is_passcode_required(&String::from_utf8_lossy(&lock.stdout)) {
        return Err(not_now(&format!("the phone {device} is locked")));
    }

    if opts.build {
        let mut cmd = Command::new(root.join("scripts/ios/build.sh"));
        if let Some(p) = &opts.pinned {
            cmd.args(["--pinned", p]);
        }
        cmd.arg("tests");
        run_ok(&mut cmd)?;
    }

    let tests_txt = fs::read_to_string(out_dir.join("tests.txt"))
        .map_err(|_| err("no test binaries: run scripts/ios/build.sh tests"))?;
    let rows = parse_tests_txt(&tests_txt)?;
    let lib = home_dir()?.join(".cache/barz/ios/litert-iphoneos/lib");
    let log_dir = out_dir.join("device-tests");
    let _ = fs::remove_dir_all(&log_dir);
    fs::create_dir_all(&log_dir).ctx(log_dir.display())?;

    let (mut binaries, mut passed, mut failed, mut first) = (0usize, 0usize, Vec::new(), true);
    for row in &rows {
        let label = if row.kind == "test" {
            format!("{}.{}", row.pkg, row.name)
        } else {
            row.pkg.clone()
        };
        if !opts.only.is_empty() && !opts.only.iter().any(|w| w == &label || w == &row.pkg) {
            continue;
        }
        println!("== {label}");
        let log_path = log_dir.join(format!("{label}.log"));
        let log_file = fs::File::create(&log_path).ctx(log_path.display())?;
        let log_err = log_file.try_clone().ctx(log_path.display())?;
        let exe_self = env::current_exe().ctx("current_exe")?;
        let mut cmd = Command::new(exe_self);
        cmd.args(["ios", "run-on-device", &device])
            .arg(&lib)
            .arg(&row.exe)
            .stdin(Stdio::null())
            .stdout(Stdio::from(log_file))
            .stderr(Stdio::from(log_err));
        if first {
            for (src, dst) in &opts.data {
                cmd.args(["--data", &format!("{src}={dst}")]);
            }
            first = false;
        }
        for (k, v) in &opts.env {
            cmd.args(["--env", &format!("{k}={v}")]);
        }
        cmd.args(["--", "--test-threads=1"]);
        let _ = cmd.status().ctx("run-on-device")?;
        let raw = String::from_utf8_lossy(&fs::read(&log_path).ctx(log_path.display())?).into_owned();

        let clean = raw.replace('\r', "");
        for l in clean.lines().filter(|l| is_interesting_test_line(l)) {
            println!("{l}");
        }
        binaries += 1;
        match parse_test_result(&clean) {
            Some((true, n)) => passed += n,
            _ => {
                if log_shows_locked(&clean) {
                    return Err(not_now(&format!("the phone {device} is locked")));
                }
                failed.push(label);
                let lines: Vec<&str> = clean.lines().collect();
                for l in lines.iter().skip(lines.len().saturating_sub(5)) {
                    println!("{l}");
                }
            }
        }
    }

    if binaries == 0 {
        return Err(err(format!("no test binary is named {}", opts.only.join(" "))));
    }
    let mut summary = format!(
        "{passed} tests in {} of {binaries} binaries passed on {device}",
        binaries - failed.len()
    );
    if !failed.is_empty() {
        summary.push_str(&format!("; failed: {}", failed.join(" ")));
    }
    println!("{summary} (logs: {})", log_dir.display());
    if let Some(path) = env::var_os("SUMMARY").filter(|s| !s.is_empty()) {
        fs::write(&path, format!("{summary}\n")).ctx("write SUMMARY")?;
    }
    failed.is_empty().then_some(()).ok_or_else(|| err(summary))
}

#[derive(Debug)]
struct RunOnDeviceOpts {
    device: String,
    lib: PathBuf,
    binary: PathBuf,
    data: Vec<(String, String)>,
    env_vars: Vec<(String, String)>,
    pass_args: Vec<String>,
}

fn parse_run_on_device(args: &[&str]) -> Result<RunOnDeviceOpts> {
    if args.len() < 3 || args[0].starts_with('-') || args[1].starts_with('-') || args[2].starts_with('-') {
        return Err(usage(RUN_ON_DEVICE_USAGE));
    }
    let mut opts = RunOnDeviceOpts {
        device: args[0].to_owned(),
        lib: PathBuf::from(args[1]),
        binary: PathBuf::from(args[2]),
        data: vec![],
        env_vars: vec![],
        pass_args: vec![],
    };
    let mut i = 3;
    while i < args.len() {
        match args[i] {
            "--data" if i + 1 < args.len() => {
                opts.data.extend(parse_pairs(&[args[i + 1]])?);
                i += 2;
            }
            "--env" if i + 1 < args.len() => {
                opts.env_vars.extend(parse_pairs(&[args[i + 1]])?);
                i += 2;
            }
            "--" => {
                opts.pass_args.extend(args[i + 1..].iter().map(|s| (*s).to_owned()));
                break;
            }
            _ => return Err(usage(RUN_ON_DEVICE_USAGE)),
        }
    }
    check_unique_dests(&opts.data)?;
    Ok(opts)
}

fn env_json(vars: &[(String, String)]) -> Option<String> {
    if vars.is_empty() {
        return None;
    }
    let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
    let body: Vec<String> = vars
        .iter()
        .map(|(k, v)| format!("\"{}\":\"{}\"", esc(k), esc(v)))
        .collect();
    Some(format!("{{{}}}", body.join(",")))
}

fn pipe_bytes(program: &str, args: &[&str], input: &[u8]) -> Result<Vec<u8>> {
    let mut child = clean_cmd(program)?
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .ctx(program)?;
    child.stdin.take().expect("piped").write_all(input).ctx(program)?;
    let out = child.wait_with_output().ctx(program)?;
    out.status
        .success()
        .then_some(out.stdout)
        .ok_or_else(|| err(format!("{program} exited with {}", out.status)))
}

fn find_profile_and_identity(team: &str, work: &Path) -> Result<(PathBuf, String, String)> {
    let prof_dir = home_dir()?.join("Library/Developer/Xcode/UserData/Provisioning Profiles");
    let mut profiles: Vec<PathBuf> = fs::read_dir(&prof_dir)
        .ctx(prof_dir.display())?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|ext| ext == "mobileprovision"))
        .collect();
    profiles.sort();
    let plist = work.join("profile.plist");
    let mut chosen = None;
    'want: for want in [format!("{team}.{TESTS_BUNDLE}"), format!("{team}.*")] {
        for p in &profiles {
            let Ok(out) = clean_cmd("/usr/bin/security")?
                .args(["cms", "-D", "-i"])
                .arg(p)
                .output()
            else {
                continue;
            };
            if !out.status.success() {
                continue;
            }
            fs::write(&plist, &out.stdout).ctx("write profile.plist")?;
            let id = capture(
                clean_cmd("/usr/bin/plutil")?
                    .args(["-extract", "Entitlements.application-identifier", "raw", "-o", "-"])
                    .arg(&plist),
            );
            if id.is_ok_and(|s| s == want) {
                chosen = Some(p.clone());
                break 'want;
            }
        }
    }
    let profile = chosen.ok_or_else(|| err(format!("no development profile for {TESTS_BUNDLE} in team {team}")))?;
    let mut kernel = String::new();
    for key in [
        "com.apple.developer.kernel.extended-virtual-addressing",
        "com.apple.developer.kernel.increased-memory-limit",
    ] {
        let out = clean_cmd("/usr/libexec/PlistBuddy")?
            .args(["-c", &format!("Print :Entitlements:{key}")])
            .arg(&plist)
            .output()
            .ctx("PlistBuddy")?;
        if out.status.success() && String::from_utf8_lossy(&out.stdout).trim() == "true" {
            kernel.push_str(&format!("  <key>{key}</key><true/>\n"));
        }
    }
    let name = capture(
        clean_cmd("/usr/bin/plutil")?
            .args(["-extract", "Name", "raw", "-o", "-"])
            .arg(&plist),
    )?;
    println!("profile: {name}");
    let identities = capture(clean_cmd("/usr/bin/security")?.args(["find-identity", "-v", "-p", "codesigning"]))?;
    for i in 0..10 {
        let out = clean_cmd("/usr/bin/plutil")?
            .args(["-extract", &format!("DeveloperCertificates.{i}"), "raw", "-o", "-"])
            .arg(&plist)
            .output()
            .ctx("plutil cert")?;
        if !out.status.success() {
            break;
        }
        let der = pipe_bytes("/usr/bin/base64", &["-d"], &out.stdout)?;
        let sha_out = pipe_bytes("/usr/bin/shasum", &["-a", "1"], &der)?;
        let hash = String::from_utf8_lossy(&sha_out)
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_ascii_uppercase();
        if !hash.is_empty() && identities.contains(&hash) {
            return Ok((profile, kernel, hash));
        }
    }
    Err(err("no signing identity in this keychain matches the profile"))
}

pub(crate) fn run_on_device(args: &[&str]) -> Result<()> {
    let opts = parse_run_on_device(args)?;
    let (team, work) = (read_team()?, TempDir::new("barz-run-on-device")?);
    let (profile, kernel, identity) = find_profile_and_identity(&team, &work.0)?;

    let app = work.0.join("BarzTests.app");
    let fw = app.join("Frameworks");
    fs::create_dir_all(&fw).ctx(fw.display())?;
    let bin = app.join("BarzTests");
    fs::copy(&opts.binary, &bin).ctx("copy test binary")?;
    for lib_name in ["libLiteRt.dylib", "libLiteRtMetalAccelerator.dylib"] {
        fs::copy(opts.lib.join(lib_name), fw.join(lib_name)).ctx(lib_name)?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for p in [
            &bin,
            &fw.join("libLiteRt.dylib"),
            &fw.join("libLiteRtMetalAccelerator.dylib"),
        ] {
            let mode = fs::metadata(p).ctx(p.display())?.permissions().mode() | 0o200;
            fs::set_permissions(p, fs::Permissions::from_mode(mode)).ctx(p.display())?;
        }
    }
    let _ = clean_cmd("/usr/bin/xcrun")?
        .args(["install_name_tool", "-add_rpath", "@executable_path/Frameworks"])
        .arg(&bin)
        .stderr(Stdio::null())
        .status();
    fs::copy(&profile, app.join("embedded.mobileprovision")).ctx("embedded.mobileprovision")?;
    let info_plist = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
         <plist version=\"1.0\"><dict>\n  \
         <key>CFBundleIdentifier</key><string>{TESTS_BUNDLE}</string>\n  \
         <key>CFBundleExecutable</key><string>BarzTests</string>\n  \
         <key>CFBundleName</key><string>BarzTests</string>\n  \
         <key>CFBundlePackageType</key><string>APPL</string>\n  \
         <key>CFBundleShortVersionString</key><string>0.0.1</string>\n  \
         <key>CFBundleVersion</key><string>1</string>\n  \
         <key>CFBundleSupportedPlatforms</key><array><string>iPhoneOS</string></array>\n  \
         <key>MinimumOSVersion</key><string>16.0</string>\n  \
         <key>UIDeviceFamily</key><array><integer>1</integer></array>\n  \
         <key>UIFileSharingEnabled</key><true/>\n  \
         <key>UILaunchScreen</key><dict/>\n  \
         <key>UIApplicationSceneManifest</key><dict>\n    \
         <key>UIApplicationSupportsMultipleScenes</key><false/>\n    \
         <key>UISceneConfigurations</key><dict>\n      \
         <key>UIWindowSceneSessionRoleApplication</key><array><dict>\n        \
         <key>UISceneConfigurationName</key><string>Default</string>\n        \
         <key>UISceneDelegateClassName</key><string>BarzTestScene</string>\n      \
         </dict></array>\n    \
         </dict>\n  \
         </dict>\n\
         </dict></plist>\n"
    );
    fs::write(app.join("Info.plist"), info_plist).ctx("Info.plist")?;
    let ent_path = work.0.join("entitlements.plist");
    let ent = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
         <plist version=\"1.0\"><dict>\n  \
         <key>application-identifier</key><string>{team}.{TESTS_BUNDLE}</string>\n  \
         <key>com.apple.developer.team-identifier</key><string>{team}</string>\n  \
         <key>get-task-allow</key><true/>\n\
         {kernel}</dict></plist>\n"
    );
    fs::write(&ent_path, ent).ctx("entitlements.plist")?;

    for f in fs::read_dir(&fw).ctx(fw.display())? {
        run_ok(
            clean_cmd("/usr/bin/codesign")?
                .args(["-f", "-s", &identity])
                .arg(f.ctx("fw")?.path()),
        )?;
    }
    run_ok(
        clean_cmd("/usr/bin/codesign")?
            .args(["-f", "-s", &identity, "--entitlements"])
            .arg(&ent_path)
            .arg(&app),
    )?;
    run_ok(
        devicectl(&["device", "install", "app", "--device", &opts.device])?
            .arg(&app)
            .stdout(Stdio::null()),
    )?;
    println!("installed {TESTS_BUNDLE} on {}", opts.device);
    devicectl_copy_data(&opts.device, TESTS_BUNDLE, &opts.data, CopySkip::StoreRoot)?;

    let mut launch = devicectl(&[
        "device",
        "process",
        "launch",
        "--device",
        &opts.device,
        "--console",
        "--terminate-existing",
    ])?;
    if let Some(json) = env_json(&opts.env_vars) {
        launch.args(["--environment-variables", &json]);
    }
    launch.arg(TESTS_BUNDLE).args(&opts.pass_args);
    run_ok(&mut launch)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_interleaved_test_result() {
        let log = "INFO logtest result: ok. 12 passed; 0 failed\nI0000 noise test result: FAILED. 3 passed; 1 failed";
        assert_eq!(parse_test_result(log), Some((false, 3)));
        assert_eq!(
            parse_test_result("prefix test result: ok. 7 passed; 0 failed"),
            Some((true, 7))
        );
        assert_eq!(parse_test_result("no verdict"), None);
    }

    #[test]
    fn detects_lock_and_availability() {
        assert!(device_available("Phone  available (paired)\n", "Phone"));
        assert!(!device_available("Phone  unavailable\n", "Phone"));
        assert!(is_passcode_required("  passcodeRequired: true\n"));
        assert!(!is_passcode_required("  passcodeRequired: false\n"));
        assert!(log_shows_locked("Error: The device is locked."));
    }

    #[test]
    fn device_tests_rejects_unknown_flags() {
        assert_eq!(parse_device_tests(&["--help"]).unwrap_err().0, 2);
        assert_eq!(parse_device_tests(&["--data", "K"]).unwrap_err().0, 2);
        assert_eq!(
            parse_device_tests(&["--data", "A", "/dir1/same.txt", "--data", "B", "/dir2/same.txt"])
                .unwrap_err()
                .0,
            2
        );
        let ok = parse_device_tests(&["--build", "--data", "BARZ_X", "/nix/store/abc-data", "barz-gen"]).unwrap();
        assert!(
            ok.build && ok.only == ["barz-gen"] && ok.env == [("BARZ_X".into(), "~/Documents/data/abc-data".into())]
        );
    }

    #[test]
    fn tests_txt_preserves_spaces_and_rejects_malformed_row() {
        let ok =
            parse_tests_txt("barz-gen smoke test /path/with spaces/smoke-abc\n\nbarz-track lib lib /p/lib\n").unwrap();
        assert_eq!(ok.len(), 2);
        assert_eq!(ok[0].exe, "/path/with spaces/smoke-abc");
        assert!(parse_tests_txt("barz-gen smoke test /ok\nbad-row-only-two fields\n").is_err());
        assert!(parse_tests_txt("barz-gen smoke test   \n").is_err());
    }

    #[test]
    fn run_on_device_rejects_dropped_each_test_and_escapes_env_json() {
        assert_eq!(
            parse_run_on_device(&["dev", "lib", "bin", "--each-test"])
                .unwrap_err()
                .0,
            2
        );
        assert_eq!(parse_run_on_device(&["dev", "lib", "bin", "--help"]).unwrap_err().0, 2);
        assert_eq!(
            parse_run_on_device(&[
                "dev",
                "lib",
                "bin",
                "--data",
                "/a=Documents/x",
                "--data",
                "/b=Documents/x"
            ])
            .unwrap_err()
            .0,
            2
        );
        let ok = parse_run_on_device(&["dev", "lib", "bin", "--env", "A=1", "--", "--test-threads=1"]).unwrap();
        assert_eq!(ok.pass_args, ["--test-threads=1"]);
        assert_eq!(env_json(&[]), None);
        assert_eq!(
            env_json(&[("K".into(), "a\"b\\c".into())]).unwrap(),
            r#"{"K":"a\"b\\c"}"#
        );
    }
}
