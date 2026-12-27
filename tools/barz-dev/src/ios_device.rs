use crate::ios::devicectl;
use crate::{err, home_dir, repo_root, run_ok, usage, Ctx, Result};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};

const DEVICE_TESTS_USAGE: &str =
    "usage: nix run .#barz-dev -- ios device-tests [--pinned DIR] [--build] [--data VAR PATH]... [PACKAGE[.NAME]]...";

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
    let lib = home_dir()?.join(".cache/barz/ios/litert-iphoneos/lib");
    let log_dir = out_dir.join("device-tests");
    let _ = fs::remove_dir_all(&log_dir);
    fs::create_dir_all(&log_dir).ctx(log_dir.display())?;

    let (mut binaries, mut passed, mut failed, mut first) = (0usize, 0usize, Vec::new(), true);
    for line in tests_txt.lines().filter(|l| !l.trim().is_empty()) {
        let mut cols = line.split_whitespace();
        let (Some(pkg), Some(name), Some(kind), Some(exe)) = (cols.next(), cols.next(), cols.next(), cols.next())
        else {
            continue;
        };
        let label = if kind == "test" {
            format!("{pkg}.{name}")
        } else {
            pkg.to_owned()
        };
        if !opts.only.is_empty() && !opts.only.iter().any(|w| w == &label || w == pkg) {
            continue;
        }
        println!("== {label}");
        let mut cmd = Command::new(root.join("scripts/ios/run-on-device.sh"));
        cmd.arg(&device).arg(&lib).arg(exe).stdin(Stdio::null());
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
        let output = cmd.output().ctx("run-on-device")?;
        let mut raw = String::from_utf8_lossy(&output.stdout).into_owned();
        raw.push_str(&String::from_utf8_lossy(&output.stderr));
        let log_path = log_dir.join(format!("{label}.log"));
        fs::write(&log_path, &raw).ctx(log_path.display())?;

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
        let ok = parse_device_tests(&["--build", "--data", "BARZ_X", "/nix/store/abc-data", "barz-gen"]).unwrap();
        assert!(
            ok.build && ok.only == ["barz-gen"] && ok.env == [("BARZ_X".into(), "~/Documents/data/abc-data".into())]
        );
    }
}
