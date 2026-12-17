//! What barz's tests share, as a dev-dependency only.
//!
//! The GPU tests (every test named `*gpu*`) run in their own check, `tests-gpu`, which the
//! flake gives the machine's GPU and marks with `BARZ_GPU_REQUIRED=1`. There a test that
//! finds no GPU, or whose GPU delegate picked a software renderer, fails. Anywhere else (a
//! plain `cargo test`, the CPU tests' check) a machine without a GPU skips them, saying why.

use std::io::Read;
use std::os::fd::{FromRawFd, OwnedFd};

/// Whether the check running this test promises the GPU (`tests-gpu`, flake.nix).
pub fn gpu_required() -> bool {
    std::env::var_os("BARZ_GPU_REQUIRED").is_some()
}

/// Whether this machine offers a GPU device to this process: Metal on macOS (always); on
/// Linux a render node, since without one Vulkan offers only llvmpipe. Where the check
/// promises the GPU, none is a failure; elsewhere the caller skips, as this prints.
pub fn gpu_present() -> bool {
    let present = !cfg!(target_os = "linux") || render_nodes() > 0;
    if !present {
        assert!(
            !gpu_required(),
            "BARZ_GPU_REQUIRED: this check is given the GPU, but /dev/dri holds no render node"
        );
        eprintln!("skipped: no GPU device (/dev/dri)");
    }
    present
}

fn render_nodes() -> usize {
    std::fs::read_dir("/dev/dri")
        .map(|d| {
            d.flatten()
                .filter(|e| e.file_name().to_string_lossy().starts_with("renderD"))
                .count()
        })
        .unwrap_or(0)
}

/// Runs `compile`, which compiles a model for the GPU, and asserts from what the GPU
/// delegate logged meanwhile that it chose hardware: on Linux, Dawn's
/// `Selected adapter: …, adapterType=…` names neither a CPU adapter nor a software renderer
/// (llvmpipe, lavapipe, SwiftShader); on macOS, the Metal delegate created a Metal device,
/// which is always hardware (Apple has no software Metal renderer; the iOS simulator's Metal
/// is the Mac's GPU).
///
/// The log is the process's standard error, read through a pipe while `compile` runs and
/// written back after; nextest runs each test in a process of its own, so only this test's
/// output is in it.
pub fn on_gpu_hardware<T>(compile: impl FnOnce() -> T) -> T {
    let (out, log) = capture_stderr(compile);
    assert_hardware(&log);
    out
}

/// The assertion of [`on_gpu_hardware`] on a log already captured.
pub fn assert_hardware(log: &str) {
    if cfg!(any(target_os = "macos", target_os = "ios")) {
        assert!(
            log.contains("Created a Metal device") || log.contains("Created Metal device"),
            "no Metal device was created while compiling for the GPU; the log:\n{log}"
        );
        return;
    }
    let adapter = log
        .lines()
        .find_map(|l| l.split_once("Selected adapter: ").map(|(_, a)| a))
        .unwrap_or_else(|| panic!("the GPU delegate named no adapter while compiling; the log:\n{log}"));
    let lower = adapter.to_lowercase();
    let software = ["adaptertype=cpu", "llvmpipe", "lavapipe", "swiftshader"];
    assert!(
        !software.iter().any(|s| lower.contains(s)),
        "the GPU delegate chose a software renderer, not the GPU: {adapter}"
    );
    eprintln!("GPU adapter: {adapter}");
}

/// Runs `f` with this process's standard error going to a pipe; returns what was written,
/// having written it back to standard error.
fn capture_stderr<T>(f: impl FnOnce() -> T) -> (T, String) {
    // Safety: plain descriptor calls; each descriptor made is closed or owned before return.
    unsafe {
        let mut fds = [0; 2];
        assert_eq!(libc::pipe(fds.as_mut_ptr()), 0, "pipe");
        let saved = libc::dup(2);
        assert!(saved >= 0, "dup");
        assert!(libc::dup2(fds[1], 2) >= 0, "dup2");
        libc::close(fds[1]);
        let mut reader = std::fs::File::from(OwnedFd::from_raw_fd(fds[0]));
        let drain = std::thread::spawn(move || {
            let mut bytes = Vec::new();
            reader
                .read_to_end(&mut bytes)
                .expect("reading the captured standard error");
            bytes
        });
        let out = f();
        // Standard error again; the pipe's last writer closes, and the drain ends.
        libc::dup2(saved, 2);
        libc::close(saved);
        let log = String::from_utf8_lossy(&drain.join().expect("the drain")).into_owned();
        eprint!("{log}");
        (out, log)
    }
}

/// This process's memory, in bytes: what it holds now and the most it has held.
#[derive(Debug, Clone, Copy)]
pub struct Memory {
    /// macOS: the physical footprint, which counts GPU (Metal) buffers as well as the
    /// process's pages. Linux: the resident set (VmRSS), which counts mapped file pages
    /// touched but not a GPU driver's buffers.
    pub now: u64,
    /// The largest `now` has been (macOS: lifetime max footprint; Linux: VmHWM).
    pub peak: u64,
}

/// This process's memory now.
pub fn memory() -> Memory {
    #[cfg(target_os = "macos")]
    {
        // Safety: a zeroed rusage_info_v4 is valid, and proc_pid_rusage writes one.
        unsafe {
            let mut info: libc::rusage_info_v4 = std::mem::zeroed();
            let ok = libc::proc_pid_rusage(
                libc::getpid(),
                libc::RUSAGE_INFO_V4,
                (&mut info as *mut libc::rusage_info_v4).cast(),
            );
            assert_eq!(ok, 0, "proc_pid_rusage");
            Memory {
                now: info.ri_phys_footprint,
                peak: info.ri_lifetime_max_phys_footprint,
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let status = std::fs::read_to_string("/proc/self/status").expect("/proc/self/status");
        let kib = |key: &str| {
            status
                .lines()
                .find_map(|l| l.strip_prefix(key))
                .and_then(|v| v.split_whitespace().next())
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0)
                * 1024
        };
        Memory {
            now: kib("VmRSS:"),
            peak: kib("VmHWM:"),
        }
    }
}
