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

/// Whether the check running this test promises its data (every check does: the checks' shell, flake.nix).
pub fn data_required() -> bool {
    std::env::var_os("BARZ_DATA_REQUIRED").is_some()
}

/// Whether the test data the variable `var` names is absent, for a test to skip without it.
/// The development shell has none of it, to stay light, and an iPhone is given only what fits
/// it: there the test skips, as this prints. A check promises all its tests read
/// ([`data_required`]), and there an absent one is a failure that names it: a test that
/// returned early would pass, having tested nothing.
pub fn absent(var: &str) -> bool {
    absent_where(var, std::env::var_os(var).is_none(), data_required())
}

fn absent_where(var: &str, absent: bool, required: bool) -> bool {
    if absent {
        assert!(
            !required,
            "BARZ_DATA_REQUIRED: this check promises its test data, but {var} is not set"
        );
        eprintln!("skipped: {var} is given only to its check (`provable run <check>` runs this there)");
    }
    absent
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
    // One capture at a time: standard error is the process's. Two at once (tests on threads
    // of one process, as `cargo test` runs them) would each save the other's pipe as the
    // standard error to restore, and the first one's drain would wait for ever.
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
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
        // Standard error comes back however `f` ends, a panic included: the pipe's last writer
        // closes, and the drain ends.
        struct Restore(i32);
        impl Drop for Restore {
            fn drop(&mut self) {
                // Safety: `self.0` is the saved standard error, open until here.
                unsafe {
                    libc::dup2(self.0, 2);
                    libc::close(self.0);
                }
            }
        }
        let restore = Restore(saved);
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        drop(restore);
        let log = String::from_utf8_lossy(&drain.join().expect("the drain")).into_owned();
        eprint!("{log}");
        match out {
            Ok(out) => (out, log),
            Err(panic) => std::panic::resume_unwind(panic),
        }
    }
}

/// This process's memory, in bytes: what it holds now and the most it has held.
#[derive(Debug, Clone, Copy)]
pub struct Memory {
    /// macOS and iOS: the physical footprint, which counts GPU (Metal) buffers as well as the
    /// process's pages. Linux: the resident set (VmRSS), which counts mapped file pages
    /// touched but not a GPU driver's buffers.
    pub now: u64,
    /// The largest `now` has been (macOS: lifetime max footprint; Linux: VmHWM).
    pub peak: u64,
}

// libproc's, which iOS has as macOS does; the libc crate declares it for macOS only.
#[cfg(any(target_os = "macos", target_os = "ios"))]
unsafe extern "C" {
    fn proc_pid_rusage(pid: libc::c_int, flavor: libc::c_int, buffer: *mut libc::rusage_info_t) -> libc::c_int;
}

#[cfg(target_os = "ios")]
unsafe extern "C" {
    fn os_proc_available_memory() -> usize;
}

/// On iOS, bytes of memory headroom left before jetsam (`os_proc_available_memory`); `None`
/// elsewhere.
pub fn available_memory() -> Option<u64> {
    #[cfg(target_os = "ios")]
    {
        // Safety: plain OS query taking no arguments.
        Some(unsafe { os_proc_available_memory() as u64 })
    }
    #[cfg(not(target_os = "ios"))]
    {
        None
    }
}

/// This process's memory now.
pub fn memory() -> Memory {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        // Safety: a zeroed rusage_info_v4 is valid, and proc_pid_rusage writes one.
        unsafe {
            let mut info: libc::rusage_info_v4 = std::mem::zeroed();
            let ok = proc_pid_rusage(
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
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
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

/// The path test data variable `var` names, a leading `~/` meaning `$HOME`: on an iOS device
/// the app's own data container, the one place the test data can be put, whose absolute path
/// is known only once the app is installed.
pub fn data_path(var: &str) -> std::path::PathBuf {
    let value = std::env::var(var).unwrap_or_else(|_| panic!("{var} is not set"));
    match value.strip_prefix("~/") {
        Some(rest) => std::path::Path::new(&std::env::var("HOME").expect("HOME")).join(rest),
        None => value.into(),
    }
}

/// The XNNPACK weight cache file `BARZ_XNNPACK_WEIGHT_CACHE` names, if any (a leading `~/`
/// is `$HOME`): on an iOS device, where an app's memory is capped, the CPU's packed weights
/// then live in a mapped file instead of in the app's memory.
pub fn xnnpack_weight_cache() -> Option<std::path::PathBuf> {
    std::env::var_os("BARZ_XNNPACK_WEIGHT_CACHE").map(|_| data_path("BARZ_XNNPACK_WEIGHT_CACHE"))
}

#[cfg(test)]
mod tests {
    use super::absent_where;

    #[test]
    fn absent_data_skips_where_it_is_not_promised() {
        assert!(absent_where("BARZ_X", true, false));
        assert!(!absent_where("BARZ_X", false, false));
        assert!(!absent_where("BARZ_X", false, true));
    }

    #[test]
    #[should_panic(expected = "BARZ_X is not set")]
    fn absent_data_fails_where_it_is_promised() {
        absent_where("BARZ_X", true, true);
    }
}
