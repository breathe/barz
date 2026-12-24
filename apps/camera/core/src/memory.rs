//! This process's memory footprint, for the camera app's `memory` events.
//!
//! On macOS and iOS this is the physical footprint (`proc_pid_rusage`, `RUSAGE_INFO_V4`),
//! which counts Metal GPU buffers as well as the process's pages — the measure iOS's jetsam
//! enforces. On iOS it also reads `os_proc_available_memory`, the headroom left before the
//! system terminates the app. On Linux and Android it reads `/proc/self/status` (`VmRSS` and
//! `VmHWM`), which counts mapped pages touched but not a GPU driver's buffers. `peak_bytes`
//! is the process-lifetime peak since launch.

/// One reading of this process's memory, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Memory {
    /// Current footprint (macOS/iOS physical footprint; Linux/Android VmRSS).
    pub now_bytes: u64,
    /// Process-lifetime peak since launch (macOS/iOS lifetime max physical footprint;
    /// Linux/Android VmHWM).
    pub peak_bytes: u64,
    /// Headroom remaining before jetsam terminates the process (iOS only).
    pub available_bytes: Option<u64>,
}

// libproc's, which iOS has as macOS does; the libc crate declares it for macOS only.
#[cfg(any(target_os = "macos", target_os = "ios"))]
unsafe extern "C" {
    fn proc_pid_rusage(pid: libc::c_int, flavor: libc::c_int, buffer: *mut libc::rusage_info_t) -> libc::c_int;
}

// <os/proc.h>, available on iOS 13+.
#[cfg(target_os = "ios")]
unsafe extern "C" {
    fn os_proc_available_memory() -> usize;
}

/// Parses `VmRSS:` and `VmHWM:` (in KiB) from `/proc/self/status`.
#[cfg(any(test, not(any(target_os = "macos", target_os = "ios"))))]
fn parse_proc_status(status: &str) -> Option<Memory> {
    let bytes = |key: &str| {
        status
            .lines()
            .find_map(|line| line.strip_prefix(key))
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|value| value.parse::<u64>().ok())
            .and_then(|kib| kib.checked_mul(1024))
    };
    Some(Memory {
        now_bytes: bytes("VmRSS:")?,
        peak_bytes: bytes("VmHWM:")?,
        available_bytes: None,
    })
}

/// This process's memory now, or `None` if the operating system probe fails.
pub fn current() -> Option<Memory> {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        // Safety: a zeroed rusage_info_v4 is valid, and proc_pid_rusage writes one.
        let mut info: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
        let ok = unsafe {
            proc_pid_rusage(
                libc::getpid(),
                libc::RUSAGE_INFO_V4,
                (&mut info as *mut libc::rusage_info_v4).cast(),
            )
        };
        if ok != 0 {
            return None;
        }
        #[cfg(target_os = "ios")]
        let available_bytes = Some(unsafe { os_proc_available_memory() } as u64);
        #[cfg(not(target_os = "ios"))]
        let available_bytes = None;
        Some(Memory {
            now_bytes: info.ri_phys_footprint,
            peak_bytes: info.ri_lifetime_max_phys_footprint,
            available_bytes,
        })
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        parse_proc_status(&status)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn current_reports_nonzero_footprint() {
        let reading = current().expect("the OS memory probe succeeds");
        assert!(reading.now_bytes > 0, "{reading:?}");
        assert!(reading.peak_bytes >= reading.now_bytes, "{reading:?}");
        #[cfg(target_os = "ios")]
        assert!(reading.available_bytes.is_some(), "{reading:?}");
        #[cfg(not(target_os = "ios"))]
        assert!(reading.available_bytes.is_none(), "{reading:?}");
    }

    #[test]
    fn parse_proc_status_reads_rss_and_hwm() {
        let sample = "Name:\tbarz\nVmHWM:\t  123456 kB\nVmRSS:\t  100000 kB\n";
        let reading = parse_proc_status(sample).unwrap();
        assert_eq!(
            reading,
            Memory {
                now_bytes: 100_000 * 1024,
                peak_bytes: 123_456 * 1024,
                available_bytes: None,
            }
        );
        assert!(parse_proc_status("Name:\tbarz\n").is_none());
    }
}
