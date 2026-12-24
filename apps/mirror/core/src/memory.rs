//! Process physical memory footprint sampling for the mirror HUD and self-test.
//!
//! Uses `proc_pid_rusage` (`RUSAGE_INFO_V4`) on Apple platforms (counting Metal GPU buffers
//! alongside process pages) and `/proc/self/status` (`VmRSS`) on Linux.

#[cfg(any(target_os = "macos", target_os = "ios"))]
unsafe extern "C" {
    fn proc_pid_rusage(pid: libc::c_int, flavor: libc::c_int, buffer: *mut libc::rusage_info_t) -> libc::c_int;
}

/// Current physical memory footprint in bytes (`0` if unavailable).
pub fn current_bytes() -> u64 {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        // SAFETY: zeroed `rusage_info_v4` is valid; `proc_pid_rusage` populates it for this pid.
        let mut info: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
        let ok = unsafe {
            proc_pid_rusage(
                libc::getpid(),
                libc::RUSAGE_INFO_V4,
                (&mut info as *mut libc::rusage_info_v4).cast(),
            )
        };
        if ok == 0 { info.ri_phys_footprint } else { 0 }
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find_map(|line| line.strip_prefix("VmRSS:"))
                    .and_then(|rest| rest.split_whitespace().next())
                    .and_then(|v| v.parse::<u64>().ok())
                    .and_then(|kib| kib.checked_mul(1024))
            })
            .unwrap_or(0)
    }
}
