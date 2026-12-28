//! Bare-metal OS bindings with zero external crate dependencies.
//! Provides zero-copy mmap/madvise/mlock, exact RSS memory queries,
//! Apple Silicon P-core detection, signal handling, and UTC timestamps.

use std::fs::File;
use std::io;
use std::ops::Deref;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);

pub fn shutdown_requested() -> bool {
    SHUTDOWN_REQUESTED.load(Ordering::Relaxed)
}

#[allow(dead_code)]
pub fn request_shutdown() {
    SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
}

#[cfg(unix)]
pub fn install_signal_handlers() {
    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;
    extern "C" fn handle_sig(_sig: i32) {
        SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
    }
    extern "C" {
        fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    }
    unsafe {
        signal(SIGINT, handle_sig);
        signal(SIGTERM, handle_sig);
    }
}

#[cfg(not(unix))]
pub fn install_signal_handlers() {}

/// Zero-copy read-only memory-mapped file.
pub struct Mmap {
    #[cfg(unix)]
    ptr: *mut u8,
    #[cfg(unix)]
    len: usize,
    #[cfg(not(unix))]
    data: Vec<u8>,
}

// SAFETY: The mapped region is immutable read-only memory (`PROT_READ`) and lives
// until `Drop` calls `munmap`.
unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

impl Mmap {
    /// Empty placeholder mapping (used by non-GGUF safetensors models).
    pub fn empty() -> Self {
        #[cfg(unix)]
        {
            Self {
                ptr: std::ptr::null_mut(),
                len: 0,
            }
        }
        #[cfg(not(unix))]
        {
            Self { data: Vec::new() }
        }
    }

    #[cfg(unix)]
    pub fn open<P: AsRef<Path>>(path: P, lock_memory: bool) -> io::Result<Self> {
        use std::os::unix::io::AsRawFd;

        const PROT_READ: i32 = 0x01;
        const MAP_PRIVATE: i32 = 0x02;
        #[cfg(target_os = "macos")]
        const MAP_SHARED: i32 = 0x01;
        const MADV_NORMAL: i32 = 0;
        const MADV_WILLNEED: i32 = 3;

        extern "C" {
            fn mmap(
                addr: *mut u8,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: i64,
            ) -> *mut u8;
            fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
            fn mlock(addr: *const u8, len: usize) -> i32;
        }

        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "cannot mmap empty file",
            ));
        }

        let map = |flags| unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                flags,
                file.as_raw_fd(),
                0,
            )
        };
        // On macOS, Metal can make shared file pages resident without paying
        // the copy-on-write cost of wiring a private mapping. Keep PROT_READ.
        // Model files must remain immutable while loaded, including on disk.
        #[cfg(target_os = "macos")]
        let ptr = {
            let shared = map(MAP_SHARED);
            if shared == usize::MAX as *mut u8 {
                map(MAP_PRIVATE)
            } else {
                shared
            }
        };
        #[cfg(not(target_os = "macos"))]
        let ptr = map(MAP_PRIVATE);
        if ptr == usize::MAX as *mut u8 {
            return Err(io::Error::last_os_error());
        }

        unsafe {
            // Keep MADV_NORMAL so macOS VM does not aggressively evict randomly accessed MoE / looped pages.
            madvise(ptr, len, MADV_NORMAL);
            if lock_memory {
                madvise(ptr, len, MADV_WILLNEED);
                let _ = mlock(ptr, len);
            }
        }

        Ok(Self { ptr, len })
    }

    #[cfg(not(unix))]
    pub fn open<P: AsRef<Path>>(path: P, _lock_memory: bool) -> io::Result<Self> {
        let data = std::fs::read(path)?;
        if data.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "cannot read empty file",
            ));
        }
        Ok(Self { data })
    }

    #[inline]
    pub fn len(&self) -> usize {
        #[cfg(unix)]
        {
            self.len
        }
        #[cfg(not(unix))]
        {
            self.data.len()
        }
    }

    #[allow(dead_code)]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Deref for Mmap {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        #[cfg(unix)]
        unsafe {
            if self.len == 0 || self.ptr.is_null() {
                &[]
            } else {
                std::slice::from_raw_parts(self.ptr, self.len)
            }
        }
        #[cfg(not(unix))]
        {
            &self.data
        }
    }
}

#[cfg(unix)]
impl Drop for Mmap {
    fn drop(&mut self) {
        extern "C" {
            fn munmap(addr: *mut u8, len: usize) -> i32;
        }
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                munmap(self.ptr, self.len);
            }
        }
    }
}

/// Optimal default worker thread count for memory-bandwidth-bound LLM matvec.
/// On Apple Silicon, returns the exact number of Performance cores (`perflevel0`),
/// avoiding slowdowns caused by synchronizing with slower Efficiency cores.
pub fn default_thread_count() -> usize {
    #[cfg(target_os = "macos")]
    {
        if let Some(pcores) = sysctl_u32(b"hw.perflevel0.physicalcpu\0") {
            if pcores > 0 {
                return pcores as usize;
            }
        }
        if let Some(phys) = sysctl_u32(b"hw.physicalcpu\0") {
            if phys > 0 {
                return phys as usize;
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Some(phys) = linux_physical_cores() {
            if phys > 0 {
                return phys;
            }
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}

#[cfg(target_os = "linux")]
fn linux_physical_cores() -> Option<usize> {
    let mut cores = std::collections::BTreeSet::new();
    let entries = std::fs::read_dir("/sys/devices/system/cpu").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let s = name.to_string_lossy();
        if !s.starts_with("cpu") || !s[3..].bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let topo = entry.path().join("topology");
        let pkg = std::fs::read_to_string(topo.join("physical_package_id")).ok()?;
        let cid = std::fs::read_to_string(topo.join("core_id")).ok()?;
        cores.insert((pkg.trim().to_string(), cid.trim().to_string()));
    }
    if cores.is_empty() {
        None
    } else {
        Some(cores.len())
    }
}

#[cfg(target_os = "macos")]
fn sysctl_u32(name: &[u8]) -> Option<u32> {
    extern "C" {
        fn sysctlbyname(
            name: *const u8,
            oldp: *mut u8,
            oldlenp: *mut usize,
            newp: *const u8,
            newlen: usize,
        ) -> i32;
    }
    let mut val: u32 = 0;
    let mut len = std::mem::size_of::<u32>();
    let rc = unsafe {
        sysctlbyname(
            name.as_ptr(),
            (&mut val as *mut u32).cast::<u8>(),
            &mut len,
            std::ptr::null(),
            0,
        )
    };
    if rc == 0 && len == std::mem::size_of::<u32>() {
        Some(val)
    } else {
        None
    }
}

/// Live resident set size (RSS) of the current process in bytes.
pub fn current_rss_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        const MACH_TASK_BASIC_INFO: u32 = 20;
        #[repr(C)]
        struct TimeValue {
            seconds: i32,
            microseconds: i32,
        }
        #[repr(C)]
        struct MachTaskBasicInfo {
            virtual_size: u64,
            resident_size: u64,
            resident_size_max: u64,
            user_time: TimeValue,
            system_time: TimeValue,
            policy: i32,
            suspend_count: i32,
        }
        extern "C" {
            fn mach_task_self() -> u32;
            fn task_info(
                target_task: u32,
                flavor: u32,
                task_info_out: *mut u32,
                task_info_out_cnt: *mut u32,
            ) -> i32;
        }
        let mut info = std::mem::MaybeUninit::<MachTaskBasicInfo>::zeroed();
        let mut count = (std::mem::size_of::<MachTaskBasicInfo>() / 4) as u32;
        let rc = unsafe {
            task_info(
                mach_task_self(),
                MACH_TASK_BASIC_INFO,
                info.as_mut_ptr().cast::<u32>(),
                &mut count,
            )
        };
        if rc == 0 {
            return unsafe { info.assume_init().resident_size };
        }
        0
    }

    #[cfg(target_os = "linux")]
    {
        if let Ok(statm) = std::fs::read_to_string("/proc/self/statm") {
            let mut parts = statm.split_whitespace();
            let _total = parts.next();
            if let Some(rss_pages) = parts.next().and_then(|s| s.parse::<u64>().ok()) {
                extern "C" {
                    fn sysconf(name: i32) -> i64;
                }
                const _SC_PAGESIZE: i32 = 30;
                let page_size = unsafe { sysconf(_SC_PAGESIZE) }.max(4096) as u64;
                return rss_pages * page_size;
            }
        }
        0
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        0
    }
}

/// Format current UTC wall-clock time as RFC 3339 / ISO 8601 (`YYYY-MM-DDTHH:MM:SSZ`).
pub fn iso8601_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format_unix_iso8601(secs)
}

pub fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Civil date conversion from Howard Hinnant's algorithm (days since 1970-01-01).
pub fn format_unix_iso8601(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };

    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

/// Format byte sizes cleanly (`12.4 MB`, `318.2 KB`, etc.).
pub fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

/// Detect SIMD backend string for diagnostics.
pub fn simd_backend_name() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return "ARM64 NEON + SDOT";
        }
        return "ARM64 NEON";
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            return "x86_64 AVX-512 VNNI";
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return "x86_64 AVX2 + FMA";
        }
        return "x86_64 SSE2";
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        "Scalar"
    }
}

/// Extract raw socket fd for non-blocking peer disconnect checks without borrowing `TcpStream`.
#[cfg(unix)]
#[inline]
pub fn stream_peer_fd(stream: &std::net::TcpStream) -> i32 {
    use std::os::unix::io::AsRawFd;
    stream.as_raw_fd()
}

#[cfg(not(unix))]
#[inline]
pub fn stream_peer_fd(_stream: &std::net::TcpStream) -> i32 {
    -1
}

/// Non-blocking O(1) check whether a connected TCP socket fd has been closed/reset by its peer.
#[cfg(unix)]
pub fn fd_peer_closed(fd: i32) -> bool {
    if fd < 0 {
        return false;
    }

    #[cfg(target_os = "macos")]
    const MSG_PEEK: i32 = 0x2;
    #[cfg(target_os = "macos")]
    const MSG_DONTWAIT: i32 = 0x80;
    #[cfg(target_os = "macos")]
    const EAGAIN: i32 = 35;

    #[cfg(not(target_os = "macos"))]
    const MSG_PEEK: i32 = 0x2;
    #[cfg(not(target_os = "macos"))]
    const MSG_DONTWAIT: i32 = 0x40;
    #[cfg(not(target_os = "macos"))]
    const EAGAIN: i32 = 11;

    const EINTR: i32 = 4;

    extern "C" {
        fn recv(fd: i32, buf: *mut u8, len: usize, flags: i32) -> isize;
    }

    let mut b = 0u8;
    let n = unsafe { recv(fd, &mut b, 1, MSG_PEEK | MSG_DONTWAIT) };
    if n == 0 {
        return true; // Peer sent FIN
    }
    if n > 0 {
        return false; // Peer has queued bytes / alive
    }
    let err = io::Error::last_os_error().raw_os_error().unwrap_or(0);
    err != EAGAIN && err != EINTR
}

#[cfg(not(unix))]
pub fn fd_peer_closed(_fd: i32) -> bool {
    false
}

/// Non-blocking O(1) check whether a connected TCP client has closed/reset its end of the socket.
#[inline]
pub fn tcp_peer_closed(stream: &std::net::TcpStream) -> bool {
    fd_peer_closed(stream_peer_fd(stream))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{TcpListener, TcpStream};

    #[test]
    fn tcp_peer_closed_detects_disconnect_nonblocking() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).unwrap();
        let (server, _) = listener.accept().unwrap();
        assert!(!tcp_peer_closed(&server), "live peer reported closed");
        drop(client);
        // Allow kernel loopback FIN delivery
        let mut closed = false;
        for _ in 0..50 {
            if tcp_peer_closed(&server) {
                closed = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(closed, "disconnected peer not detected");
    }
}
