//! Memory mapping (zero-copy read-only view of GGUF), process RAM reporting,
//! and pure-Rust SHA-256 verification.

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

/// Read-only memory-mapped file region.
/// Uses native Win32 `CreateFileMappingW` + `MapViewOfFile` on Windows,
/// and falls back to `fs::read` on non-Windows targets.
pub struct MappedFile {
    #[cfg(windows)]
    ptr: *const u8,
    #[cfg(windows)]
    len: usize,
    #[cfg(windows)]
    map_handle: isize,
    #[cfg(windows)]
    _file: File,
    #[cfg(not(windows))]
    data: Vec<u8>,
}

// Safety: Read-only mapping of an immutable file.
unsafe impl Send for MappedFile {}
unsafe impl Sync for MappedFile {}

impl MappedFile {
    pub fn open(path: &Path) -> io::Result<Self> {
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            let file = File::open(path)?;
            let len = file.metadata()?.len() as usize;
            if len == 0 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "Empty file"));
            }
            let handle = file.as_raw_handle() as isize;
            const PAGE_READONLY: u32 = 0x02;
            const FILE_MAP_READ: u32 = 0x0004;

            extern "system" {
                fn CreateFileMappingW(
                    file: isize,
                    security: *const core::ffi::c_void,
                    protect: u32,
                    max_size_high: u32,
                    max_size_low: u32,
                    name: *const u16,
                ) -> isize;
                fn MapViewOfFile(
                    mapping: isize,
                    desired_access: u32,
                    file_offset_high: u32,
                    file_offset_low: u32,
                    number_of_bytes_to_map: usize,
                ) -> *const u8;
            }

            let map_handle = unsafe { CreateFileMappingW(handle, std::ptr::null(), PAGE_READONLY, 0, 0, std::ptr::null()) };
            if map_handle == 0 {
                return Err(io::Error::last_os_error());
            }
            let ptr = unsafe { MapViewOfFile(map_handle, FILE_MAP_READ, 0, 0, 0) };
            if ptr.is_null() {
                extern "system" {
                    fn CloseHandle(h: isize) -> i32;
                }
                unsafe { CloseHandle(map_handle) };
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                ptr,
                len,
                map_handle,
                _file: file,
            })
        }

        #[cfg(not(windows))]
        {
            let data = std::fs::read(path)?;
            Ok(Self { data })
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        #[cfg(windows)]
        unsafe {
            std::slice::from_raw_parts(self.ptr, self.len)
        }
        #[cfg(not(windows))]
        {
            &self.data
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        #[cfg(windows)]
        {
            self.len
        }
        #[cfg(not(windows))]
        {
            self.data.len()
        }
    }

    /// Touch every 4 KiB page so Windows loads the entire GGUF model into physical RAM
    /// upfront (eliminates page faults and disk stalls during inference).
    pub fn prefault_all(&self) {
        let slice = self.as_slice();
        let mut acc: u8 = 0;
        let mut i = 0usize;
        while i < slice.len() {
            acc = acc.wrapping_add(unsafe { std::ptr::read_volatile(&slice[i]) });
            i += 4096;
        }
        if !slice.is_empty() {
            acc = acc.wrapping_add(unsafe { std::ptr::read_volatile(&slice[slice.len() - 1]) });
        }
        std::hint::black_box(acc);
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(windows)]
impl Drop for MappedFile {
    fn drop(&mut self) {
        extern "system" {
            fn UnmapViewOfFile(base_addr: *const u8) -> i32;
            fn CloseHandle(h: isize) -> i32;
        }
        unsafe {
            UnmapViewOfFile(self.ptr);
            CloseHandle(self.map_handle);
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MemoryStats {
    pub process_rss_bytes: u64,
    pub total_system_bytes: u64,
    pub avail_system_bytes: u64,
}

/// Query current process working set (RSS) and system RAM on Windows.
pub fn query_memory_stats() -> MemoryStats {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct ProcessMemoryCounters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }

        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }

        extern "system" {
            fn GetCurrentProcess() -> isize;
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        #[link(name = "psapi")]
        extern "system" {
            fn GetProcessMemoryInfo(
                process: isize,
                ppsmem_counters: *mut ProcessMemoryCounters,
                cb: u32,
            ) -> i32;
        }

        let mut rss = 0u64;
        unsafe {
            let mut pmc = std::mem::zeroed::<ProcessMemoryCounters>();
            pmc.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
            if GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) != 0 {
                rss = pmc.working_set_size as u64;
            }
        }

        let mut total = 0u64;
        let mut avail = 0u64;
        unsafe {
            let mut ms = std::mem::zeroed::<MemoryStatusEx>();
            ms.dw_length = std::mem::size_of::<MemoryStatusEx>() as u32;
            if GlobalMemoryStatusEx(&mut ms) != 0 {
                total = ms.ull_total_phys;
                avail = ms.ull_avail_phys;
            }
        }

        MemoryStats {
            process_rss_bytes: rss,
            total_system_bytes: total,
            avail_system_bytes: avail,
        }
    }

    #[cfg(not(windows))]
    {
        MemoryStats {
            process_rss_bytes: 0,
            total_system_bytes: 0,
            avail_system_bytes: 0,
        }
    }
}

pub fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GiB", b / GB)
    } else if b >= MB {
        format!("{:.1} MiB", b / MB)
    } else if b >= KB {
        format!("{:.1} KiB", b / KB)
    } else {
        format!("{} B", bytes)
    }
}

/// Pure-Rust streaming SHA-256 checksum calculator for model integrity verification.
pub fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024]; // 1 MiB reusable buffer
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len += data.len() as u64;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: [u8; 64] = data[..64].try_into().unwrap();
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = String::with_capacity(64);
        for word in &self.state {
            out.push_str(&format!("{:08x}", word));
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}
