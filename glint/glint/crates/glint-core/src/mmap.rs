//! Thin, dependency-free mmap + aligned buffer helpers.

use std::fs::File;
use std::io;
use std::os::unix::io::AsRawFd;

pub struct Mmap {
    ptr: *mut u8,
    len: usize,
}
unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

impl Mmap {
    pub fn open(file: &File) -> io::Result<Mmap> {
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Ok(Mmap { ptr: std::ptr::NonNull::dangling().as_ptr(), len: 0 });
        }
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Mmap { ptr: ptr as *mut u8, len })
    }
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn advise(&self, off: usize, len: usize, advice: libc::c_int) {
        if self.len == 0 {
            return;
        }
        let page = 4096usize;
        let start = off & !(page - 1);
        let end = (off + len).min(self.len);
        if end <= start {
            return;
        }
        unsafe {
            libc::madvise(self.ptr.add(start) as *mut libc::c_void, end - start, advice);
        }
    }
}
impl Drop for Mmap {
    fn drop(&mut self) {
        if self.len > 0 {
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

/// Heap buffer aligned to 64 KiB (satisfies O_DIRECT and cache-line alignment).
pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
    gpu: bool,
}
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

pub const BUF_ALIGN: usize = 65536;

impl AlignedBuf {
    pub fn new(len: usize) -> AlignedBuf {
        let cap = len.div_ceil(BUF_ALIGN) * BUF_ALIGN;
        // GPU-visible shared memory when the Adreno backend is on (zero-copy)
        if let Some(p) = crate::gpu::alloc(cap.max(BUF_ALIGN), BUF_ALIGN) {
            return AlignedBuf { ptr: p, len: cap.max(BUF_ALIGN), gpu: true };
        }
        let layout = std::alloc::Layout::from_size_align(cap.max(BUF_ALIGN), BUF_ALIGN).unwrap();
        let ptr = unsafe { std::alloc::alloc(layout) };
        assert!(!ptr.is_null(), "out of memory allocating {len} bytes");
        AlignedBuf { ptr, len: cap.max(BUF_ALIGN), gpu: false }
    }
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
    pub fn len(&self) -> usize {
        self.len
    }
}
impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if self.gpu {
            crate::gpu::free(self.ptr);
            return;
        }
        let layout = std::alloc::Layout::from_size_align(self.len, BUF_ALIGN).unwrap();
        unsafe { std::alloc::dealloc(self.ptr, layout) }
    }
}

/// pread the full range, retrying on short reads.
pub fn pread_exact(fd: libc::c_int, buf: &mut [u8], mut off: u64) -> io::Result<()> {
    let mut done = 0usize;
    while done < buf.len() {
        let n = unsafe {
            libc::pread(
                fd,
                buf.as_mut_ptr().add(done) as *mut libc::c_void,
                buf.len() - done,
                off as libc::off_t,
            )
        };
        if n < 0 {
            let e = io::Error::last_os_error();
            if e.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(e);
        }
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short read"));
        }
        done += n as usize;
        off += n as u64;
    }
    Ok(())
}

/// Bytes the kernel reports as available (MemAvailable), or None.
pub fn mem_available() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.trim().trim_end_matches("kB").trim().parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}
