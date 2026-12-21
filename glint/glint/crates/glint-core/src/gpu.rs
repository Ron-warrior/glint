//! Adreno GPU backend (OpenCL, loaded at runtime with dlopen).
//!
//! The Poco F6's Adreno 735 shares LPDDR5X with the CPU, so weights never move:
//! when the GPU is on, every weight buffer (pinned layers, the streaming ring,
//! lm_head, the drafter) is allocated as *fine-grained SVM*, which both the CPU
//! kernels and the GPU read in place. A matmul is then split by rows: the GPU
//! takes a tuned share while the big cores do the rest, concurrently.
//!
//! The GPU kernel computes exactly what the CPU kernel does: Meta's 4-bit
//! weights ((q + offset) * scale, fp16 per 256 group) against per-token symmetric
//! INT8 activations, integer dot products per group, fp32 epilogue.

use crate::q4::{QActView, Q4};
use std::ffi::{c_void, CString};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

type Ptr = *mut c_void;

#[allow(non_snake_case)]
struct Api {
    clGetPlatformIDs: unsafe extern "C" fn(u32, *mut Ptr, *mut u32) -> i32,
    clGetDeviceIDs: unsafe extern "C" fn(Ptr, u64, u32, *mut Ptr, *mut u32) -> i32,
    clGetDeviceInfo: unsafe extern "C" fn(Ptr, u32, usize, *mut c_void, *mut usize) -> i32,
    clCreateContext: unsafe extern "C" fn(*const isize, u32, *const Ptr, Ptr, Ptr, *mut i32) -> Ptr,
    clCreateCommandQueue: unsafe extern "C" fn(Ptr, Ptr, u64, *mut i32) -> Ptr,
    clCreateProgramWithSource: unsafe extern "C" fn(Ptr, u32, *const *const std::ffi::c_char, *const usize, *mut i32) -> Ptr,
    clBuildProgram: unsafe extern "C" fn(Ptr, u32, *const Ptr, *const std::ffi::c_char, Ptr, Ptr) -> i32,
    clGetProgramBuildInfo: unsafe extern "C" fn(Ptr, Ptr, u32, usize, *mut c_void, *mut usize) -> i32,
    clCreateKernel: unsafe extern "C" fn(Ptr, *const std::ffi::c_char, *mut i32) -> Ptr,
    clSetKernelArg: unsafe extern "C" fn(Ptr, u32, usize, *const c_void) -> i32,
    clSetKernelArgSVMPointer: unsafe extern "C" fn(Ptr, u32, *const c_void) -> i32,
    clSVMAlloc: unsafe extern "C" fn(Ptr, u64, usize, u32) -> Ptr,
    clSVMFree: unsafe extern "C" fn(Ptr, Ptr),
    clEnqueueNDRangeKernel: unsafe extern "C" fn(Ptr, Ptr, u32, *const usize, *const usize, *const usize, u32, *const Ptr, *mut Ptr) -> i32,
    clFlush: unsafe extern "C" fn(Ptr) -> i32,
    clFinish: unsafe extern "C" fn(Ptr) -> i32,
}

const CL_DEVICE_TYPE_GPU: u64 = 1 << 2;
const CL_DEVICE_TYPE_ALL: u64 = 0xFFFF_FFFF;
const CL_DEVICE_NAME: u32 = 0x102B;
const CL_DEVICE_VERSION: u32 = 0x102F;
const CL_DEVICE_MAX_COMPUTE_UNITS: u32 = 0x1002;
const CL_DEVICE_SVM_CAPABILITIES: u32 = 0x1053;
const CL_DEVICE_SVM_FINE_GRAIN_BUFFER: u64 = 1 << 1;
const CL_MEM_READ_WRITE: u64 = 1;
const CL_MEM_SVM_FINE_GRAIN_BUFFER: u64 = 1 << 10;
const CL_PROGRAM_BUILD_LOG: u32 = 0x1183;

const SRC: &str = r#"
#define GS 256
#define MAXT 16
__kernel void q4_mm(__global const uchar* packed, __global const half* scale, __global const half* offs,
                    __global const char* xq, __global const float* xs, __global const int* gsum,
                    __global float* out, const int N, const int K, const int T, const int row0, const int nrows) {
    const int li = get_local_id(0);
    const int ls = get_local_size(0);
    const int rr = get_global_id(0);
    const int r = row0 + rr;
    const int G = K / GS;
    __local char xl[MAXT * GS];
    float acc[MAXT];
    for (int t = 0; t < MAXT; t++) acc[t] = 0.0f;
    for (int g = 0; g < G; g++) {
        for (int i = li; i < T * GS; i += ls) {
            int t = i / GS;
            xl[i] = xq[(size_t)t * K + g * GS + (i - t * GS)];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (rr < nrows) {
            __global const uchar* p = packed + (size_t)r * (K / 2) + g * (GS / 2);
            int isum[MAXT];
            for (int t = 0; t < MAXT; t++) isum[t] = 0;
            for (int b = 0; b < 8; b++) {
                uchar16 v = vload16(0, p + b * 16);
                short16 lo = convert_short16(v & (uchar16)(15));
                short16 hi = convert_short16(v >> (uchar16)(4));
                for (int t = 0; t < T; t++) {
                    __local const char* xe = xl + t * GS + b * 32;
                    short16 pr = lo * convert_short16(vload16(0, xe)) + hi * convert_short16(vload16(0, xe + 16));
                    int8 s8 = convert_int8(pr.lo) + convert_int8(pr.hi);
                    int4 s4 = s8.lo + s8.hi;
                    isum[t] += s4.x + s4.y + s4.z + s4.w;
                }
            }
            float sc = vload_half((size_t)r * G + g, scale);
            float of = vload_half((size_t)r * G + g, offs);
            for (int t = 0; t < T; t++) acc[t] += sc * ((float)isum[t] + of * (float)gsum[t * G + g]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (rr < nrows) {
        for (int t = 0; t < T; t++) out[(size_t)t * N + r] = acc[t] * xs[t];
    }
}
"#;

pub struct Gpu {
    api: Api,
    _lib: Ptr,
    ctx: Ptr,
    queue: Ptr,
    kernel: Ptr,
    pub name: String,
    pub version: String,
    pub units: u32,
    lock: Mutex<Scratch>,
}
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

struct Scratch {
    bufs: [(Ptr, usize); 4], // xq, xs, gsum, out
}

/// Registry of SVM allocations (aligned start, usable len, raw pointer) so a
/// weight pointer can be recognised as GPU-visible.
static REGIONS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());
static ENABLED: AtomicBool = AtomicBool::new(false);
/// Share of rows the GPU takes, in 1/1000.
static SHARE: AtomicU32 = AtomicU32::new(0);
static MIN_T: AtomicU32 = AtomicU32::new(2);
/// matmuls the GPU took part in (for diagnostics)
pub static LAUNCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static STATE: OnceLock<Result<Gpu, String>> = OnceLock::new();

fn dlopen_any(names: &[&str]) -> Ptr {
    for n in names {
        let c = CString::new(*n).unwrap();
        let h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if !h.is_null() {
            return h;
        }
    }
    std::ptr::null_mut()
}

unsafe fn sym<T>(lib: Ptr, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = libc::dlsym(lib, c.as_ptr());
    if p.is_null() {
        return Err(format!("missing {name}"));
    }
    Ok(std::mem::transmute_copy(&p))
}

fn info_str(api: &Api, dev: Ptr, param: u32) -> String {
    let mut buf = vec![0u8; 256];
    let mut n = 0usize;
    unsafe { (api.clGetDeviceInfo)(dev, param, buf.len(), buf.as_mut_ptr() as *mut c_void, &mut n) };
    buf.truncate(n.saturating_sub(1).min(255));
    String::from_utf8_lossy(&buf).trim().to_string()
}

fn init() -> Result<Gpu, String> {
    if std::env::var_os("GLINT_NO_GPU").is_some() {
        return Err("disabled".into());
    }
    let lib = dlopen_any(&[
        "libOpenCL.so",
        "/vendor/lib64/libOpenCL.so",
        "/system/vendor/lib64/libOpenCL.so",
        "/vendor/lib64/libOpenCL_adreno.so",
        "libOpenCL.so.1",
    ]);
    if lib.is_null() {
        return Err("no OpenCL driver found".into());
    }
    unsafe {
        let api = Api {
            clGetPlatformIDs: sym(lib, "clGetPlatformIDs")?,
            clGetDeviceIDs: sym(lib, "clGetDeviceIDs")?,
            clGetDeviceInfo: sym(lib, "clGetDeviceInfo")?,
            clCreateContext: sym(lib, "clCreateContext")?,
            clCreateCommandQueue: sym(lib, "clCreateCommandQueue")?,
            clCreateProgramWithSource: sym(lib, "clCreateProgramWithSource")?,
            clBuildProgram: sym(lib, "clBuildProgram")?,
            clGetProgramBuildInfo: sym(lib, "clGetProgramBuildInfo")?,
            clCreateKernel: sym(lib, "clCreateKernel")?,
            clSetKernelArg: sym(lib, "clSetKernelArg")?,
            clSetKernelArgSVMPointer: sym(lib, "clSetKernelArgSVMPointer")?,
            clSVMAlloc: sym(lib, "clSVMAlloc")?,
            clSVMFree: sym(lib, "clSVMFree")?,
            clEnqueueNDRangeKernel: sym(lib, "clEnqueueNDRangeKernel")?,
            clFlush: sym(lib, "clFlush")?,
            clFinish: sym(lib, "clFinish")?,
        };
        let mut plats = [std::ptr::null_mut(); 8];
        let mut np = 0u32;
        if (api.clGetPlatformIDs)(8, plats.as_mut_ptr(), &mut np) != 0 || np == 0 {
            return Err("no OpenCL platform".into());
        }
        let want = if std::env::var_os("GLINT_GPU_ANY").is_some() { CL_DEVICE_TYPE_ALL } else { CL_DEVICE_TYPE_GPU };
        let mut dev = std::ptr::null_mut();
        for p in &plats[..np as usize] {
            let mut d = [std::ptr::null_mut(); 1];
            let mut nd = 0u32;
            if (api.clGetDeviceIDs)(*p, want, 1, d.as_mut_ptr(), &mut nd) == 0 && nd > 0 {
                dev = d[0];
                break;
            }
        }
        if dev.is_null() {
            return Err("no GPU device".into());
        }
        let name = info_str(&api, dev, CL_DEVICE_NAME);
        let version = info_str(&api, dev, CL_DEVICE_VERSION);
        let mut units = 0u32;
        (api.clGetDeviceInfo)(dev, CL_DEVICE_MAX_COMPUTE_UNITS, 4, &mut units as *mut u32 as *mut c_void, std::ptr::null_mut());
        let mut svm = 0u64;
        (api.clGetDeviceInfo)(dev, CL_DEVICE_SVM_CAPABILITIES, 8, &mut svm as *mut u64 as *mut c_void, std::ptr::null_mut());
        if svm & CL_DEVICE_SVM_FINE_GRAIN_BUFFER == 0 {
            return Err(format!("{name}: no fine-grained shared memory"));
        }
        let mut err = 0i32;
        let ctx = (api.clCreateContext)(std::ptr::null(), 1, &dev, std::ptr::null_mut(), std::ptr::null_mut(), &mut err);
        if ctx.is_null() {
            return Err(format!("context error {err}"));
        }
        let queue = (api.clCreateCommandQueue)(ctx, dev, 0, &mut err);
        if queue.is_null() {
            return Err(format!("queue error {err}"));
        }
        let src = CString::new(SRC).unwrap();
        let sp = src.as_ptr();
        let prog = (api.clCreateProgramWithSource)(ctx, 1, &sp, std::ptr::null(), &mut err);
        let mut built = false;
        for o in ["-cl-std=CL2.0", "-cl-std=CL3.0", ""] {
            let opts = CString::new(o).unwrap();
            if (api.clBuildProgram)(prog, 1, &dev, opts.as_ptr(), std::ptr::null_mut(), std::ptr::null_mut()) == 0 {
                built = true;
                break;
            }
        }
        if !built {
            let mut log = vec![0u8; 16384];
            let mut n = 0usize;
            (api.clGetProgramBuildInfo)(prog, dev, CL_PROGRAM_BUILD_LOG, log.len(), log.as_mut_ptr() as *mut c_void, &mut n);
            log.truncate(n);
            return Err(format!("kernel build failed: {}", String::from_utf8_lossy(&log)));
        }
        let kn = CString::new("q4_mm").unwrap();
        let kernel = (api.clCreateKernel)(prog, kn.as_ptr(), &mut err);
        if kernel.is_null() {
            return Err(format!("kernel error {err}"));
        }
        Ok(Gpu {
            api,
            _lib: lib,
            ctx,
            queue,
            kernel,
            name,
            version,
            units,
            lock: Mutex::new(Scratch { bufs: [(std::ptr::null_mut(), 0); 4] }),
        })
    }
}

/// The GPU, if one can be used (initialised once).
pub fn get() -> Option<&'static Gpu> {
    STATE.get_or_init(init).as_ref().ok()
}

/// One line describing what was found.
pub fn describe() -> String {
    match STATE.get_or_init(init) {
        Ok(g) => format!("{} ({}, {} compute units)", g.name, g.version, g.units),
        Err(e) => format!("unavailable: {e}"),
    }
}

/// Turn on GPU-visible weight allocation and set the GPU's share of rows.
/// Must be called before the store and drafter allocate their buffers.
pub fn enable(share: f32) -> bool {
    if share <= 0.0 || get().is_none() {
        ENABLED.store(false, Ordering::Relaxed);
        return false;
    }
    SHARE.store((share.clamp(0.0, 0.95) * 1000.0) as u32, Ordering::Relaxed);
    ENABLED.store(true, Ordering::Relaxed);
    true
}
pub fn set_share(share: f32) {
    SHARE.store((share.clamp(0.0, 0.95) * 1000.0) as u32, Ordering::Relaxed);
}
pub fn share() -> f32 {
    if ENABLED.load(Ordering::Relaxed) {
        SHARE.load(Ordering::Relaxed) as f32 / 1000.0
    } else {
        0.0
    }
}
/// Save / restore the GPU switch and share (the tuner changes them while measuring).
pub fn save_state() -> (bool, u32) {
    (ENABLED.load(Ordering::Relaxed), SHARE.load(Ordering::Relaxed))
}
pub fn restore_state(s: (bool, u32)) {
    ENABLED.store(s.0, Ordering::Relaxed);
    SHARE.store(s.1, Ordering::Relaxed);
}

/// Run `f` with GPU-visible allocation forced on (used by the tuner).
pub fn with_alloc<R>(f: impl FnOnce() -> R) -> R {
    if get().is_none() {
        return f();
    }
    let was = ENABLED.swap(true, Ordering::Relaxed);
    let r = f();
    ENABLED.store(was, Ordering::Relaxed);
    r
}
pub fn allocating() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Allocate GPU-visible (fine-grained SVM) memory. None if the GPU is off.
pub fn alloc(len: usize, align: usize) -> Option<*mut u8> {
    if !allocating() {
        return None;
    }
    let g = get()?;
    let raw = unsafe { (g.api.clSVMAlloc)(g.ctx, CL_MEM_READ_WRITE | CL_MEM_SVM_FINE_GRAIN_BUFFER, len + align, 128) };
    if raw.is_null() {
        if std::env::var_os("GLINT_GPU_DEBUG").is_some() {
            eprintln!("[gpu] shared alloc of {len} bytes failed");
        }
        return None;
    }
    let start = (raw as usize).div_ceil(align) * align;
    REGIONS.lock().unwrap().push((start, len, raw as usize));
    Some(start as *mut u8)
}
pub fn free(p: *mut u8) {
    if let Some(g) = get() {
        let mut r = REGIONS.lock().unwrap();
        if let Some(i) = r.iter().position(|x| x.0 == p as usize) {
            let raw = r[i].2;
            r.remove(i);
            unsafe { (g.api.clSVMFree)(g.ctx, raw as Ptr) };
        }
    }
}
fn visible(p: *const u8, len: usize) -> bool {
    let a = p as usize;
    REGIONS.lock().unwrap().iter().any(|&(s, l, _)| a >= s && a + len <= s + l)
}

impl Gpu {
    fn scratch(&self, s: &mut Scratch, i: usize, bytes: usize) -> *mut u8 {
        let (p, n) = s.bufs[i];
        if n >= bytes && !p.is_null() {
            return p as *mut u8;
        }
        if !p.is_null() {
            unsafe { (self.api.clSVMFree)(self.ctx, p) };
        }
        let want = bytes.next_power_of_two().max(4096);
        let np = unsafe { (self.api.clSVMAlloc)(self.ctx, CL_MEM_READ_WRITE | CL_MEM_SVM_FINE_GRAIN_BUFFER, want, 64) };
        s.bufs[i] = (np, want);
        np as *mut u8
    }

    /// Launch rows [r0, w.n) on the GPU. Returns a guard; `finish` copies the result rows into `out`.
    fn launch(&self, w: &Q4, a: &QActView, r0: usize) -> Option<Pending<'_>> {
        let mut s = self.lock.lock().unwrap();
        let (t, k, n) = (a.t, a.k, w.n);
        let g = k / 256;
        let xq = self.scratch(&mut s, 0, t * k);
        let xs = self.scratch(&mut s, 1, t * 4);
        let gs = self.scratch(&mut s, 2, t * g * 4);
        let out = self.scratch(&mut s, 3, t * n * 4);
        if xq.is_null() || xs.is_null() || gs.is_null() || out.is_null() {
            return None;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(a.xq.as_ptr() as *const u8, xq, t * k);
            std::ptr::copy_nonoverlapping(a.xs.as_ptr() as *const u8, xs, t * 4);
            std::ptr::copy_nonoverlapping(a.gsum.as_ptr() as *const u8, gs, t * g * 4);
            let kk = self.kernel;
            let api = &self.api;
            let mut rc = 0;
            rc |= (api.clSetKernelArgSVMPointer)(kk, 0, w.packed as *const c_void);
            rc |= (api.clSetKernelArgSVMPointer)(kk, 1, w.scale as *const c_void);
            rc |= (api.clSetKernelArgSVMPointer)(kk, 2, w.offset as *const c_void);
            rc |= (api.clSetKernelArgSVMPointer)(kk, 3, xq as *const c_void);
            rc |= (api.clSetKernelArgSVMPointer)(kk, 4, xs as *const c_void);
            rc |= (api.clSetKernelArgSVMPointer)(kk, 5, gs as *const c_void);
            rc |= (api.clSetKernelArgSVMPointer)(kk, 6, out as *const c_void);
            let ints = [n as i32, k as i32, t as i32, r0 as i32, (n - r0) as i32];
            for (i, v) in ints.iter().enumerate() {
                rc |= (api.clSetKernelArg)(kk, 7 + i as u32, 4, v as *const i32 as *const c_void);
            }
            let local = 64usize;
            let global = (n - r0).div_ceil(local) * local;
            rc |= (api.clEnqueueNDRangeKernel)(self.queue, kk, 1, std::ptr::null(), &global, &local, 0, std::ptr::null(), std::ptr::null_mut());
            (api.clFlush)(self.queue);
            if rc != 0 {
                (api.clFinish)(self.queue);
                return None;
            }
        }
        Some(Pending { gpu: self, _guard: s, out, t, n, r0 })
    }
}

struct Pending<'a> {
    gpu: &'a Gpu,
    _guard: std::sync::MutexGuard<'a, Scratch>,
    out: *mut u8,
    t: usize,
    n: usize,
    r0: usize,
}
impl Pending<'_> {
    fn finish(self, dst: &mut [f32]) {
        unsafe { (self.gpu.api.clFinish)(self.gpu.queue) };
        let src = self.out as *const f32;
        for ti in 0..self.t {
            let s = unsafe { std::slice::from_raw_parts(src.add(ti * self.n + self.r0), self.n - self.r0) };
            dst[ti * self.n + self.r0..(ti + 1) * self.n].copy_from_slice(s);
        }
    }
}

/// Try to run part of a matmul on the GPU. Returns the first row the GPU took
/// (the CPU must do rows [0, that)) and a finisher, or None to stay on the CPU.
pub fn split(w: &Q4, a: &QActView) -> Option<(usize, impl FnOnce(&mut [f32]))> {
    let sh = share();
    if sh <= 0.0 || a.t < MIN_T.load(Ordering::Relaxed) as usize || a.t > 16 {
        return None;
    }
    if !visible(w.packed, w.n * w.k / 2) || !visible(w.scale as *const u8, w.n * w.k / 128) {
        if std::env::var_os("GLINT_GPU_DEBUG").is_some() {
            eprintln!("[gpu] weights not GPU-visible: {:p}", w.packed);
        }
        return None;
    }
    let g = get()?;
    let gpu_rows = ((w.n as f32 * sh) as usize / 64) * 64;
    if gpu_rows < 64 {
        return None;
    }
    let r0 = w.n - gpu_rows;
    let p = g.launch(w, a, r0)?;
    LAUNCHES.fetch_add(1, Ordering::Relaxed);
    Some((r0, move |out: &mut [f32]| p.finish(out)))
}

pub fn set_min_t(t: usize) {
    MIN_T.store(t as u32, Ordering::Relaxed);
}
