//! Weight residency: decide which decoder layers live in RAM and stream the
//! rest from flash through a ring of aligned buffers, read ahead by a
//! background thread with parallel O_DIRECT preads (high queue depth on UFS).
//!
//! The model always visits layers 0..L in order, so the streamed layers form a
//! fixed cycle; the prefetcher just walks that cycle forever, staying `ring`
//! layers ahead of compute and pre-loading the next pass while idle.

use crate::format::{self, Header, Region, LAYER_NORMS, LAYER_Q4};
use crate::mmap::{mem_available, pread_exact, AlignedBuf, Mmap};
use crate::q4::Q4;
use std::collections::VecDeque;
use std::fs::File;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

#[derive(Clone, Copy)]
pub struct LayerW {
    pub q: Q4,
    pub k: Q4,
    pub v: Q4,
    pub g: Q4,
    pub o: Q4,
    pub mg: Q4,
    pub mu: Q4,
    pub md: Q4,
    pub norms: [*const u16; 4], // bf16 [hidden]: in, post-attn, pre-ff, post-ff
}
unsafe impl Send for LayerW {}
unsafe impl Sync for LayerW {}

#[derive(Clone, Debug)]
pub struct Plan {
    pub budget: u64,
    pub layer_bytes: u64,
    pub pinned: Vec<bool>,
    pub ring: usize,
    pub lm_head_pinned: bool,
}

impl Plan {
    pub fn pinned_count(&self) -> usize {
        self.pinned.iter().filter(|x| **x).count()
    }
    pub fn streamed_bytes_per_pass(&self) -> u64 {
        (self.pinned.len() - self.pinned_count()) as u64 * self.layer_bytes
    }
    pub fn describe(&self) -> String {
        format!(
            "budget {:.2} GB | {} of {} layers in RAM, {} streamed ({:.2} GB/pass) | ring {} | lm_head {}",
            self.budget as f64 / 1e9,
            self.pinned_count(),
            self.pinned.len(),
            self.pinned.len() - self.pinned_count(),
            self.streamed_bytes_per_pass() as f64 / 1e9,
            self.ring,
            if self.lm_head_pinned { "RAM" } else { "mmap" }
        )
    }
}

/// Choose a residency plan for a RAM budget (bytes for weights).
/// The LM head is read twice per pass (target check + drafter), so it is
/// pinned before any decoder layer; two streaming buffers come next.
pub fn make_plan(h: &Header, budget: u64, ring: usize) -> Plan {
    let l = h.layers.len();
    let layer_bytes = h.layers.iter().map(|r| r.len).max().unwrap_or(0);
    let lm = h.lm_head.len;
    let ring_want = ring.max(2);
    let lm_head_pinned = budget >= lm + layer_bytes * 2;
    let mut left = budget.saturating_sub(if lm_head_pinned { lm } else { 0 });
    let all = layer_bytes * l as u64;
    let mut pinned = vec![false; l];
    if left >= all {
        pinned.iter_mut().for_each(|p| *p = true);
        return Plan { budget, layer_bytes, pinned, ring: 0, lm_head_pinned };
    }
    let mut r = ring_want;
    while r > 1 && layer_bytes * r as u64 > left {
        r -= 1;
    }
    left = left.saturating_sub(layer_bytes * r as u64);
    let p = ((left / layer_bytes.max(1)) as usize).min(l);
    // spread pinned layers evenly so flash reads overlap compute uniformly
    for i in 0..p {
        pinned[(i * l) / p.max(1)] = true;
    }
    Plan { budget, layer_bytes, pinned, ring: r, lm_head_pinned }
}

/// Default budget: what the OS says is available, minus headroom for the app,
/// KV cache and activations.
pub fn auto_budget(reserve: u64) -> u64 {
    mem_available().unwrap_or(6 << 30).saturating_sub(reserve)
}

pub struct Slot {
    buf: AlignedBuf,
    layer: usize,
}

struct RingState {
    free: Vec<Slot>,
    ready: VecDeque<Slot>,
    stop: bool,
    io_secs: f64,
    io_bytes: u64,
}

pub struct Ring {
    st: Mutex<RingState>,
    cv: Condvar,
}

pub struct Store {
    pub header: Header,
    pub plan: Plan,
    map: Arc<Mmap>,
    pinned: Vec<Option<AlignedBuf>>,
    lm_head_buf: Option<AlignedBuf>,
    ring: Option<Arc<Ring>>,
    prefetcher: Option<std::thread::JoinHandle<()>>,
    pub final_norm: Vec<f32>,
    /// nanoseconds compute spent blocked waiting for streamed layers
    pub wait_ns: AtomicU64,
}

pub enum LayerRef<'a> {
    Pinned(&'a AlignedBuf),
    Streamed(Option<Slot>, &'a Ring),
}

impl<'a> LayerRef<'a> {
    fn base(&self) -> *const u8 {
        match self {
            LayerRef::Pinned(b) => b.as_ptr(),
            LayerRef::Streamed(s, _) => s.as_ref().unwrap().buf.as_ptr(),
        }
    }
}
impl<'a> Drop for LayerRef<'a> {
    fn drop(&mut self) {
        if let LayerRef::Streamed(s, ring) = self {
            if let Some(slot) = s.take() {
                ring.st.lock().unwrap().free.push(slot);
                ring.cv.notify_all();
            }
        }
    }
}

/// Flash read settings, chosen by the on-device tuner (see diag.rs).
pub struct IoConfig {
    pub direct: std::sync::atomic::AtomicBool,
    pub lanes: std::sync::atomic::AtomicUsize,
    pub chunk_mb: std::sync::atomic::AtomicUsize,
}
pub static IO: IoConfig = IoConfig {
    direct: std::sync::atomic::AtomicBool::new(true),
    lanes: std::sync::atomic::AtomicUsize::new(8),
    chunk_mb: std::sync::atomic::AtomicUsize::new(2),
};

pub fn open_direct(path: &Path) -> File {
    if std::env::var_os("GLINT_NO_DIRECT").is_some() || !IO.direct.load(Ordering::Relaxed) {
        return File::open(path).expect("open weights");
    }
    let direct = std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(path);
    match direct {
        Ok(f) => f,
        Err(_) => File::open(path).expect("open weights"),
    }
}

/// Read a region into buf using `par` parallel chunked preads.
#[allow(non_snake_case)]
pub fn read_region(path_fd: i32, fallback_fd: i32, r: &Region, buf: &mut AlignedBuf, par: usize) -> std::io::Result<()> {
    let _ = par;
    let chunk_mb: usize =
        std::env::var("GLINT_CHUNK_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(IO.chunk_mb.load(Ordering::Relaxed)).max(1);
    let par: usize =
        std::env::var("GLINT_IO_PAR").ok().and_then(|v| v.parse().ok()).unwrap_or(IO.lanes.load(Ordering::Relaxed)).max(1);
    let CHUNK: usize = chunk_mb << 20;
    let len = r.len as usize;
    let dst = &mut buf.as_mut_slice()[..len];
    let chunks: Vec<(usize, &mut [u8])> =
        dst.chunks_mut(CHUNK).enumerate().map(|(i, c)| (i * CHUNK, c)).collect();
    let mut lanes: Vec<Vec<(usize, &mut [u8])>> = (0..par).map(|_| Vec::new()).collect();
    for (i, c) in chunks.into_iter().enumerate() {
        lanes[i % par].push(c);
    }
    let errs: Vec<std::io::Result<()>> = std::thread::scope(|s| {
        let hs: Vec<_> = lanes
            .into_iter()
            .map(|lane| {
                s.spawn(move || -> std::io::Result<()> {
                    crate::cpu::pin_current_to_little();
                    for (off, c) in lane {
                        let o = r.off + off as u64;
                        if pread_exact(path_fd, c, o).is_ok() {
                            continue;
                        }
                        // O_DIRECT unsupported or transient error: buffered reads with retry
                        let mut tries = 0;
                        loop {
                            match pread_exact(fallback_fd, c, o) {
                                Ok(()) => break,
                                Err(e) if tries < 8 => {
                                    tries += 1;
                                    eprintln!("[glint] read retry {tries} at {o}: {e}");
                                    std::thread::sleep(std::time::Duration::from_millis(250 * (1 << tries.min(5))));
                                }
                                Err(e) => return Err(e),
                            }
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for e in errs {
        e?;
    }
    Ok(())
}

impl Store {
    pub fn open(path: &Path, budget: u64, ring: usize, log: impl FnMut(&str)) -> Result<Store, String> {
        let header = format::read_header(path)?;
        Store::build(path, header, budget, ring, log)
    }

    /// Stop the streamer and free all weight buffers (keeps the header and mmap).
    fn close_stream(&mut self) {
        if let Some(r) = self.ring.take() {
            r.st.lock().unwrap().stop = true;
            r.cv.notify_all();
        }
        if let Some(h) = self.prefetcher.take() {
            let _ = h.join();
        }
        self.pinned.clear();
        self.lm_head_buf = None;
    }

    /// Replace the residency plan in place (the speed test applies a new RAM
    /// budget without restarting the engine). Old and new weights never share RAM.
    pub fn rebuild(&mut self, path: &Path, budget: u64, ring: usize, log: impl FnMut(&str)) -> Result<(), String> {
        self.close_stream();
        let header = self.header.clone();
        let wait = self.wait_ns.load(Ordering::Relaxed);
        let mut fresh = Store::build(path, header, budget, ring, log)?;
        fresh.wait_ns.store(wait, Ordering::Relaxed);
        *self = fresh;
        Ok(())
    }

    fn build(path: &Path, header: Header, budget: u64, ring: usize, mut log: impl FnMut(&str)) -> Result<Store, String> {
        let plan = make_plan(&header, budget, ring);
        log(&plan.describe());
        let file = File::open(path).map_err(|e| e.to_string())?;
        let map = Arc::new(Mmap::open(&file).map_err(|e| e.to_string())?);
        let dfile = open_direct(path);
        let (dfd, ffd) = (dfile.as_raw_fd(), file.as_raw_fd());
        let t0 = Instant::now();
        let mut loaded = 0u64;
        let mut pinned = Vec::new();
        for (i, r) in header.layers.iter().enumerate() {
            if plan.pinned[i] {
                let mut b = AlignedBuf::new(r.len as usize);
                read_region(dfd, ffd, r, &mut b, 4).map_err(|e| e.to_string())?;
                loaded += r.len;
                pinned.push(Some(b));
                log(&format!("loaded layer {i} into RAM ({:.1} GB so far)", loaded as f64 / 1e9));
            } else {
                pinned.push(None);
            }
        }
        let lm_head_buf = if plan.lm_head_pinned {
            let mut b = AlignedBuf::new(header.lm_head.len as usize);
            read_region(dfd, ffd, &header.lm_head, &mut b, 4).map_err(|e| e.to_string())?;
            loaded += header.lm_head.len;
            Some(b)
        } else {
            None
        };
        if loaded > 0 {
            let s = t0.elapsed().as_secs_f64();
            log(&format!("resident weights: {:.2} GB in {:.1}s ({:.2} GB/s)", loaded as f64 / 1e9, s, loaded as f64 / 1e9 / s));
        }
        // final norm (bf16 -> f32)
        let ne = &header.tensors["norm"];
        let nb = &map.as_slice()[ne.off as usize..(ne.off + ne.len) as usize];
        let final_norm = nb.chunks(2).map(|c| crate::num::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();

        let streamed: Vec<usize> = (0..header.layers.len()).filter(|i| !plan.pinned[*i]).collect();
        let (ring_arc, prefetcher) = if !streamed.is_empty() {
            let free = (0..plan.ring)
                .map(|_| Slot { buf: AlignedBuf::new(plan.layer_bytes as usize), layer: usize::MAX })
                .collect();
            let ring = Arc::new(Ring {
                st: Mutex::new(RingState { free, ready: VecDeque::new(), stop: false, io_secs: 0.0, io_bytes: 0 }),
                cv: Condvar::new(),
            });
            let r2 = ring.clone();
            let regions: Vec<Region> = streamed.iter().map(|&i| header.layers[i].clone()).collect();
            let p = path.to_path_buf();
            let h = std::thread::spawn(move || {
                crate::cpu::pin_current_to_little();
                let d = open_direct(&p);
                let f = File::open(&p).unwrap();
                let mut idx = 0usize;
                loop {
                    let mut slot = {
                        let mut st = r2.st.lock().unwrap();
                        loop {
                            if st.stop {
                                return;
                            }
                            if let Some(s) = st.free.pop() {
                                break s;
                            }
                            st = r2.cv.wait(st).unwrap();
                        }
                    };
                    let li = streamed[idx];
                    let t = Instant::now();
                    read_region(d.as_raw_fd(), f.as_raw_fd(), &regions[idx], &mut slot.buf, 8).expect("stream read");
                    slot.layer = li;
                    let mut st = r2.st.lock().unwrap();
                    st.io_secs += t.elapsed().as_secs_f64();
                    st.io_bytes += regions[idx].len;
                    st.ready.push_back(slot);
                    r2.cv.notify_all();
                    drop(st);
                    idx = (idx + 1) % streamed.len();
                }
            });
            (Some(ring), Some(h))
        } else {
            (None, None)
        };
        Ok(Store { header, plan, map, pinned, lm_head_buf, ring: ring_arc, prefetcher, final_norm, wait_ns: AtomicU64::new(0) })
    }

    /// Acquire layer `i`. Must be called in cyclic order 0..L for streamed layers.
    pub fn layer(&self, i: usize) -> (LayerRef<'_>, LayerW) {
        let r = if let Some(b) = &self.pinned[i] {
            LayerRef::Pinned(b)
        } else {
            let ring = self.ring.as_ref().unwrap();
            let mut st = ring.st.lock().unwrap();
            let t0 = Instant::now();
            let slot = loop {
                if let Some(front) = st.ready.front() {
                    assert_eq!(front.layer, i, "streamed layers must be consumed in order");
                    break st.ready.pop_front().unwrap();
                }
                st = ring.cv.wait(st).unwrap();
            };
            drop(st);
            self.wait_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            LayerRef::Streamed(Some(slot), ring)
        };
        let base = r.base();
        let reg = &self.header.layers[i];
        let w = self.layer_view(i, base, reg.off);
        (r, w)
    }

    fn q4_at(&self, name: &str, base: *const u8, region_off: u64) -> Q4 {
        let t = |s: &str| &self.header.tensors[&format!("{name}.{s}")];
        let (p, s, o) = (t("packed"), t("scale"), t("offset"));
        unsafe {
            Q4 {
                n: p.shape[0],
                k: p.shape[1] * 2,
                packed: base.add((p.off - region_off) as usize),
                scale: base.add((s.off - region_off) as usize) as *const u16,
                offset: base.add((o.off - region_off) as usize) as *const u16,
            }
        }
    }

    fn layer_view(&self, i: usize, base: *const u8, roff: u64) -> LayerW {
        let q = |n: &str| self.q4_at(&format!("L{i}.{n}"), base, roff);
        let mut norms = [std::ptr::null(); 4];
        for (j, (n, _)) in LAYER_NORMS.iter().enumerate() {
            let e = &self.header.tensors[&format!("L{i}.{n}")];
            norms[j] = unsafe { base.add((e.off - roff) as usize) as *const u16 };
        }
        let _ = LAYER_Q4;
        LayerW { q: q("q"), k: q("k"), v: q("v"), g: q("g"), o: q("o"), mg: q("mg"), mu: q("mu"), md: q("md"), norms }
    }

    pub fn embed(&self) -> Q4 {
        self.q4_at("embed", self.map.as_slice().as_ptr(), 0)
    }

    pub fn lm_head(&self) -> Q4 {
        match &self.lm_head_buf {
            Some(b) => self.q4_at("lm_head", b.as_ptr(), self.header.lm_head.off),
            None => self.q4_at("lm_head", self.map.as_slice().as_ptr(), 0),
        }
    }

    /// (seconds spent reading, bytes read) by the streamer so far.
    pub fn io_stats(&self) -> (f64, u64) {
        match &self.ring {
            Some(r) => {
                let st = r.st.lock().unwrap();
                (st.io_secs, st.io_bytes)
            }
            None => (0.0, 0),
        }
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        self.close_stream();
    }
}
