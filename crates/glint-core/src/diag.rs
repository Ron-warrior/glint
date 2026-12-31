//! On-device diagnostics and self-tuning for the Poco F6 (and other phones).
//!
//! `system()` reads what HyperOS/Android expose about memory, swap ("Memory
//! extension"), core clocks, temperatures and the NPU/GPU. `tune()` measures
//! flash read settings, compute thread counts and the GPU's best share of each
//! matmul, then writes `glint-tune.json` next to the model; the engine applies
//! it on every start.

use crate::format::Header;
use crate::mmap::AlignedBuf;
use crate::pool::Pool;
use crate::q4::{matmul, QAct, Q4};
use crate::store::{open_direct, read_region, IO};
use serde_json::{json, Value};
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct Tune {
    pub direct: bool,
    pub lanes: usize,
    pub chunk_mb: usize,
    pub threads: usize,
    pub gpu_share: f32,
    pub npu_share: f32,
    pub budget_gb: Option<f64>,
}

impl Default for Tune {
    fn default() -> Self {
        Tune { direct: true, lanes: 8, chunk_mb: 2, threads: crate::cpu::default_threads(), gpu_share: 0.0, npu_share: 0.0, budget_gb: None }
    }
}

pub fn tune_path(model: &Path) -> PathBuf {
    model.parent().unwrap_or(Path::new(".")).join("glint-tune.json")
}

impl Tune {
    /// Format version. v1 files were tuned when a CPU-time quota hid half the
    /// cores, so their thread count is not trusted. v3 adds the NPU share.
    pub const VERSION: u64 = 3;
    pub fn load(model: &Path) -> Option<Tune> {
        let v: Value = serde_json::from_slice(&std::fs::read(tune_path(model)).ok()?).ok()?;
        let d = Tune::default();
        let all = crate::cpu::topology().all.len().max(1);
        let ver = v["version"].as_u64().unwrap_or(1);
        let saved = v["threads"].as_u64().map(|x| x as usize).filter(|&x| x >= 1);
        let threads = if ver >= 2 {
            saved.unwrap_or(d.threads)
        } else {
            // keep the old tuned count if it was already at least the big cores
            saved.unwrap_or(d.threads).max(d.threads)
        }
        .clamp(1, all);
        Some(Tune {
            direct: v["direct"].as_bool().unwrap_or(d.direct),
            lanes: v["lanes"].as_u64().map(|x| x as usize).unwrap_or(d.lanes),
            chunk_mb: v["chunk_mb"].as_u64().map(|x| x as usize).unwrap_or(d.chunk_mb),
            threads,
            // v1 GPU share was measured against the broken 3-thread CPU result
            gpu_share: if ver >= 2 { v["gpu_share"].as_f64().unwrap_or(0.0) as f32 } else { 0.0 },
            npu_share: if ver >= 3 { v["npu_share"].as_f64().unwrap_or(0.0) as f32 } else { 0.0 },
            budget_gb: v["budget_gb"].as_f64(),
        })
    }
    pub fn save(&self, model: &Path) -> std::io::Result<()> {
        let v = json!({"version": Tune::VERSION, "direct": self.direct, "lanes": self.lanes, "chunk_mb": self.chunk_mb,
                       "threads": self.threads, "gpu_share": self.gpu_share, "npu_share": self.npu_share, "budget_gb": self.budget_gb});
        std::fs::write(tune_path(model), serde_json::to_vec_pretty(&v).unwrap())
    }
    /// Apply the flash settings (threads, GPU and budget are applied by the loader).
    pub fn apply_io(&self) {
        IO.direct.store(self.direct, Ordering::Relaxed);
        IO.lanes.store(self.lanes.max(1), Ordering::Relaxed);
        IO.chunk_mb.store(self.chunk_mb.max(1), Ordering::Relaxed);
    }
}

fn kv_file(path: &str) -> Vec<(String, u64)> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| {
            let (k, v) = l.split_once(':')?;
            let n = v.trim().split_whitespace().next()?.parse().ok()?;
            Some((k.trim().to_string(), n))
        })
        .collect()
}
fn get(v: &[(String, u64)], k: &str) -> u64 {
    v.iter().find(|x| x.0 == k).map(|x| x.1).unwrap_or(0)
}
fn read_trim(p: impl AsRef<Path>) -> Option<String> {
    Some(std::fs::read_to_string(p).ok()?.trim().to_string())
}

/// Memory picture in GB, including whether swap reaches flash ("Memory extension").
pub fn memory() -> Value {
    let m = kv_file("/proc/meminfo");
    let me = kv_file("/proc/self/status");
    let gb = |kb: u64| (kb as f64 / 1048576.0 * 100.0).round() / 100.0;
    let swap_total = get(&m, "SwapTotal");
    let mut zram = 0u64;
    for i in 0..4 {
        if let Some(s) = read_trim(format!("/sys/block/zram{i}/disksize")) {
            zram += s.parse::<u64>().unwrap_or(0) / 1024;
        }
    }
    let flash_swap = swap_total.saturating_sub(zram);
    json!({
        "total_gb": gb(get(&m, "MemTotal")), "available_gb": gb(get(&m, "MemAvailable")),
        "swap_total_gb": gb(swap_total), "swap_free_gb": gb(get(&m, "SwapFree")),
        "zram_gb": gb(zram), "flash_swap_gb": gb(flash_swap),
        "engine_rss_gb": gb(get(&me, "VmRSS")), "engine_swapped_gb": gb(get(&me, "VmSwap")),
    })
}

/// How much of this process has been pushed to swap (GB).
pub fn swapped_gb() -> f64 {
    get(&kv_file("/proc/self/status"), "VmSwap") as f64 / 1048576.0
}

/// Free RAM the engine leaves for Android so the phone never swaps its weights to flash.
pub const RESERVE_GB: f64 = 2.5;

/// MemAvailable now, in GB, or None.
pub fn mem_available_gb() -> Option<f64> {
    crate::mmap::mem_available().map(|b| b as f64 / 1e9)
}

pub fn cpus() -> Value {
    let t = crate::cpu::topology();
    let mut ids = t.all.clone();
    ids.sort_unstable();
    let v: Vec<Value> = ids
        .iter()
        .map(|&c| {
            let f = |x: &str| read_trim(format!("/sys/devices/system/cpu/cpu{c}/cpufreq/{x}")).and_then(|s| s.parse::<u64>().ok());
            json!({"cpu": c, "big": t.big.contains(&c), "cur_mhz": f("scaling_cur_freq").map(|k| k / 1000),
                   "max_mhz": f("cpuinfo_max_freq").map(|k| k / 1000), "cap_mhz": f("scaling_max_freq").map(|k| k / 1000)})
        })
        .collect();
    json!(v)
}

pub fn thermal() -> Value {
    let mut out = Vec::new();
    for i in 0..120 {
        let d = format!("/sys/class/thermal/thermal_zone{i}");
        let Some(ty) = read_trim(format!("{d}/type")) else { continue };
        let l = ty.to_lowercase();
        if !(l.contains("cpu") || l.contains("gpu") || l.contains("skin") || l.contains("nsp") || l.contains("ddr") || l.contains("batt") || l.contains("ufs") || l.contains("quiet") || l.contains("xo")) {
            continue;
        }
        if let Some(t) = read_trim(format!("{d}/temp")).and_then(|s| s.parse::<i64>().ok()) {
            let c = if t > 1000 { t as f64 / 1000.0 } else { t as f64 };
            out.push(json!({"zone": ty, "c": (c * 10.0).round() / 10.0}));
        }
    }
    json!(out)
}

/// Can this process reach the Hexagon NPU, and is the QNN HTP backend loaded?
pub fn npu() -> Value {
    let nodes = ["/dev/fastrpc-cdsp", "/dev/fastrpc-cdsp-secure", "/dev/adsprpc-smd"];
    let mut found = Vec::new();
    for n in nodes {
        if Path::new(n).exists() {
            let ok = File::open(n).is_ok();
            found.push(json!({"node": n, "openable": ok}));
        }
    }
    let lib = ["/vendor/lib64/libcdsprpc.so", "/system/vendor/lib64/libcdsprpc.so"].iter().any(|p| Path::new(p).exists());
    let reachable = found.iter().any(|f| f["openable"].as_bool() == Some(true)) && lib;
    let available = crate::npu::get().is_some();
    let used = crate::npu::share() > 0.0;
    let why = if used {
        Value::Null
    } else if available {
        json!("available; the speed test or --npu <share> turns it on")
    } else {
        json!(crate::npu::unavailable_reason().unwrap_or_else(|| crate::npu::describe()))
    };
    json!({"hexagon": "v73 (Snapdragon 8s Gen 3)", "devices": found, "fastrpc_lib": lib, "reachable": reachable,
           "available": available, "backend": crate::npu::describe(), "used": used, "share": crate::npu::share(),
           "why_not_used": why})
}

pub fn system() -> Value {
    json!({
        "memory": memory(), "cpus": cpus(), "thermal": thermal(), "npu": npu(),
        "gpu": crate::gpu::describe(), "gpu_share": crate::gpu::share(),
        "io": {"direct": IO.direct.load(Ordering::Relaxed), "lanes": IO.lanes.load(Ordering::Relaxed), "chunk_mb": IO.chunk_mb.load(Ordering::Relaxed)},
        "topology": crate::cpu::describe(),
    })
}

fn drop_cache(fd: i32, off: u64, len: u64) {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    unsafe {
        libc::posix_fadvise(fd, off as i64, len as i64, libc::POSIX_FADV_DONTNEED);
    }
}

/// Read `n` layers (from the far end of the file, cache dropped) with the current IO settings. GB/s.
fn read_speed(path: &Path, h: &Header, first: usize, n: usize, buf: &mut AlignedBuf) -> Result<f64, String> {
    let f = File::open(path).map_err(|e| e.to_string())?;
    let d = open_direct(path);
    let layers = &h.layers;
    let mut bytes = 0u64;
    for i in 0..n {
        let r = &layers[(first + i) % layers.len()];
        drop_cache(f.as_raw_fd(), r.off, r.len);
    }
    let t = Instant::now();
    for i in 0..n {
        let r = &layers[(first + i) % layers.len()];
        read_region(d.as_raw_fd(), f.as_raw_fd(), r, buf, 0).map_err(|e| e.to_string())?;
        bytes += r.len;
    }
    let s = t.elapsed().as_secs_f64();
    for i in 0..n {
        let r = &layers[(first + i) % layers.len()];
        drop_cache(f.as_raw_fd(), r.off, r.len);
    }
    Ok(bytes as f64 / s / 1e9)
}

/// One synthetic decoder layer (Glimmer shapes) in GPU-visible memory when the GPU is on.
struct SynthLayer {
    _bufs: Vec<AlignedBuf>,
    ws: Vec<Q4>,
}
fn synth_layer() -> SynthLayer {
    let shapes = [(4096usize, 6656usize), (256, 6656), (256, 6656), (4096, 6656), (6656, 4096), (19968, 6656), (19968, 6656), (6656, 19968)];
    let mut bufs = Vec::new();
    let mut ws = Vec::new();
    let mut seed = 0x9E3779B97F4A7C15u64;
    for &(n, k) in &shapes {
        let pb = n * k / 2;
        let sb = n * k / 256 * 2;
        let mut b = AlignedBuf::new(pb + 2 * sb + 128);
        let s = b.as_mut_slice();
        for x in s[..pb].iter_mut() {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *x = seed as u8;
        }
        let sc = crate::num::f32_to_f16(0.01).to_le_bytes();
        let of = crate::num::f32_to_f16(-0.08).to_le_bytes();
        for i in 0..sb / 2 {
            s[pb + 2 * i..pb + 2 * i + 2].copy_from_slice(&sc);
            s[pb + sb + 2 * i..pb + sb + 2 * i + 2].copy_from_slice(&of);
        }
        let base = b.as_ptr();
        ws.push(Q4 { n, k, packed: base, scale: unsafe { base.add(pb) } as *const u16, offset: unsafe { base.add(pb + sb) } as *const u16 });
        bufs.push(b);
    }
    SynthLayer { _bufs: bufs, ws }
}

/// Seconds for one synthetic layer at `t` tokens (best of 3).
fn layer_secs(pool: &Pool, l: &SynthLayer, t: usize) -> f64 {
    let mut best = f64::MAX;
    let mut acts: Vec<QAct> = Vec::new();
    for w in &l.ws {
        let x: Vec<f32> = (0..t * w.k).map(|i| ((i * 2654435761usize) % 1000) as f32 / 500.0 - 1.0).collect();
        let mut a = QAct::new();
        a.quantize(&x, t, w.k);
        acts.push(a);
    }
    for _ in 0..3 {
        let st = Instant::now();
        for (w, a) in l.ws.iter().zip(&acts) {
            let mut out = vec![0f32; t * w.n];
            matmul(pool, w, a, &mut out);
        }
        best = best.min(st.elapsed().as_secs_f64());
    }
    best
}

/// Max relative error of GPU+CPU split vs CPU only on the synthetic layer (correctness check).
fn gpu_check(pool: &Pool, l: &SynthLayer, t: usize) -> f64 {
    let mut worst = 0f64;
    for w in l.ws.iter().take(2) {
        let x: Vec<f32> = (0..t * w.k).map(|i| ((i * 40503) % 997) as f32 / 498.0 - 1.0).collect();
        let mut a = QAct::new();
        a.quantize(&x, t, w.k);
        let keep = crate::gpu::share();
        crate::gpu::set_share(0.0);
        let mut cpu = vec![0f32; t * w.n];
        matmul(pool, w, &a, &mut cpu);
        crate::gpu::set_share(keep);
        let mut mix = vec![0f32; t * w.n];
        matmul(pool, w, &a, &mut mix);
        let scale = cpu.iter().fold(0f64, |m, v| m.max(v.abs() as f64)).max(1e-6);
        let mut shown = 0;
        for (i, (x, y)) in cpu.iter().zip(&mix).enumerate() {
            let e = ((x - y).abs() as f64) / scale;
            if e > 1e-4 && shown < 6 && std::env::var_os("GLINT_GPU_DEBUG").is_some() {
                eprintln!("[gpu] n={} t={} row={} cpu={x} gpu={y}", w.n, i / w.n, i % w.n);
                shown += 1;
            }
            worst = worst.max(e);
        }
    }
    worst
}

/// Max relative error of NPU+CPU split vs CPU only on the synthetic layer.
const NPU_MAX_ERROR: f64 = 3e-3;

fn npu_check(pool: &Pool, l: &SynthLayer, t: usize) -> Option<f64> {
    let before = crate::npu::LAUNCHES.load(Ordering::Relaxed);
    let mut worst = 0f64;
    for w in l.ws.iter().take(2) {
        let x: Vec<f32> = (0..t * w.k).map(|i| ((i * 40503) % 997) as f32 / 498.0 - 1.0).collect();
        let mut a = QAct::new();
        a.quantize(&x, t, w.k);
        let keep = crate::npu::share();
        crate::npu::set_share(0.0);
        let mut cpu = vec![0f32; t * w.n];
        matmul(pool, w, &a, &mut cpu);
        crate::npu::set_share(keep);
        let mut mix = vec![0f32; t * w.n];
        matmul(pool, w, &a, &mut mix);
        let scale = cpu.iter().fold(0f64, |m, v| m.max(v.abs() as f64)).max(1e-6);
        let mut shown = 0;
        for (i, (x, y)) in cpu.iter().zip(&mix).enumerate() {
            let e = ((x - y).abs() as f64) / scale;
            if e > 1e-3 && shown < 6 && std::env::var_os("GLINT_NPU_DEBUG").is_some() {
                eprintln!("[npu] n={} t={} row={} cpu={x} npu={y}", w.n, i / w.n, i % w.n);
                shown += 1;
            }
            worst = worst.max(e);
        }
    }
    if crate::npu::LAUNCHES.load(Ordering::Relaxed) == before {
        return None;
    }
    Some(worst)
}

pub struct TuneReport {
    pub tune: Tune,
    pub report: Value,
}

/// Measure and pick the fastest settings for this phone. `log` gets progress lines.
pub fn tune(model: &Path, prev: &Tune, budget_gb: f64, mut log: impl FnMut(&str)) -> Result<TuneReport, String> {
    let h = crate::format::read_header(model)?;
    let mut t = prev.clone();
    let mut rep = json!({});
    // Measure with both accelerators off; the caller restores what was running.
    let saved_npu = crate::npu::save_state();
    let _ = crate::npu::enable(0.0);
    // ---- flash ----
    let layer_bytes = h.layers.iter().map(|r| r.len).max().unwrap_or(0) as usize;
    let mut buf = AlignedBuf::new(layer_bytes);
    let n_layers = h.layers.len();
    let mut slot = n_layers - 1;
    let mut next = |k: usize| {
        let s = (slot + n_layers - k) % n_layers;
        slot = s;
        s
    };
    let mut io_rows = Vec::new();
    let mut try_io = |direct: bool, lanes: usize, chunk: usize, nl: usize, log: &mut dyn FnMut(&str)| -> f64 {
        IO.direct.store(direct, Ordering::Relaxed);
        IO.lanes.store(lanes, Ordering::Relaxed);
        IO.chunk_mb.store(chunk, Ordering::Relaxed);
        let nl = if std::env::var_os("GLINT_TUNE_QUICK").is_some() { 1 } else { nl };
        let first = next(nl);
        let gbs = read_speed(model, &h, first, nl, &mut buf).unwrap_or(0.0);
        log(&format!("flash {} {lanes} lanes x {chunk} MB: {gbs:.2} GB/s", if direct { "direct" } else { "buffered" }));
        io_rows.push(json!({"direct": direct, "lanes": lanes, "chunk_mb": chunk, "gbps": (gbs * 100.0).round() / 100.0}));
        gbs
    };
    log("measuring flash reads");
    let d = try_io(true, 8, 2, 4, &mut log);
    let b = try_io(false, 8, 2, 4, &mut log);
    t.direct = d >= b;
    let mut best = d.max(b);
    t.lanes = 8;
    t.chunk_mb = 2;
    for lanes in [4usize, 12, 16] {
        let g = try_io(t.direct, lanes, 2, 2, &mut log);
        if g > best * 1.03 {
            best = g;
            t.lanes = lanes;
        }
    }
    for chunk in [1usize, 4, 8] {
        let g = try_io(t.direct, t.lanes, chunk, 2, &mut log);
        if g > best * 1.03 {
            best = g;
            t.chunk_mb = chunk;
        }
    }
    t.apply_io();
    rep["flash"] = json!({"best_gbps": (best * 100.0).round() / 100.0, "tried": io_rows});
    drop(buf);

    // ---- CPU threads ----
    log("measuring the cores");
    let topo = crate::cpu::topology();
    let nb = topo.big.len().max(1);
    let all = topo.all.len().max(nb);
    // Try all big cores, all cores, and one fewer of each (a CPU-time quota
    // can make fewer threads than cores faster).
    let mut cands: Vec<usize> = Vec::new();
    for n in [nb, all, nb.saturating_sub(1), all.saturating_sub(1)] {
        if n >= 1 && n <= all && !cands.contains(&n) {
            cands.push(n);
        }
    }
    let saved_cpu = crate::gpu::save_state();
    crate::gpu::restore_state((false, 0));
    let synth = synth_layer();
    let layers = h.layers.len() as f64;
    let mut cpu_rows = Vec::new();
    let mut best_pass = f64::MAX;
    for &n in &cands {
        let pool = Pool::new(n);
        let s16 = layer_secs(&pool, &synth, 16) * layers;
        let s1 = layer_secs(&pool, &synth, 1) * layers;
        log(&format!("{n} threads: {s16:.2} s per 16-token pass, {s1:.2} s per 1-token pass"));
        cpu_rows.push(json!({"threads": n, "pass16_s": (s16 * 100.0).round() / 100.0, "pass1_s": (s1 * 100.0).round() / 100.0}));
        if s16 < best_pass * 0.97 {
            best_pass = s16;
            t.threads = n;
        }
    }
    rep["cpu"] = json!({"best_threads": t.threads, "tried": cpu_rows});

    // rough pass estimate: streaming ~80% of the layers vs compute, whichever is slower
    let stream_gb = h.layers.iter().map(|r| r.len).sum::<u64>() as f64 * 0.8 / 1e9;
    let est = |gbps: f64, compute: f64| (stream_gb / gbps.max(0.01)).max(compute);
    let cpu_pass = est(best, best_pass);

    // ---- GPU ----
    let mut gpu_rows = Vec::new();
    t.gpu_share = 0.0;
    if crate::gpu::get().is_some() {
        log(&format!("measuring the GPU: {}", crate::gpu::describe()));
        // weights must live in GPU-shared memory; check flash reads into it too
        let mut gbuf = crate::gpu::with_alloc(|| AlignedBuf::new(layer_bytes));
        let first = next(2);
        let shared_gbps = read_speed(model, &h, first, if std::env::var_os("GLINT_TUNE_QUICK").is_some() { 1 } else { 2 }, &mut gbuf).unwrap_or(0.0);
        drop(gbuf);
        log(&format!("flash into GPU-shared memory: {shared_gbps:.2} GB/s"));
        let gsynth = crate::gpu::with_alloc(synth_layer);
        let pool = Pool::new(t.threads);
        let saved = crate::gpu::save_state();
        let ok_share = crate::gpu::enable(0.3);
        let err = if ok_share { gpu_check(&pool, &gsynth, 9) } else { 1.0 };
        log(&format!("GPU result check: max error {err:.2e}"));
        let base = cpu_pass;
        let mut best_est = base;
        if err < 1e-4 {
            for sh in [0.08f32, 0.15, 0.25, 0.35, 0.5, 0.65] {
                crate::gpu::set_share(sh);
                let s16 = layer_secs(&pool, &gsynth, 16) * layers;
                let e = est(shared_gbps, s16);
                log(&format!("GPU share {:.0}%: compute {s16:.2} s, pass estimate {e:.2} s (CPU only {base:.2} s)", sh * 100.0));
                gpu_rows.push(json!({"share": sh, "pass16_s": (s16 * 100.0).round() / 100.0, "pass_est_s": (e * 100.0).round() / 100.0}));
                if e < best_est * 0.95 {
                    best_est = e;
                    t.gpu_share = sh;
                }
            }
        }
        drop(gsynth);
        crate::gpu::restore_state(saved);
        rep["gpu"] = json!({"device": crate::gpu::describe(), "check_error": err, "best_share": t.gpu_share,
                            "shared_flash_gbps": (shared_gbps * 100.0).round() / 100.0, "tried": gpu_rows});
    } else {
        rep["gpu"] = json!({"device": crate::gpu::describe(), "best_share": 0.0});
    }

    // ---- NPU (Hexagon HTP via QNN) ----
    t.npu_share = 0.0;
    let mut npu_rep = json!({"device": crate::npu::describe(), "available": crate::npu::get().is_some(), "best_share": 0.0});
    if crate::npu::get().is_some() {
        log(&format!("measuring the NPU: {}", crate::npu::describe()));
        let pool = Pool::new(t.threads);
        let nsynth = synth_layer();
        crate::gpu::enable(0.0);
        let ok = crate::npu::enable(1.0);
        let checked = if ok { npu_check(&pool, &nsynth, 9) } else { None };
        let err = checked.unwrap_or(1.0);
        if let Some(e) = checked {
            log(&format!("NPU result check: max error {e:.2e}"));
            npu_rep["check_error"] = json!((e * 1e6).round() / 1e6);
        } else {
            log("NPU graph did not run (QNN HTP updateable weights unavailable?)");
        }
        if err < NPU_MAX_ERROR && checked.is_some() {
            // Full-NPU pass time includes streaming the weights into the updateable graph.
            let full = layer_secs(&pool, &nsynth, 16) * layers;
            let c = best_pass;
            let raw_share = if c + full > 0.0 { c / (c + full) } else { 0.25 };
            let chosen = ((raw_share.clamp(0.15, 0.9) * 20.0).round() / 20.0).clamp(0.15, 0.9) as f32;
            // the NPU part scales with its row share; the CPU part scales with the rest
            let compute = (c * (1.0 - chosen as f64)).max(full * chosen as f64);
            let npu_pass = est(best, compute);
            log(&format!(
                "NPU full pass {:.2} s, share {:.0}% -> compute {:.2} s, pass estimate {:.2} s (CPU only {:.2} s)",
                full, chosen * 100.0, compute, npu_pass, cpu_pass
            ));
            let gpu_pass_best = gpu_rows.iter().filter_map(|r| r["pass_est_s"].as_f64()).fold(f64::INFINITY, f64::min);
            let gpu_comp_best = gpu_rows.iter().filter_map(|r| r["pass16_s"].as_f64()).fold(f64::INFINITY, f64::min);
            let npu_better = compute < best_pass * 0.95 && npu_pass <= cpu_pass * 1.02;
            let gpu_better = t.gpu_share > 0.0 && gpu_pass_best < cpu_pass * 0.95;
            let pick_npu = npu_better
                && (!gpu_better
                    || npu_pass < gpu_pass_best * 0.95
                    || (compute < gpu_comp_best * 0.95 && npu_pass <= gpu_pass_best * 1.02));
            if pick_npu {
                t.npu_share = chosen;
                t.gpu_share = 0.0;
            }
            npu_rep["full_pass16_s"] = json!((full * 100.0).round() / 100.0);
            npu_rep["estimated_share"] = json!(chosen);
            npu_rep["estimated_compute_s"] = json!((compute * 100.0).round() / 100.0);
            npu_rep["estimated_pass_s"] = json!((npu_pass * 100.0).round() / 100.0);
            npu_rep["best_share"] = json!(t.npu_share);
        }
        drop(nsynth);
    }
    rep["npu"] = npu_rep;
    crate::gpu::restore_state(saved_cpu);
    crate::npu::restore_state(saved_npu);
    drop(synth);
    rep["system"] = system();
    // Swapping Glint's weights to flash is slower than streaming them and fights
    // the streamer. Keep RESERVE_GB free so the phone never starts to swap.
    let swapped = swapped_gb();
    let avail = memory()["available_gb"].as_f64().unwrap_or(0.0);
    let mut effective = budget_gb;
    if budget_gb > 0.0 {
        if swapped > 0.1 {
            // Give back what the phone pushed to swap, plus a margin.
            effective = (budget_gb - swapped - 0.5).max(0.5);
            log(&format!("{swapped:.2} GB of Glint's memory was swapped out: lowering the RAM budget from {budget_gb:.1} to {effective:.1} GB"));
        } else if avail > RESERVE_GB + 0.25 {
            // RAM no layer is using: pin more layers (each pinned layer skips a flash read per pass)
            effective = (budget_gb + avail - RESERVE_GB).min(8.5);
            log(&format!("{avail:.2} GB of RAM is free: raising the RAM budget from {budget_gb:.1} to {effective:.1} GB (keeping {RESERVE_GB:.1} GB free)"));
        }
        t.budget_gb = Some(effective);
    } else {
        effective = t.budget_gb.unwrap_or(budget_gb);
    }
    rep["budget_gb"] = json!(effective);
    rep["budget_changed"] = json!(budget_gb > 0.0 && (effective - budget_gb).abs() > 0.2);
    t.save(model).map_err(|e| e.to_string())?;
    rep["tune"] = json!({"direct": t.direct, "lanes": t.lanes, "chunk_mb": t.chunk_mb, "threads": t.threads, "gpu_share": t.gpu_share, "npu_share": t.npu_share});
    Ok(TuneReport { tune: t, report: rep })
}

/// A short plain-text report the user can paste back.
pub fn text_report(v: &Value) -> String {
    let mut s = String::new();
    let m = &v["system"]["memory"];
    s += &format!("RAM: {} GB total, {} GB free. Swap {} GB (on flash: {} GB). Engine swapped out: {} GB\n",
        m["total_gb"], m["available_gb"], m["swap_total_gb"], m["flash_swap_gb"], m["engine_swapped_gb"]);
    if let Some(p) = v.get("plan") {
        s += &format!("Plan: {} of {} layers in RAM, {:.1} GB streamed per pass, ring {} buffers, lm_head {}\n",
            p["layers_in_ram"], p["layers_total"], p["streamed_gb"].as_f64().unwrap_or(0.0), p["ring"],
            if p["lm_head_pinned"].as_bool() == Some(true) { "in RAM" } else { "streamed" });
    }
    if let Some(b) = v.get("budget_gb") {
        let note = if v.get("budget_applied").and_then(|x| x.as_bool()).unwrap_or(false) {
            " (applied now)"
        } else if v.get("budget_kept").and_then(|x| x.as_bool()).unwrap_or(false) {
            " (kept the previous plan)"
        } else if v.get("budget_changed").and_then(|x| x.as_bool()).unwrap_or(false) {
            " (restart engine to apply)"
        } else {
            " (in use)"
        };
        s += &format!("RAM budget (weights + drafter): {:.1} GB{note}\n", b.as_f64().unwrap_or(0.0));
    }
    s += &format!("Flash: best {} GB/s ({})\n", v["flash"]["best_gbps"], v["tune"]);
    if let Some(rows) = v["cpu"]["tried"].as_array() {
        for r in rows {
            s += &format!("CPU {} threads: {} s/16-token pass\n", r["threads"], r["pass16_s"]);
        }
    }
    s += &format!("GPU: {} -> share {:.0}%, flash into shared memory {} GB/s\n", v["gpu"]["device"].as_str().unwrap_or(""),
        v["gpu"]["best_share"].as_f64().unwrap_or(0.0) * 100.0, v["gpu"]["shared_flash_gbps"]);
    if let Some(rows) = v["gpu"]["tried"].as_array() {
        for r in rows {
            s += &format!("  GPU {:.0}%: compute {} s, pass est {} s\n", r["share"].as_f64().unwrap_or(0.0) * 100.0, r["pass16_s"], r["pass_est_s"]);
        }
    }
    if let Some(n) = v.get("npu") {
        if n["check_error"].is_number() {
            s += &format!("NPU: {} -> share {:.0}%, result check error {}, full pass {} s, pass est {} s\n",
                n["device"].as_str().unwrap_or(""), n["best_share"].as_f64().unwrap_or(0.0) * 100.0,
                n["check_error"], n["full_pass16_s"], n["estimated_pass_s"]);
        } else {
            s += &format!("NPU: {} -> not used\n", n["device"].as_str().unwrap_or(""));
        }
    } else {
        s += &format!("NPU reachable: {}\n", v["system"]["npu"]["reachable"]);
    }
    if let Some(cpus) = v["system"]["cpus"].as_array() {
        let f: Vec<String> = cpus.iter().map(|c| format!("{}/{}", c["cur_mhz"], c["cap_mhz"])).collect();
        s += &format!("Clocks MHz (now/cap): {}\n", f.join(" "));
    }
    if let Some(th) = v["system"]["thermal"].as_array() {
        let f: Vec<String> = th.iter().take(12).map(|z| format!("{} {}C", z["zone"].as_str().unwrap_or(""), z["c"])).collect();
        if !f.is_empty() {
            s += &format!("Temps: {}\n", f.join(", "));
        }
    }
    if let Some(g) = v.get("generate") {
        s += &format!("Generate: {}\n", g);
    }
    s
}

/// GPU self-test on a synthetic layer: (max relative error, CPU-only s, split s) at `t` tokens.
pub fn gpu_selftest(threads: usize, share: f32, t: usize) -> Result<(f64, f64, f64), String> {
    let saved_npu = crate::npu::save_state();
    crate::npu::set_share(0.0);
    let out = (|| {
        if !crate::gpu::enable(share) {
            return Err(crate::gpu::describe());
        }
        let synth = synth_layer();
        let pool = Pool::new(threads);
        let err = gpu_check(&pool, &synth, t);
        crate::gpu::set_share(0.0);
        let c = layer_secs(&pool, &synth, t);
        crate::gpu::set_share(share);
        let g = layer_secs(&pool, &synth, t);
        Ok((err, c, g))
    })();
    crate::npu::restore_state(saved_npu);
    out
}

/// NPU self-test on a synthetic layer: (max relative error, CPU-only s, split s) at `t` tokens.
pub fn npu_selftest(threads: usize, share: f32, t: usize) -> Result<(f64, f64, f64), String> {
    let saved_npu = crate::npu::save_state();
    let saved_gpu = crate::gpu::save_state();
    crate::gpu::enable(0.0);
    let out = (|| {
        if !crate::npu::enable(share) {
            return Err(crate::npu::describe());
        }
        let synth = synth_layer();
        let pool = Pool::new(threads);
        let err = npu_check(&pool, &synth, t)
            .ok_or_else(|| "QNN HTP graph did not run (set GLINT_NPU_DEBUG=1 for the QNN error)".to_string())?;
        crate::npu::set_share(0.0);
        let c = layer_secs(&pool, &synth, t);
        crate::npu::set_share(share);
        let g = layer_secs(&pool, &synth, t);
        Ok((err, c, g))
    })();
    crate::npu::restore_state(saved_npu);
    crate::gpu::restore_state(saved_gpu);
    out
}
