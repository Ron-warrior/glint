//! On-device diagnostics and self-tuning for the Poco F6 (and other phones).
//!
//! `system()` reads what HyperOS/Android expose about memory, swap ("Memory
//! extension"), core clocks, temperatures and the NPU/GPU. `tune()` measures
//! flash read settings, compute thread counts and the best share of each
//! matmul on the GPU or the NPU, then writes `glint-tune.json` next to the
//! model; the engine applies it on every start.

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
        Tune {
            direct: true,
            lanes: 8,
            chunk_mb: 2,
            threads: crate::cpu::default_threads(),
            gpu_share: 0.0,
            npu_share: 0.0,
            budget_gb: None,
        }
    }
}

pub fn tune_path(model: &Path) -> PathBuf {
    model
        .parent()
        .unwrap_or(Path::new("."))
        .join("glint-tune.json")
}

/// A 0..1 share from JSON; a missing or non-finite value becomes 0 and an out-of-range value is clamped.
/// A positive value below 0.0005 is kept as written: `npu::enable` rounds it to 0
/// (NPU off), and callers (`load_engine`, the server's tune-apply path) log
/// "NPU off: share ... rounds to 0 (below 0.0005)" instead of treating it as a
/// broken accelerator.
fn share_from_json(v: Option<f64>) -> f32 {
    match v {
        Some(x) if x.is_finite() => (x as f32).clamp(0.0, 1.0),
        _ => 0.0,
    }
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
        let saved = v["threads"]
            .as_u64()
            .map(|x| x as usize)
            .filter(|&x| x >= 1);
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
            chunk_mb: v["chunk_mb"]
                .as_u64()
                .map(|x| x as usize)
                .unwrap_or(d.chunk_mb),
            threads,
            // v1 GPU share was measured against the broken 3-thread CPU result
            gpu_share: if ver >= 2 {
                v["gpu_share"].as_f64().unwrap_or(0.0) as f32
            } else {
                0.0
            },
            npu_share: if ver >= 3 {
                share_from_json(v["npu_share"].as_f64())
            } else {
                0.0
            },
            budget_gb: v["budget_gb"].as_f64(),
        })
    }
    pub fn save(&self, model: &Path) -> std::io::Result<()> {
        let v = json!({"version": Tune::VERSION, "direct": self.direct, "lanes": self.lanes, "chunk_mb": self.chunk_mb,
                       "threads": self.threads, "gpu_share": self.gpu_share, "npu_share": self.npu_share, "budget_gb": self.budget_gb});
        std::fs::write(tune_path(model), serde_json::to_vec_pretty(&v).unwrap())
    }
    /// Apply the flash settings (threads, accelerator shares and budget are applied by the loader).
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
            let n = v.split_whitespace().next()?.parse().ok()?;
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
        let Some(ty) = read_trim(format!("{d}/type")) else {
            continue;
        };
        let l = ty.to_lowercase();
        if !(l.contains("cpu")
            || l.contains("gpu")
            || l.contains("skin")
            || l.contains("nsp")
            || l.contains("ddr")
            || l.contains("batt")
            || l.contains("ufs")
            || l.contains("quiet")
            || l.contains("xo"))
        {
            continue;
        }
        if let Some(t) = read_trim(format!("{d}/temp")).and_then(|s| s.parse::<i64>().ok()) {
            let c = if t > 1000 {
                t as f64 / 1000.0
            } else {
                t as f64
            };
            out.push(json!({"zone": ty, "c": (c * 10.0).round() / 10.0}));
        }
    }
    json!(out)
}

/// What this process can prove about the Hexagon NPU right now: the kernel device
/// nodes and RPC library, whether QNN HTP is loaded, initialised and not disabled
/// (`available`), and whether an NPU matmul actually produced results (`used`:
/// switched on, at least one launch, no CPU fallback and no run-time disable).
pub fn npu() -> Value {
    let nodes = [
        "/dev/fastrpc-cdsp",
        "/dev/fastrpc-cdsp-secure",
        "/dev/adsprpc-smd",
    ];
    let mut found = Vec::new();
    for n in nodes {
        if Path::new(n).exists() {
            let ok = File::open(n).is_ok();
            found.push(json!({"node": n, "openable": ok}));
        }
    }
    let lib = [
        "/vendor/lib64/libcdsprpc.so",
        "/system/vendor/lib64/libcdsprpc.so",
    ]
    .iter()
    .any(|p| Path::new(p).exists());
    let reachable = found.iter().any(|f| f["openable"].as_bool() == Some(true)) && lib;
    let loaded = crate::npu::get().is_some();
    let reason = crate::npu::unavailable_reason();
    let disabled_reason = if loaded { reason.clone() } else { None };
    let available = loaded && disabled_reason.is_none();
    let share = crate::npu::share();
    let launches = crate::npu::LAUNCHES.load(Ordering::Relaxed);
    let fallbacks = crate::q4::npu_fallbacks();
    let enabled = share > 0.0;
    let used = enabled && launches > 0 && fallbacks == 0 && disabled_reason.is_none();
    let why = if used {
        Value::Null
    } else if let Some(r) = &disabled_reason {
        json!(format!("disabled after a QNN error: {r}"))
    } else if !loaded {
        json!(crate::npu::describe())
    } else if !enabled {
        json!("available; --npu <share> or the speed test turns it on")
    } else if fallbacks > 0 {
        json!("enabled, but an NPU matmul failed and its rows ran on the CPU")
    } else {
        json!("enabled, but no NPU matmul has run yet")
    };
    json!({"target": "Hexagon v73 (Snapdragon 8s Gen 3, Poco F6)", "devices": found, "fastrpc_lib": lib,
           "reachable": reachable, "loaded": loaded, "available": available, "disabled_reason": disabled_reason,
           "backend": crate::npu::describe(), "enabled": enabled, "used": used, "share": share,
           "launches": launches, "fallbacks": fallbacks, "why_not_used": why})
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
fn read_speed(
    path: &Path,
    h: &Header,
    first: usize,
    n: usize,
    buf: &mut AlignedBuf,
) -> Result<f64, String> {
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
    let shapes = [
        (4096usize, 6656usize),
        (256, 6656),
        (256, 6656),
        (4096, 6656),
        (6656, 4096),
        (19968, 6656),
        (19968, 6656),
        (6656, 19968),
    ];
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
        ws.push(Q4 {
            n,
            k,
            packed: base,
            scale: unsafe { base.add(pb) } as *const u16,
            offset: unsafe { base.add(pb + sb) } as *const u16,
        });
        bufs.push(b);
    }
    SynthLayer { _bufs: bufs, ws }
}

/// Seconds for one synthetic layer at `t` tokens (best of 3).
fn layer_secs(pool: &Pool, l: &SynthLayer, t: usize) -> f64 {
    let mut best = f64::MAX;
    let mut acts: Vec<QAct> = Vec::new();
    for w in &l.ws {
        let x: Vec<f32> = (0..t * w.k)
            .map(|i| ((i * 2654435761usize) % 1000) as f32 / 500.0 - 1.0)
            .collect();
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
        let x: Vec<f32> = (0..t * w.k)
            .map(|i| ((i * 40503) % 997) as f32 / 498.0 - 1.0)
            .collect();
        let mut a = QAct::new();
        a.quantize(&x, t, w.k);
        let keep = crate::gpu::share();
        crate::gpu::set_share(0.0);
        let mut cpu = vec![0f32; t * w.n];
        matmul(pool, w, &a, &mut cpu);
        crate::gpu::set_share(keep);
        let mut mix = vec![0f32; t * w.n];
        matmul(pool, w, &a, &mut mix);
        let scale = cpu
            .iter()
            .fold(0f64, |m, v| m.max(v.abs() as f64))
            .max(1e-6);
        let mut shown = 0;
        for (i, (x, y)) in cpu.iter().zip(&mix).enumerate() {
            let e = ((x - y).abs() as f64) / scale;
            if e > 1e-4 && shown < 6 && std::env::var_os("GLINT_GPU_DEBUG").is_some() {
                eprintln!(
                    "[gpu] n={} t={} row={} cpu={x} gpu={y}",
                    w.n,
                    i / w.n,
                    i % w.n
                );
                shown += 1;
            }
            worst = worst.max(e);
        }
    }
    worst
}

/// Upper limit for the max relative error of the NPU+CPU split against CPU only
/// on the synthetic layer. 3e-3 is the design limit for fp16 HTP accumulation;
/// only a real CPU-vs-NPU check on the phone proves the NPU meets it.
pub const NPU_MAX_ERROR: f64 = 3e-3;

/// Mirrors the NPU path limits in `npu.rs` (`ROW_GRID`, `MAX_NPU_ROWS`, `GS`,
/// `MIN_T` = 2, max `t` = 16): a matmul runs on the NPU only for 2..=16 tokens,
/// `k % 256 == 0`, `n <= 100000`, and when the share rounds down to at least one
/// 64-row group. Keep these in step with `npu.rs`.
const NPU_ROW_GRID: usize = 64;
const NPU_MAX_ROWS: usize = 100_000;
const NPU_K_MULTIPLE: usize = 256;
const NPU_MAX_T: usize = 16;

fn npu_rows(n: usize, share: f32) -> usize {
    if share >= 0.999 {
        return n;
    }
    let raw = (n as f64 * share as f64) as usize;
    (raw / NPU_ROW_GRID) * NPU_ROW_GRID
}

/// 1 when this matrix is expected to run on the NPU at `share` for `t` tokens, else 0.
fn expected_npu_launch(n: usize, k: usize, share: f32, t: usize) -> u64 {
    let runs = (2..=NPU_MAX_T).contains(&t)
        && k.is_multiple_of(NPU_K_MULTIPLE)
        && n <= NPU_MAX_ROWS
        && npu_rows(n, share) >= NPU_ROW_GRID;
    if runs {
        1
    } else {
        0
    }
}

/// NPU launches expected from one `layer_secs` timing call (three passes over
/// every synthetic matrix at `share` and `t` tokens). Used to reject a split
/// time that was measured partly on the CPU after a graph failed to build.
fn expected_timing_launches(l: &SynthLayer, share: f32, t: usize) -> u64 {
    let per_pass: u64 =
        l.ws.iter()
            .map(|w| expected_npu_launch(w.n, w.k, share, t))
            .sum();
    3 * per_pass
}

/// True only when every matrix that should have run on the NPU really launched
/// there and no row was recomputed on the CPU. A failed execute or weight
/// update returns `None` before `LAUNCHES` is increased and disables the NPU
/// path; a failed graph build, or a later shape failing after the first matrix
/// launched, leaves the CPU output for that matrix (error 0).
/// `q4::npu_fallbacks` only counts the defensive `Pending::finish()` path. Such
/// a run proves nothing about the NPU, so the launch count must equal the
/// expected count and be at least one. A concurrent NPU launch can only make
/// this stricter.
fn npu_result_is_valid(
    launches_before: u64,
    launches_after: u64,
    expected_launches: u64,
    fallbacks_before: u64,
    fallbacks_after: u64,
) -> bool {
    expected_launches > 0
        && launches_after.saturating_sub(launches_before) == expected_launches
        && fallbacks_after == fallbacks_before
}

/// Max relative error of NPU+CPU split vs CPU only on the synthetic layer.
/// `None` means the check proves nothing about the NPU: no NPU matmul was
/// expected at this share, a launch did not happen, not every expected matrix
/// launched, a row was recomputed on the CPU, or a QNN error disabled the NPU
/// path during the check.
fn npu_check(pool: &Pool, l: &SynthLayer, t: usize) -> Option<f64> {
    let before = crate::npu::LAUNCHES.load(Ordering::Relaxed);
    let fallbacks_before = crate::q4::npu_fallbacks();
    let mut expected = 0u64;
    let mut worst = 0f64;
    for w in l.ws.iter().take(2) {
        let x: Vec<f32> = (0..t * w.k)
            .map(|i| ((i * 40503) % 997) as f32 / 498.0 - 1.0)
            .collect();
        let mut a = QAct::new();
        a.quantize(&x, t, w.k);
        let keep = crate::npu::share();
        expected += expected_npu_launch(w.n, w.k, keep, t);
        crate::npu::set_share(0.0);
        let mut cpu = vec![0f32; t * w.n];
        matmul(pool, w, &a, &mut cpu);
        crate::npu::set_share(keep);
        let mut mix = vec![0f32; t * w.n];
        matmul(pool, w, &a, &mut mix);
        let scale = cpu
            .iter()
            .fold(0f64, |m, v| m.max(v.abs() as f64))
            .max(1e-6);
        let mut shown = 0;
        for (i, (x, y)) in cpu.iter().zip(&mix).enumerate() {
            let e = ((x - y).abs() as f64) / scale;
            if e > 1e-3 && shown < 6 && std::env::var_os("GLINT_NPU_DEBUG").is_some() {
                eprintln!(
                    "[npu] n={} t={} row={} cpu={x} npu={y}",
                    w.n,
                    i / w.n,
                    i % w.n
                );
                shown += 1;
            }
            worst = worst.max(e);
        }
    }
    if crate::npu::unavailable_reason().is_some() {
        return None;
    }
    if !npu_result_is_valid(
        before,
        crate::npu::LAUNCHES.load(Ordering::Relaxed),
        expected,
        fallbacks_before,
        crate::q4::npu_fallbacks(),
    ) {
        return None;
    }
    Some(worst)
}

pub struct TuneReport {
    pub tune: Tune,
    pub report: Value,
}

/// Measure and pick the fastest settings for this phone. `log` gets progress lines.
pub fn tune(
    model: &Path,
    prev: &Tune,
    budget_gb: f64,
    mut log: impl FnMut(&str),
) -> Result<TuneReport, String> {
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
    let mut try_io = |direct: bool,
                      lanes: usize,
                      chunk: usize,
                      nl: usize,
                      log: &mut dyn FnMut(&str)|
     -> f64 {
        IO.direct.store(direct, Ordering::Relaxed);
        IO.lanes.store(lanes, Ordering::Relaxed);
        IO.chunk_mb.store(chunk, Ordering::Relaxed);
        let nl = if std::env::var_os("GLINT_TUNE_QUICK").is_some() {
            1
        } else {
            nl
        };
        let first = next(nl);
        let gbs = read_speed(model, &h, first, nl, &mut buf).unwrap_or(0.0);
        log(&format!(
            "flash {} {lanes} lanes x {chunk} MB: {gbs:.2} GB/s",
            if direct { "direct" } else { "buffered" }
        ));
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
        log(&format!(
            "{n} threads: {s16:.2} s per 16-token pass, {s1:.2} s per 1-token pass"
        ));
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
        let shared_gbps = read_speed(
            model,
            &h,
            first,
            if std::env::var_os("GLINT_TUNE_QUICK").is_some() {
                1
            } else {
                2
            },
            &mut gbuf,
        )
        .unwrap_or(0.0);
        drop(gbuf);
        log(&format!(
            "flash into GPU-shared memory: {shared_gbps:.2} GB/s"
        ));
        let gsynth = crate::gpu::with_alloc(synth_layer);
        let pool = Pool::new(t.threads);
        let saved = crate::gpu::save_state();
        let ok_share = crate::gpu::enable(0.3);
        let err = if ok_share {
            gpu_check(&pool, &gsynth, 9)
        } else {
            1.0
        };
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
    let available = crate::npu::get().is_some() && crate::npu::unavailable_reason().is_none();
    let mut npu_rep = json!({"device": crate::npu::describe(), "available": available,
                              "threshold": NPU_MAX_ERROR, "best_share": 0.0});
    if available {
        log(&format!("measuring the NPU: {}", crate::npu::describe()));
        let pool = Pool::new(t.threads);
        let nsynth = synth_layer();
        crate::gpu::enable(0.0);
        // 1. All rows on the NPU: a real CPU-vs-NPU check, then a synthetic layer time.
        let ok = crate::npu::enable(1.0);
        let full_check = if ok {
            npu_check(&pool, &nsynth, 9)
        } else {
            None
        };
        match full_check {
            Some(e) if e < NPU_MAX_ERROR => {
                log(&format!("NPU result check (all rows on NPU): max error {e:.2e} (limit {NPU_MAX_ERROR:.0e})"));
                npu_rep["full_check_error"] = json!(e);
                let full = layer_secs(&pool, &nsynth, 16) * layers;
                npu_rep["full_pass16_s"] = json!(full);
                // A failed QNN call in the all-rows timing disables the NPU. Keep
                // that reason and do not test a split share after the disable
                // (enabling another share resets the context and clears it).
                let full_disabled = crate::npu::unavailable_reason();
                if let Some(why) = &full_disabled {
                    log(&format!(
                        "NPU disabled during all-rows timing: {why}; no split share tested"
                    ));
                    npu_rep["disabled_reason"] = json!(why);
                }
                // Pick a split share: aim for the CPU and NPU parts to take the same time.
                let c = best_pass;
                let raw_share = if c + full > 0.0 { c / (c + full) } else { 0.25 };
                let cand =
                    ((raw_share.clamp(0.15, 0.9) * 20.0).round() / 20.0).clamp(0.15, 0.9) as f32;
                // 2. Check and time that split at the actual share the engine would use.
                if full_disabled.is_none() {
                    crate::npu::enable(cand);
                }
                let cand_check = if full_disabled.is_none() {
                    npu_check(&pool, &nsynth, 9)
                } else {
                    None
                };
                match cand_check {
                    Some(ce) if ce < NPU_MAX_ERROR => {
                        let timing_before = crate::npu::LAUNCHES.load(Ordering::Relaxed);
                        let split = layer_secs(&pool, &nsynth, 16) * layers;
                        let timing_launched =
                            crate::npu::LAUNCHES.load(Ordering::Relaxed) - timing_before;
                        // `npu::enable` stores shares in 1/1000 steps; use the
                        // share the engine actually runs with.
                        let cand_share = crate::npu::share();
                        let timing_expected = expected_timing_launches(&nsynth, cand_share, 16);
                        let timing_reason = crate::npu::unavailable_reason();
                        let timing_ok = timing_reason.is_none()
                            && timing_expected > 0
                            && timing_launched == timing_expected;
                        let npu_pass = est(best, split);
                        let gpu_pass_best = gpu_rows
                            .iter()
                            .filter_map(|r| r["pass_est_s"].as_f64())
                            .fold(f64::INFINITY, f64::min);
                        let gpu_comp_best = gpu_rows
                            .iter()
                            .filter_map(|r| r["pass16_s"].as_f64())
                            .fold(f64::INFINITY, f64::min);
                        log(&format!(
                            "NPU share {:.0}%: result check error {ce:.2e} (limit {NPU_MAX_ERROR:.0e}), synthetic pass {:.2} s, pass estimate {:.2} s (CPU only {:.2} s)",
                            cand * 100.0, split, npu_pass, cpu_pass
                        ));
                        npu_rep["tested_share"] = json!(cand);
                        npu_rep["check_error"] = json!(ce);
                        npu_rep["pass16_s"] = json!(split);
                        npu_rep["pass_est_s"] = json!(npu_pass);
                        npu_rep["timing_launches"] = json!(timing_launched);
                        npu_rep["timing_expected"] = json!(timing_expected);
                        let npu_better = split < best_pass * 0.95 && npu_pass <= cpu_pass * 1.02;
                        let gpu_better = t.gpu_share > 0.0 && gpu_pass_best < cpu_pass * 0.95;
                        let pick_npu = timing_ok
                            && npu_better
                            && (!gpu_better
                                || npu_pass < gpu_pass_best * 0.95
                                || (split < gpu_comp_best * 0.95
                                    && npu_pass <= gpu_pass_best * 1.02));
                        if pick_npu {
                            t.npu_share = cand;
                            t.gpu_share = 0.0;
                            npu_rep["best_share"] = json!(cand);
                        } else if let Some(why) = timing_reason {
                            log(&format!(
                                "NPU share {:.0}% rejected: NPU disabled during timing: {why}",
                                cand * 100.0
                            ));
                        } else if timing_expected == 0 || timing_launched != timing_expected {
                            log(&format!(
                                "NPU share {:.0}% rejected: timing ran {} of {} expected NPU matmuls; split time proves no NPU speed",
                                cand * 100.0, timing_launched, timing_expected
                            ));
                        }
                    }
                    Some(ce) => {
                        log(&format!(
                            "NPU share {:.0}% rejected: result check error {ce:.2e} is above the limit {NPU_MAX_ERROR:.0e}",
                            cand * 100.0
                        ));
                        npu_rep["tested_share"] = json!(cand);
                        npu_rep["check_error"] = json!(ce);
                    }
                    None => {
                        if let Some(why) = &full_disabled {
                            log(&format!(
                                "NPU share {:.0}% not tested: NPU disabled during all-rows timing: {why}",
                                cand * 100.0
                            ));
                        } else {
                            log(&format!(
                                "NPU graph did not run at share {:.0}% (set GLINT_NPU_DEBUG=1 for the QNN error)",
                                cand * 100.0
                            ));
                        }
                        npu_rep["tested_share"] = json!(cand);
                    }
                }
            }
            Some(e) => {
                log(&format!(
                    "NPU rejected: result check error {e:.2e} is above the limit {NPU_MAX_ERROR:.0e}; staying on CPU/GPU"
                ));
                npu_rep["check_error"] = json!(e);
            }
            None => log("NPU graph did not run (set GLINT_NPU_DEBUG=1 for the QNN error)"),
        }
        // A failed QNN call during tuning sets `disabled_reason`. Capture the
        // device line and the reason BEFORE `enable(0.0)`: turning the NPU off
        // resets the context, which clears `disabled_reason`, so reading it
        // afterwards would hide the failure from the report and the log.
        let device_line = crate::npu::describe();
        let disabled_reason = crate::npu::unavailable_reason();
        crate::npu::enable(0.0);
        npu_rep["device"] = json!(device_line);
        if let Some(why) = disabled_reason {
            npu_rep["disabled_reason"] = json!(why);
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
    Ok(TuneReport {
        tune: t,
        report: rep,
    })
}

/// A short plain-text report the user can paste back.
pub fn text_report(v: &Value) -> String {
    let mut s = String::new();
    let m = &v["system"]["memory"];
    s += &format!(
        "RAM: {} GB total, {} GB free. Swap {} GB (on flash: {} GB). Engine swapped out: {} GB\n",
        m["total_gb"],
        m["available_gb"],
        m["swap_total_gb"],
        m["flash_swap_gb"],
        m["engine_swapped_gb"]
    );
    if let Some(p) = v.get("plan") {
        s += &format!("Plan: {} of {} layers in RAM, {:.1} GB streamed per pass, ring {} buffers, lm_head {}\n",
            p["layers_in_ram"], p["layers_total"], p["streamed_gb"].as_f64().unwrap_or(0.0), p["ring"],
            if p["lm_head_pinned"].as_bool() == Some(true) { "in RAM" } else { "streamed" });
    }
    if let Some(b) = v.get("budget_gb") {
        let note = if v
            .get("budget_applied")
            .and_then(|x| x.as_bool())
            .unwrap_or(false)
        {
            " (applied now)"
        } else if v
            .get("budget_kept")
            .and_then(|x| x.as_bool())
            .unwrap_or(false)
        {
            " (kept the previous plan)"
        } else if v
            .get("budget_changed")
            .and_then(|x| x.as_bool())
            .unwrap_or(false)
        {
            " (restart engine to apply)"
        } else {
            " (in use)"
        };
        s += &format!(
            "RAM budget (weights + drafter): {:.1} GB{note}\n",
            b.as_f64().unwrap_or(0.0)
        );
    }
    s += &format!(
        "Flash: best {} GB/s ({})\n",
        v["flash"]["best_gbps"], v["tune"]
    );
    if let Some(rows) = v["cpu"]["tried"].as_array() {
        for r in rows {
            s += &format!(
                "CPU {} threads: {} s/16-token pass\n",
                r["threads"], r["pass16_s"]
            );
        }
    }
    s += &format!(
        "GPU: {} -> share {:.0}%, flash into shared memory {} GB/s\n",
        v["gpu"]["device"].as_str().unwrap_or(""),
        v["gpu"]["best_share"].as_f64().unwrap_or(0.0) * 100.0,
        v["gpu"]["shared_flash_gbps"]
    );
    if let Some(rows) = v["gpu"]["tried"].as_array() {
        for r in rows {
            s += &format!(
                "  GPU {:.0}%: compute {} s, pass est {} s\n",
                r["share"].as_f64().unwrap_or(0.0) * 100.0,
                r["pass16_s"],
                r["pass_est_s"]
            );
        }
    }
    if let Some(n) = v.get("npu").filter(|n| n.is_object()) {
        let dev = n["device"].as_str().unwrap_or("");
        let share = n["best_share"].as_f64().unwrap_or(0.0);
        let limit = n["threshold"].as_f64().unwrap_or(NPU_MAX_ERROR);
        if share > 0.0 && n["pass16_s"].is_number() {
            s += &format!(
                "NPU: {dev} -> share {:.0}%, result check error {:.2e} (limit {limit:.0e}), synthetic pass {:.2} s, pass est {:.2} s\n",
                share * 100.0,
                n["check_error"].as_f64().unwrap_or(0.0),
                n["pass16_s"].as_f64().unwrap_or(0.0),
                n["pass_est_s"].as_f64().unwrap_or(0.0)
            );
        } else if let Some(e) = n["check_error"].as_f64() {
            s += &format!(
                "NPU: {dev} -> not used, result check error {e:.2e} (limit {limit:.0e})\n"
            );
        } else {
            s += &format!("NPU: {dev} -> not used\n");
        }
    } else {
        s += &format!("NPU reachable: {}\n", v["system"]["npu"]["reachable"]);
    }
    if let Some(cpus) = v["system"]["cpus"].as_array() {
        let f: Vec<String> = cpus
            .iter()
            .map(|c| format!("{}/{}", c["cur_mhz"], c["cap_mhz"]))
            .collect();
        s += &format!("Clocks MHz (now/cap): {}\n", f.join(" "));
    }
    if let Some(th) = v["system"]["thermal"].as_array() {
        let f: Vec<String> = th
            .iter()
            .take(12)
            .map(|z| format!("{} {}C", z["zone"].as_str().unwrap_or(""), z["c"]))
            .collect();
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

/// Smallest positive NPU share that does any work: `npu::enable` stores the share
/// in 0.1% (1/1000) steps, so a positive share below 0.0005 rounds to 0 and turns
/// the NPU off. The CLI (`parse_npu_value`, `parse_nputest_args`) rejects such
/// values with exit code 2; this check keeps direct library calls consistent.
const NPU_MIN_SHARE: f32 = 0.0005;

/// Check the NPU self-test arguments before any QNN library is touched.
fn check_npu_selftest_args(share: f32, t: usize) -> Result<(), String> {
    if !share.is_finite() || share < NPU_MIN_SHARE || share > 1.0 {
        return Err(format!(
            "share must be between 0.0005 and 1, got {share} (shares round to 0.1% steps; a positive share below 0.0005 rounds to 0 and turns the NPU off)"
        ));
    }
    if !(2..=16).contains(&t) {
        return Err(format!(
            "tokens must be between 2 and 16, got {t} (single-token decode stays on the CPU)"
        ));
    }
    Ok(())
}

/// NPU self-test on a synthetic layer: (max relative error, CPU-only s, split s) at `t` tokens.
/// Returns an error when the arguments are out of range, when QNN HTP is unavailable,
/// or when no NPU matmul launched (so no NPU result is claimed).
pub fn npu_selftest(threads: usize, share: f32, t: usize) -> Result<(f64, f64, f64), String> {
    check_npu_selftest_args(share, t)?;
    let saved_npu = crate::npu::save_state();
    let saved_gpu = crate::gpu::save_state();
    crate::gpu::enable(0.0);
    let out = (|| {
        if crate::npu::get().is_none() {
            return Err(crate::npu::describe());
        }
        if let Some(why) = crate::npu::unavailable_reason() {
            return Err(format!("NPU disabled: {why}"));
        }
        if !crate::npu::enable(share) {
            return Err(crate::npu::describe());
        }
        let synth = synth_layer();
        let pool = Pool::new(threads);
        let err = npu_check(&pool, &synth, t).ok_or_else(|| {
            // The reason is still live here, before `restore_state()` resets the
            // context (which clears `disabled_reason`). Keep it in the error so
            // the CLI prints it instead of a generic message.
            match crate::npu::unavailable_reason() {
                Some(why) => format!("NPU disabled: {why}"),
                None => format!(
                    "QNN HTP graph did not run at share {share} (set GLINT_NPU_DEBUG=1 for the QNN error; a small share can round down to zero rows)"
                ),
            }
        })?;
        crate::npu::set_share(0.0);
        let c = layer_secs(&pool, &synth, t);
        crate::npu::set_share(share);
        // `npu::set_share` rounds to 1/1000 steps (raw 0.2496 runs as 0.25).
        // The expected launch count must use the rounded share the NPU path
        // really sees, or a working NPU fails at the 256-row boundary.
        let actual_share = crate::npu::share();
        let timing_before = crate::npu::LAUNCHES.load(Ordering::Relaxed);
        let g = layer_secs(&pool, &synth, t);
        if let Some(why) = crate::npu::unavailable_reason() {
            // The reason is still live here, before `restore_state()` resets the
            // context (which clears `disabled_reason`). Fail the check instead
            // of returning a pass with a split time measured partly on the CPU.
            return Err(format!("NPU disabled during nputest timing: {why}"));
        }
        let timing_launched = crate::npu::LAUNCHES.load(Ordering::Relaxed) - timing_before;
        let timing_expected = expected_timing_launches(&synth, actual_share, t);
        if timing_expected == 0 || timing_launched != timing_expected {
            return Err(format!(
                "NPU timing ran {timing_launched} of {timing_expected} expected NPU matmuls at share {actual_share}: split time proves no NPU speed (set GLINT_NPU_DEBUG=1 for the QNN error)"
            ));
        }
        Ok((err, c, g))
    })();
    crate::npu::restore_state(saved_npu);
    crate::gpu::restore_state(saved_gpu);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_model(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("glint-diag-test-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("m.glint")
    }

    #[test]
    fn tune_roundtrip_keeps_npu_share() {
        let m = temp_model("roundtrip");
        // Tune::load clamps threads to the usable cores it finds on this host,
        // so pick a value within that limit to test the round trip itself.
        let threads = crate::cpu::topology().all.len().max(1).min(3);
        let t = Tune {
            direct: false,
            lanes: 4,
            chunk_mb: 4,
            threads,
            gpu_share: 0.0,
            npu_share: 0.35,
            budget_gb: Some(3.5),
        };
        t.save(&m).unwrap();
        let v: Value = serde_json::from_slice(&std::fs::read(tune_path(&m)).unwrap()).unwrap();
        assert_eq!(v["version"], 3);
        let got = Tune::load(&m).unwrap();
        assert_eq!(got.npu_share, 0.35);
        assert_eq!(got.gpu_share, 0.0);
        assert_eq!(got.threads, threads);
        std::fs::remove_dir_all(m.parent().unwrap()).ok();
    }

    #[test]
    fn tune_load_clamps_threads_to_usable_cores() {
        let m = temp_model("clamp-threads");
        let cores = crate::cpu::topology().all.len().max(1);
        let t = Tune {
            threads: cores + 4,
            ..Tune::default()
        };
        t.save(&m).unwrap();
        let got = Tune::load(&m).unwrap();
        assert_eq!(got.threads, cores);
        std::fs::remove_dir_all(m.parent().unwrap()).ok();
    }

    #[test]
    fn older_tune_files_do_not_enable_the_npu() {
        let m = temp_model("old");
        let v = json!({"version": 2, "threads": 2, "gpu_share": 0.25, "npu_share": 0.5});
        std::fs::write(tune_path(&m), serde_json::to_vec(&v).unwrap()).unwrap();
        let got = Tune::load(&m).unwrap();
        assert_eq!(got.gpu_share, 0.25);
        assert_eq!(got.npu_share, 0.0);
        std::fs::remove_dir_all(m.parent().unwrap()).ok();
    }

    #[test]
    fn out_of_range_npu_share_is_clamped_on_load() {
        let m = temp_model("clamp");
        let write = |x: f64| {
            std::fs::write(
                tune_path(&m),
                serde_json::to_vec(&json!({"version": 3, "npu_share": x})).unwrap(),
            )
            .unwrap();
            Tune::load(&m).unwrap().npu_share
        };
        assert_eq!(write(7.5), 1.0);
        assert_eq!(write(-0.5), 0.0);
        assert_eq!(write(0.4), 0.4);
        // Below 0.0005 stays as written so the loader can log why it is off;
        // npu::enable() rounds it to 0 and returns false (NPU off).
        assert_eq!(write(0.0004), 0.0004);
        assert_eq!(write(0.0005), 0.0005);
        std::fs::remove_dir_all(m.parent().unwrap()).ok();
    }

    #[test]
    fn npu_result_requires_every_expected_launch_and_no_cpu_fallback() {
        // A real NPU run: both expected matrices launched, no fallback.
        assert!(npu_result_is_valid(4, 6, 2, 7, 7));
        // No launch at all: proves nothing.
        assert!(!npu_result_is_valid(4, 4, 2, 7, 7));
        // Only the first matrix launched (the second matrix's graph build or
        // execute failed, so its output is the CPU output with error 0): this
        // must not count as a pass.
        assert!(!npu_result_is_valid(4, 5, 2, 7, 7));
        // More launches than expected cannot happen from this check alone;
        // treat it as invalid rather than guessing.
        assert!(!npu_result_is_valid(4, 7, 2, 7, 7));
        // A share that rounds down to zero rows expects no NPU work: proves nothing.
        assert!(!npu_result_is_valid(4, 4, 0, 7, 7));
        assert!(!npu_result_is_valid(4, 5, 0, 7, 7));
        // A defensive Pending::finish fallback fired (not expected in normal
        // runs): rows were recomputed on the CPU, so the output could fake a
        // zero error, and the check must not count.
        assert!(!npu_result_is_valid(4, 5, 1, 7, 8));
        // Both happened (several rows failed in one call).
        assert!(!npu_result_is_valid(4, 6, 2, 7, 9));
    }

    #[test]
    fn expected_npu_launches_mirror_the_npu_row_split() {
        // The synthetic layer's first two matrices are 4096 x 6656 and 256 x 6656.
        assert_eq!(npu_rows(256, 0.3), 64); // floor(76.8 / 64) * 64
        assert_eq!(npu_rows(256, 0.2), 0); // 51.2 rows -> 0 groups of 64
        assert_eq!(expected_npu_launch(256, 6656, 0.3, 16), 1);
        assert_eq!(expected_npu_launch(256, 6656, 0.2, 16), 0);
        assert_eq!(npu_rows(4096, 1.0), 4096);
        assert_eq!(npu_rows(4096, 0.999), 4096);
        assert_eq!(npu_rows(4096, 0.3), 1216); // floor(1228.8 / 64) * 64
        assert_eq!(npu_rows(4096, 0.0156), 0); // 63.8 rows -> 0 groups of 64
        assert_eq!(npu_rows(4096, 0.0157), 64);
        // 4096 x 6656 at 30% and 100% runs on the NPU for 2..=16 tokens.
        assert_eq!(expected_npu_launch(4096, 6656, 0.3, 2), 1);
        assert_eq!(expected_npu_launch(4096, 6656, 1.0, 16), 1);
        // A tiny share rounds down to zero rows: no NPU launch expected.
        assert_eq!(expected_npu_launch(4096, 6656, 0.0005, 16), 0);
        // Shapes outside the NPU path never launch there.
        assert_eq!(expected_npu_launch(4096, 100, 0.3, 16), 0);
        assert_eq!(expected_npu_launch(200_000, 6656, 1.0, 16), 0);
        assert_eq!(expected_npu_launch(4096, 6656, 0.3, 1), 0);
        assert_eq!(expected_npu_launch(4096, 6656, 0.3, 17), 0);
        assert_eq!(expected_npu_launch(4096, 6656, 0.0, 16), 0);
    }

    #[test]
    fn expected_timing_launches_use_the_rounded_npu_share() {
        let l = synth_layer();
        // npu::enable/set_share stores shares in 1/1000 steps: raw 0.2496
        // runs as 0.250. At the raw value the two 256-row matrices round down
        // to 0 NPU rows (63.9 rows), but at the rounded 0.250 they get one
        // 64-row group and launch. The timing expectation must use the rounded
        // share, or a working NPU fails with "ran 24 of 18".
        let rounded = (0.2496f32 * 1000.0).round() / 1000.0;
        assert_eq!(rounded, 0.25);
        assert_eq!(expected_npu_launch(256, 6656, 0.2496, 16), 0);
        assert_eq!(expected_npu_launch(256, 6656, rounded, 16), 1);
        assert_eq!(expected_timing_launches(&l, 0.2496, 16), 18); // 6 per pass
        assert_eq!(expected_timing_launches(&l, rounded, 16), 24); // 8 per pass
                                                                   // Default nputest 16 0.3 and full share: every synthetic matrix runs
                                                                   // on the NPU, three timing passes (8 * 3 = 24).
        assert_eq!(expected_timing_launches(&l, 0.3, 16), 24);
        assert_eq!(expected_timing_launches(&l, 1.0, 16), 24);
        // Single-token decode never uses the NPU.
        assert_eq!(expected_timing_launches(&l, 0.3, 1), 0);
    }

    #[test]
    fn npu_selftest_rejects_bad_arguments_before_touching_qnn() {
        // Bad shares are rejected before QNN is touched: these calls return
        // the share error on a CPU-only machine too (no "unavailable" text).
        for bad in [0.0, -0.5, 0.0004, 0.00049, f32::NAN, f32::INFINITY, 1.5] {
            let msg = npu_selftest(1, bad, 16).unwrap_err();
            assert!(msg.contains("between 0.0005 and 1"), "{bad}: {msg}");
            assert!(msg.contains("0.1% steps"), "{bad}: {msg}");
            assert!(msg.contains("below 0.0005 rounds to 0"), "{bad}: {msg}");
        }
        for bad_t in [0, 1, 17, 32] {
            let msg = check_npu_selftest_args(0.3, bad_t).unwrap_err();
            assert!(msg.contains("between 2 and 16"), "{bad_t}: {msg}");
        }
        // The accepted range is [0.0005, 1] (0.1% steps; 0.0005 rounds to 0.001).
        assert!(check_npu_selftest_args(0.0005, 2).is_ok());
        assert!(check_npu_selftest_args(0.0005, 16).is_ok());
        assert!(check_npu_selftest_args(0.3, 16).is_ok());
        assert!(check_npu_selftest_args(1.0, 16).is_ok());
        assert!(check_npu_selftest_args(1.0001, 16).is_err());
    }

    #[test]
    fn npu_report_never_claims_use_without_a_real_valid_launch() {
        let v = npu();
        // Fields must always be present so the report is explicit.
        for key in [
            "target",
            "devices",
            "fastrpc_lib",
            "reachable",
            "loaded",
            "available",
            "backend",
            "enabled",
            "used",
            "share",
            "launches",
            "fallbacks",
            "why_not_used",
        ] {
            assert!(v.get(key).is_some(), "missing {key}: {v}");
        }
        assert!(v["launches"].is_u64());
        assert!(v["fallbacks"].is_u64());
        if crate::npu::get().is_none() {
            // CPU-only machine: the report must say so, and why_not_used must be a reason string.
            assert_eq!(v["available"], json!(false));
            assert_eq!(v["used"], json!(false));
            assert!(v["disabled_reason"].is_null());
            assert!(
                v["why_not_used"]
                    .as_str()
                    .unwrap_or("")
                    .starts_with("unavailable"),
                "{v}"
            );
        }
        if v["used"] == json!(true) {
            assert_eq!(v["enabled"], json!(true));
            assert_eq!(v["available"], json!(true));
            assert_eq!(v["fallbacks"], json!(0));
            assert!(v["why_not_used"].is_null());
        }
    }

    fn report_with_npu(npu: Value) -> Value {
        json!({"system": {"memory": {}, "npu": {"reachable": false}}, "flash": {"best_gbps": 0.0}, "tune": {},
               "gpu": {"device": "unavailable", "best_share": 0.0}, "npu": npu})
    }

    #[test]
    fn text_report_handles_npu_states_without_inventing_values() {
        let accepted = report_with_npu(json!({
            "device": "Hexagon HTP (QNN 2.18) via libQnnHtp.so", "available": true, "threshold": 0.003,
            "best_share": 0.35, "check_error": 0.0002, "pass16_s": 1.25, "pass_est_s": 4.5
        }));
        let s = text_report(&accepted);
        assert!(
            s.contains("NPU: Hexagon HTP (QNN 2.18) via libQnnHtp.so -> share 35%"),
            "{s}"
        );
        assert!(s.contains("result check error 2.00e-4 (limit 3e-3)"), "{s}");
        assert!(s.contains("synthetic pass 1.25 s, pass est 4.50 s"), "{s}");

        let rejected = report_with_npu(json!({
            "device": "Hexagon HTP", "available": true, "threshold": 0.003, "best_share": 0.0, "check_error": 0.02
        }));
        let s = text_report(&rejected);
        assert!(
            s.contains("NPU: Hexagon HTP -> not used, result check error 2.00e-2 (limit 3e-3)"),
            "{s}"
        );
        assert!(!s.contains("synthetic pass"), "{s}");

        let skipped = report_with_npu(json!({
            "device": "Hexagon HTP", "available": true, "threshold": 0.003, "best_share": 0.0, "tested_share": 0.3
        }));
        let s = text_report(&skipped);
        assert!(s.contains("NPU: Hexagon HTP -> not used"), "{s}");
        assert!(!s.contains("synthetic pass"), "{s}");

        let unavailable = report_with_npu(json!({
            "device": "unavailable: no QNN HTP library found", "available": false, "threshold": 0.003, "best_share": 0.0
        }));
        let s = text_report(&unavailable);
        assert!(
            s.contains("NPU: unavailable: no QNN HTP library found -> not used"),
            "{s}"
        );
    }
}
