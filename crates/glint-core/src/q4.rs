//! INT4(gs=256, fp16 scale + fractional fp16 offset) x INT8(per-token) linear
//! layers, following Meta's QAT quantization spec:
//!
//!   W[n,k] = (q[n,k] + off[n,g]) * s[n,g]          (dequantized weight)
//!   x[t,k] = xq[t,k] * xs[t]                        (dynamic per-token INT8)
//!   y[t,n] = xs[t] * sum_g s[n,g] * ( sum_k q*xq  +  off[n,g] * sum_k xq )
//!
//! The inner sum is pure integer math (SDOT on ARMv8.2, SMMLA on i8mm), and
//! accumulation is fp32.

use crate::num::{f16_table, fp16_round};
use crate::pool::Pool;
use std::sync::atomic::{AtomicU64, Ordering};

pub const GS: usize = 256;

/// A borrowed view of one quantized matrix [n, k].
#[derive(Clone, Copy)]
pub struct Q4 {
    pub n: usize,
    pub k: usize,
    pub packed: *const u8,  // n * k/2, low nibble = even column
    pub scale: *const u16,  // n * k/256 (fp16)
    pub offset: *const u16, // n * k/256 (fp16)
}
unsafe impl Send for Q4 {}
unsafe impl Sync for Q4 {}

impl Q4 {
    pub fn bytes(&self) -> usize {
        self.n * self.k / 2 + self.n * (self.k / GS) * 4
    }
    /// Dequantize row `r` (used for embedding lookup).
    pub fn row_f32(&self, r: usize, out: &mut [f32]) {
        let t = f16_table();
        let g = self.k / GS;
        unsafe {
            let p = self.packed.add(r * self.k / 2);
            for gi in 0..g {
                let s = t.get(*self.scale.add(r * g + gi));
                let o = t.get(*self.offset.add(r * g + gi));
                for j in 0..GS / 2 {
                    let b = *p.add(gi * GS / 2 + j);
                    out[gi * GS + 2 * j] = ((b & 15) as f32 + o) * s;
                    out[gi * GS + 2 * j + 1] = ((b >> 4) as f32 + o) * s;
                }
            }
        }
    }
}

/// Activations quantized per token, laid out for the kernel: each 32-column
/// block is stored as [16 even columns][16 odd columns] to match nibble order.
pub struct QAct {
    pub t: usize,
    pub k: usize,
    pub xq: Vec<i8>,
    pub xs: Vec<f32>,
    pub gsum: Vec<i32>, // t * k/256
    /// token-pair layout for SMMLA (i8mm): for pair p, block b of 32 columns:
    /// [zip1(e0,e1) | zip2(e0,e1) | zip1(o0,o1) | zip2(o0,o1)] (64 bytes)
    pub xq2: Vec<i8>,
    /// per token pair and group: [gsum t0, gsum t1, gsum t0, gsum t1] as f32
    pub gsum2: Vec<f32>,
}

/// Borrowed activation view for one matmul call: a whole QAct or a token
/// slice of it (long passes are tiled so activations stay in cache).
#[derive(Clone, Copy)]
pub struct QActView<'a> {
    pub t: usize,
    pub k: usize,
    pub xq: &'a [i8],
    pub xs: &'a [f32],
    pub gsum: &'a [i32],
    pub xq2: &'a [i8],
    pub gsum2: &'a [f32],
}

/// One token row: scale, int8 codes (32-column blocked) and group sums.
fn quant_row(row: &[f32], q: &mut [i8], gsum: &mut [i32]) -> f32 {
    let k = row.len();
    let amax = row.iter().fold(0f32, |m, v| m.max(v.abs()));
    let s = fp16_round((amax / 127.0).max(2f32.powi(-24)));
    for b in 0..k / 32 {
        for j in 0..16 {
            let e = (row[b * 32 + 2 * j] / s)
                .round_ties_even()
                .clamp(-127.0, 127.0) as i8;
            let o = (row[b * 32 + 2 * j + 1] / s)
                .round_ties_even()
                .clamp(-127.0, 127.0) as i8;
            q[b * 32 + j] = e;
            q[b * 32 + 16 + j] = o;
        }
    }
    for g in 0..k / GS {
        gsum[g] = q[g * GS..(g + 1) * GS].iter().map(|&v| v as i32).sum();
    }
    s
}

impl QAct {
    pub fn new() -> QAct {
        QAct {
            t: 0,
            k: 0,
            xq: Vec::new(),
            xs: Vec::new(),
            gsum: Vec::new(),
            xq2: Vec::new(),
            gsum2: Vec::new(),
        }
    }
    fn alloc(&mut self, t: usize, k: usize) {
        self.t = t;
        self.k = k;
        self.xq.resize(t * k, 0);
        self.xs.resize(t, 0.0);
        self.gsum.resize(t * (k / GS), 0);
    }
    /// Quantize `x` ([t][k], row-major) with the spec's formula:
    /// scale = fp16(max(amax/127, 2^-24)); q = rtne(x/scale).clamp(-127,127)
    pub fn quantize(&mut self, x: &[f32], t: usize, k: usize) {
        assert_eq!(x.len(), t * k);
        assert!(k % GS == 0);
        self.alloc(t, k);
        let g = k / GS;
        for ti in 0..t {
            let s = quant_row(
                &x[ti * k..(ti + 1) * k],
                &mut self.xq[ti * k..(ti + 1) * k],
                &mut self.gsum[ti * g..(ti + 1) * g],
            );
            self.xs[ti] = s;
        }
        self.finish_pairs();
    }
    /// `quantize` split across the thread pool (wide prefill / drafter batches).
    pub fn quantize_pooled(&mut self, pool: &Pool, x: &[f32], t: usize, k: usize) {
        if t < 8 {
            return self.quantize(x, t, k);
        }
        assert_eq!(x.len(), t * k);
        assert!(k % GS == 0);
        self.alloc(t, k);
        let g = k / GS;
        let xa = x.as_ptr() as usize;
        let qa = self.xq.as_mut_ptr() as usize;
        let sa = self.xs.as_mut_ptr() as usize;
        let ga = self.gsum.as_mut_ptr() as usize;
        pool.run(t, move |ti| unsafe {
            let row = std::slice::from_raw_parts((xa as *const f32).add(ti * k), k);
            let q = std::slice::from_raw_parts_mut((qa as *mut i8).add(ti * k), k);
            let gs = std::slice::from_raw_parts_mut((ga as *mut i32).add(ti * g), g);
            *(sa as *mut f32).add(ti) = quant_row(row, q, gs);
        });
        self.finish_pairs();
    }
    fn finish_pairs(&mut self) {
        let (t, k) = (self.t, self.k);
        if t < 2 {
            return;
        }
        let pairs = t.div_ceil(2);
        let groups = k / GS;
        self.gsum2.resize(pairs * groups * 4, 0.0);
        for p in 0..pairs {
            for g in 0..groups {
                let g0 = self.gsum[2 * p * groups + g] as f32;
                let g1 = if 2 * p + 1 < t {
                    self.gsum[(2 * p + 1) * groups + g] as f32
                } else {
                    0.0
                };
                self.gsum2[(p * groups + g) * 4..(p * groups + g) * 4 + 4]
                    .copy_from_slice(&[g0, g1, g0, g1]);
            }
        }
        self.xq2.resize(pairs * k * 2, 0);
        for p in 0..pairs {
            let t0 = 2 * p;
            let t1 = 2 * p + 1;
            for b in 0..k / 32 {
                let dst = &mut self.xq2[p * k * 2 + b * 64..p * k * 2 + b * 64 + 64];
                for half in 0..2 {
                    // half 0 = evens (16), half 1 = odds (16)
                    for part in 0..2 {
                        // part 0 = first 8, part 1 = last 8
                        for j in 0..8 {
                            let src = b * 32 + half * 16 + part * 8 + j;
                            let v0 = self.xq[t0 * k + src];
                            let v1 = if t1 < t { self.xq[t1 * k + src] } else { 0 };
                            let o = half * 32 + part * 16;
                            dst[o + j] = v0;
                            dst[o + 8 + j] = v1;
                        }
                    }
                }
            }
        }
    }
    pub fn view(&self) -> QActView<'_> {
        QActView {
            t: self.t,
            k: self.k,
            xq: &self.xq,
            xs: &self.xs,
            gsum: &self.gsum,
            xq2: &self.xq2,
            gsum2: &self.gsum2,
        }
    }
}

impl<'a> QActView<'a> {
    /// Tokens [tok0, tok0+t) of this view; tok0 must be even.
    pub fn sub(&self, tok0: usize, t: usize) -> QActView<'a> {
        let g = self.k / GS;
        let p0 = tok0 / 2;
        let pairs = t.div_ceil(2);
        QActView {
            t,
            k: self.k,
            xq: &self.xq[tok0 * self.k..(tok0 + t) * self.k],
            xs: &self.xs[tok0..tok0 + t],
            gsum: &self.gsum[tok0 * g..(tok0 + t) * g],
            xq2: &self.xq2[p0 * self.k * 2..(p0 + pairs) * self.k * 2],
            gsum2: &self.gsum2[p0 * g * 4..(p0 + pairs) * g * 4],
        }
    }
}

pub const MAX_T: usize = 256;

/// Long passes run in 16-token tiles: the activation layout then stays in L2
/// cache instead of being re-read from memory for every weight row.
const TILE_T: usize = 16;

/// y[t][n] = W · x[t]   (out is [t][n], overwritten)
pub fn matmul(pool: &Pool, w: &Q4, a: &QAct, out: &mut [f32]) {
    matmul_view(pool, w, &a.view(), out)
}

/// Matmuls where `npu::split` handed back rows for the NPU but
/// `npu::Pending::finish()` then returned false, so those tail rows were
/// recomputed on the CPU. This is a defensive guard only: `split` runs
/// `QnnGraph_execute` synchronously and holds the NPU state lock until
/// `finish`, so in normal operation `finish` returns true. A failed
/// `QnnGraph_execute` is different: `npu::split` returns None, no launch is
/// counted, and the normal CPU/GPU path computes all rows. The NPU is opt-in
/// (the caller enables it after the CPU-vs-NPU check); this counter lets
/// diagnostics tell a real NPU result from a quiet CPU fallback.
static NPU_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Number of matmuls whose NPU tail rows were recomputed on the CPU because
/// `npu::Pending::finish()` returned false (defensive guard; not expected to
/// trigger).
pub fn npu_fallbacks() -> u64 {
    NPU_FALLBACKS.load(Ordering::Relaxed)
}

/// Compute rows `[r0, r1)` of `out` on the CPU thread pool. Used for the CPU
/// share of a matmul (rows before the accelerator range) and to recompute NPU
/// tail rows if `finish()` returns false. For the GPU path the GPU job is still
/// running on rows `[r0, w.n)` while these rows are computed. For the NPU path
/// `QnnGraph_execute` has already finished (it is synchronous) and
/// `Pending::finish` writes rows `[r0, w.n)` after these rows are computed.
fn run_cpu_rows(
    pool: &Pool,
    w: &Q4,
    a: &QActView,
    r0: usize,
    r1: usize,
    out: *mut f32,
    rows_per_task: usize,
) {
    debug_assert!(r0 <= r1 && r1 <= w.n);
    let tasks = (r1 - r0).div_ceil(rows_per_task);
    let outp = SendPtr(out);
    pool.run(tasks, |task| {
        let s = r0 + task * rows_per_task;
        let e = (s + rows_per_task).min(r1);
        let o = outp;
        unsafe { kernel_rows(w, a, s, e, o.0) }
    });
}

fn matmul_view(pool: &Pool, w: &Q4, a: &QActView, out: &mut [f32]) {
    assert_eq!(a.k, w.k, "k mismatch");
    assert!(a.t <= MAX_T);
    assert_eq!(out.len(), a.t * w.n);
    if a.t > TILE_T {
        let mut tok0 = 0;
        while tok0 < a.t {
            let t = TILE_T.min(a.t - tok0);
            matmul_view(
                pool,
                w,
                &a.sub(tok0, t),
                &mut out[tok0 * w.n..(tok0 + t) * w.n],
            );
            tok0 += t;
        }
        return;
    }
    let rows_per_task = if a.t == 1 { 32 } else { 16 };
    // The Hexagon NPU (if enabled) takes the tail rows [r0, n); otherwise the
    // Adreno GPU may, and the big cores do the rest. The NPU and GPU never
    // take the same matmul: if npu::split returned a job, gpu::split is not
    // called.
    let npu = crate::npu::split(w, a);
    let gpu = if npu.is_some() {
        None
    } else {
        crate::gpu::split(w, a)
    };
    let n_cpu = npu
        .as_ref()
        .map(|(r0, _)| *r0)
        .or_else(|| gpu.as_ref().map(|g| g.0))
        .unwrap_or(w.n);
    run_cpu_rows(pool, w, a, 0, n_cpu, out.as_mut_ptr(), rows_per_task);
    match npu {
        Some((r0, job)) => {
            // npu::split already ran the synchronous QnnGraph_execute and
            // returned before the CPU rows above: the NPU rows and the CPU
            // rows run one after the other, not in parallel. `finish` only
            // adds the exact correction to the NPU partial sums and writes
            // rows [r0, n) of `out`. Its false return is a defensive guard
            // only (split holds the NPU state lock until finish); if it
            // happens, those rows are recomputed on the CPU and counted in
            // NPU_FALLBACKS.
            if !job.finish(out) {
                NPU_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                run_cpu_rows(pool, w, a, r0, w.n, out.as_mut_ptr(), rows_per_task);
            }
        }
        None => {
            if let Some((_, finish)) = gpu {
                finish(out);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

#[cfg(target_arch = "aarch64")]
fn use_i8mm() -> bool {
    static U: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *U.get_or_init(|| {
        if std::env::var_os("GLINT_NO_I8MM").is_some() {
            return false;
        }
        std::arch::is_aarch64_feature_detected!("i8mm")
    })
}

unsafe fn kernel_rows(w: &Q4, a: &QActView, r0: usize, r1: usize, out: *mut f32) {
    let tab = f16_table();
    let g = w.k / GS;
    let t = a.t;
    let mut acc = [0f32; MAX_T];
    #[cfg(target_arch = "aarch64")]
    let mut start = r0;
    #[cfg(not(target_arch = "aarch64"))]
    let start = r0;
    #[cfg(target_arch = "aarch64")]
    if t >= 2 && use_i8mm() {
        use std::arch::aarch64::*;
        let pairs = t.div_ceil(2);
        let mut acc4 = [vdupq_n_f32(0.0); MAX_T / 2];
        let mut r = r0;
        while r + 1 < r1 {
            for v in acc4[..pairs].iter_mut() {
                *v = vdupq_n_f32(0.0);
            }
            let c0 = w.packed.add(r * w.k / 2);
            let c1 = w.packed.add((r + 1) * w.k / 2);
            for gi in 0..g {
                let s0 = tab.get(*w.scale.add(r * g + gi));
                let o0 = tab.get(*w.offset.add(r * g + gi));
                let s1 = tab.get(*w.scale.add((r + 1) * g + gi));
                let o1 = tab.get(*w.offset.add((r + 1) * g + gi));
                let sv = [s0, s0, s1, s1];
                let ov = [o0, o0, o1, o1];
                group_mmla(
                    c0.add(gi * GS / 2),
                    c1.add(gi * GS / 2),
                    a,
                    gi,
                    vld1q_f32(sv.as_ptr()),
                    vld1q_f32(ov.as_ptr()),
                    &mut acc4[..pairs],
                );
            }
            for p in 0..pairs {
                let v = acc4[p];
                let (t0, t1) = (2 * p, 2 * p + 1);
                *out.add(t0 * w.n + r) = vgetq_lane_f32::<0>(v) * a.xs[t0];
                *out.add(t0 * w.n + r + 1) = vgetq_lane_f32::<2>(v) * a.xs[t0];
                if t1 < t {
                    *out.add(t1 * w.n + r) = vgetq_lane_f32::<1>(v) * a.xs[t1];
                    *out.add(t1 * w.n + r + 1) = vgetq_lane_f32::<3>(v) * a.xs[t1];
                }
            }
            r += 2;
        }
        start = r;
    }
    for r in start..r1 {
        for v in acc[..t].iter_mut() {
            *v = 0.0;
        }
        let codes = w.packed.add(r * w.k / 2);
        for gi in 0..g {
            let s = tab.get(*w.scale.add(r * g + gi));
            let o = tab.get(*w.offset.add(r * g + gi));
            let cg = codes.add(gi * GS / 2);
            group_dot(cg, a, gi, s, o, &mut acc[..t]);
        }
        for ti in 0..t {
            *out.add(ti * w.n + r) = acc[ti] * a.xs[ti];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn group_dot(cg: *const u8, a: &QActView, gi: usize, s: f32, o: f32, acc: &mut [f32]) {
    use std::arch::aarch64::*;
    let mask = vdupq_n_u8(15);
    // 128 bytes of codes = 256 weights = 8 blocks of 32
    let mut lo = [vdupq_n_s8(0); 8];
    let mut hi = [vdupq_n_s8(0); 8];
    for b in 0..8 {
        let v = vld1q_u8(cg.add(b * 16));
        lo[b] = vreinterpretq_s8_u8(vandq_u8(v, mask));
        hi[b] = vreinterpretq_s8_u8(vshrq_n_u8::<4>(v));
    }
    let k = a.k;
    let gcount = k / GS;
    for ti in 0..acc.len() {
        let x = a.xq.as_ptr().add(ti * k + gi * GS);
        // four independent chunks keep the SDOT pipeline busy
        let mut s0 = vdupq_n_s32(0);
        let mut s1 = vdupq_n_s32(0);
        let mut s2 = vdupq_n_s32(0);
        let mut s3 = vdupq_n_s32(0);
        for b in (0..8).step_by(2) {
            let xe0 = vld1q_s8(x.add(b * 32));
            let xo0 = vld1q_s8(x.add(b * 32 + 16));
            let xe1 = vld1q_s8(x.add((b + 1) * 32));
            let xo1 = vld1q_s8(x.add((b + 1) * 32 + 16));
            s0 = sdot(s0, lo[b], xe0);
            s1 = sdot(s1, hi[b], xo0);
            s2 = sdot(s2, lo[b + 1], xe1);
            s3 = sdot(s3, hi[b + 1], xo1);
        }
        let isum = vaddvq_s32(vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3)));
        let gs = *a.gsum.get_unchecked(ti * gcount + gi);
        acc[ti] += s * (isum as f32 + o * gs as f32);
    }
}

/// Two weight rows x all token pairs with SMMLA (2x8 · 8x2 int8 -> 2x2 int32).
/// acc4[p] lanes = [row0·tok0, row0·tok1, row1·tok0, row1·tok1].
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn group_mmla(
    c0: *const u8,
    c1: *const u8,
    a: &QActView,
    gi: usize,
    sv: std::arch::aarch64::float32x4_t,
    ov: std::arch::aarch64::float32x4_t,
    acc4: &mut [std::arch::aarch64::float32x4_t],
) {
    use std::arch::aarch64::*;
    let mask = vdupq_n_u8(15);
    let k = a.k;
    let groups = k / GS;
    let mut wv = [vdupq_n_s8(0); 32];
    for b in 0..8 {
        let v0 = vld1q_u8(c0.add(b * 16));
        let v1 = vld1q_u8(c1.add(b * 16));
        let l0 = vreinterpretq_s64_u8(vandq_u8(v0, mask));
        let l1 = vreinterpretq_s64_u8(vandq_u8(v1, mask));
        let h0 = vreinterpretq_s64_u8(vshrq_n_u8::<4>(v0));
        let h1 = vreinterpretq_s64_u8(vshrq_n_u8::<4>(v1));
        wv[b * 4] = vreinterpretq_s8_s64(vzip1q_s64(l0, l1));
        wv[b * 4 + 1] = vreinterpretq_s8_s64(vzip2q_s64(l0, l1));
        wv[b * 4 + 2] = vreinterpretq_s8_s64(vzip1q_s64(h0, h1));
        wv[b * 4 + 3] = vreinterpretq_s8_s64(vzip2q_s64(h0, h1));
    }
    for (p, acc) in acc4.iter_mut().enumerate() {
        let x = a.xq2.as_ptr().add(p * k * 2 + gi * GS * 2);
        // four independent SMMLA chains hide the instruction latency
        let mut s0 = vdupq_n_s32(0);
        let mut s1 = vdupq_n_s32(0);
        let mut s2 = vdupq_n_s32(0);
        let mut s3 = vdupq_n_s32(0);
        for b in 0..8 {
            let xb = x.add(b * 64);
            s0 = smmla(s0, wv[b * 4], vld1q_s8(xb));
            s1 = smmla(s1, wv[b * 4 + 1], vld1q_s8(xb.add(16)));
            s2 = smmla(s2, wv[b * 4 + 2], vld1q_s8(xb.add(32)));
            s3 = smmla(s3, wv[b * 4 + 3], vld1q_s8(xb.add(48)));
        }
        let r = vcvtq_f32_s32(vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3)));
        let gs = vld1q_f32(a.gsum2.as_ptr().add((p * groups + gi) * 4));
        // acc += s * (isum + off * gsum)
        *acc = vfmaq_f32(*acc, sv, vfmaq_f32(r, ov, gs));
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn smmla(
    mut acc: std::arch::aarch64::int32x4_t,
    a: std::arch::aarch64::int8x16_t,
    b: std::arch::aarch64::int8x16_t,
) -> std::arch::aarch64::int32x4_t {
    std::arch::asm!(
        "smmla {0:v}.4s, {1:v}.16b, {2:v}.16b",
        inout(vreg) acc, in(vreg) a, in(vreg) b,
        options(pure, nomem, nostack)
    );
    acc
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sdot(
    mut acc: std::arch::aarch64::int32x4_t,
    a: std::arch::aarch64::int8x16_t,
    b: std::arch::aarch64::int8x16_t,
) -> std::arch::aarch64::int32x4_t {
    std::arch::asm!(
        "sdot {0:v}.4s, {1:v}.16b, {2:v}.16b",
        inout(vreg) acc, in(vreg) a, in(vreg) b,
        options(pure, nomem, nostack)
    );
    acc
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
unsafe fn group_dot(cg: *const u8, a: &QActView, gi: usize, s: f32, o: f32, acc: &mut [f32]) {
    let k = a.k;
    let gcount = k / GS;
    for ti in 0..acc.len() {
        let x = &a.xq[ti * k + gi * GS..ti * k + (gi + 1) * GS];
        let mut isum = 0i32;
        for b in 0..8 {
            for j in 0..16 {
                let c = *cg.add(b * 16 + j);
                isum += (c & 15) as i32 * x[b * 32 + j] as i32;
                isum += (c >> 4) as i32 * x[b * 32 + 16 + j] as i32;
            }
        }
        acc[ti] += s * (isum as f32 + o * a.gsum[ti * gcount + gi] as f32);
    }
}

/// Reference (slow) path: dequantize then float dot with the fake-quantized activation.
pub fn matmul_reference(w: &Q4, x: &[f32], t: usize) -> Vec<f32> {
    let mut a = QAct::new();
    a.quantize(x, t, w.k);
    let mut out = vec![0f32; t * w.n];
    let mut row = vec![0f32; w.k];
    for r in 0..w.n {
        w.row_f32(r, &mut row);
        for ti in 0..t {
            let mut s = 0f64;
            for c in 0..w.k {
                let b = c / 32;
                let j = c % 32;
                let idx = if j % 2 == 0 {
                    b * 32 + j / 2
                } else {
                    b * 32 + 16 + j / 2
                };
                s += row[c] as f64 * (a.xq[ti * w.k + idx] as f64 * a.xs[ti] as f64);
            }
            out[ti * w.n + r] = s as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::num::f32_to_f16;
    #[test]
    fn kernel_matches_reference() {
        for &(n, k, t) in &[
            (37usize, 512usize, 3usize),
            (36, 768, 2),
            (35, 256, 1),
            (40, 512, 5),
            (33, 256, 16),
            (37, 512, 37),
            (34, 768, 33),
        ] {
            let mut seed = 12345u64;
            let mut rnd = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            let packed: Vec<u8> = (0..n * k / 2).map(|_| rnd() as u8).collect();
            let scale: Vec<u16> = (0..n * k / GS)
                .map(|_| f32_to_f16(0.001 + (rnd() % 100) as f32 * 1e-4))
                .collect();
            let offset: Vec<u16> = (0..n * k / GS)
                .map(|_| f32_to_f16(-7.5 + (rnd() % 100) as f32 * 0.01))
                .collect();
            let w = Q4 {
                n,
                k,
                packed: packed.as_ptr(),
                scale: scale.as_ptr(),
                offset: offset.as_ptr(),
            };
            let x: Vec<f32> = (0..t * k)
                .map(|_| ((rnd() % 2001) as f32 - 1000.0) / 300.0)
                .collect();
            let reference = matmul_reference(&w, &x, t);
            let pool = Pool::new(3);
            let mut a = QAct::new();
            a.quantize(&x, t, k);
            let mut out = vec![0f32; t * n];
            matmul(&pool, &w, &a, &mut out);
            for i in 0..t * n {
                let d = (out[i] - reference[i]).abs();
                assert!(
                    d <= 1e-4 * reference[i].abs().max(1.0),
                    "n={n} t={t} i={i} {} vs {}",
                    out[i],
                    reference[i]
                );
            }
        }
    }

    /// The defensive NPU fallback (`Pending::finish` returning false) and the
    /// normal CPU-share path both use `run_cpu_rows`. Check that it writes
    /// exactly rows [r0, n) and leaves the rows owned by the accelerator
    /// untouched.
    #[test]
    fn cpu_row_fallback_writes_only_the_tail_rows() {
        let (n, k, t) = (70usize, 256usize, 2usize);
        let mut seed = 0x5EED_1234u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let packed: Vec<u8> = (0..n * k / 2).map(|_| rnd() as u8).collect();
        let scale: Vec<u16> = (0..n * k / GS)
            .map(|_| f32_to_f16(0.001 + (rnd() % 100) as f32 * 1e-4))
            .collect();
        let offset: Vec<u16> = (0..n * k / GS)
            .map(|_| f32_to_f16(-7.5 + (rnd() % 100) as f32 * 0.01))
            .collect();
        let w = Q4 {
            n,
            k,
            packed: packed.as_ptr(),
            scale: scale.as_ptr(),
            offset: offset.as_ptr(),
        };
        let x: Vec<f32> = (0..t * k)
            .map(|_| ((rnd() % 2001) as f32 - 1000.0) / 300.0)
            .collect();
        let reference = matmul_reference(&w, &x, t);
        let pool = Pool::new(3);
        let mut a = QAct::new();
        a.quantize(&x, t, k);
        let r0 = 64usize;
        let mut out = vec![f32::NAN; t * n];
        run_cpu_rows(&pool, &w, &a.view(), r0, n, out.as_mut_ptr(), 16);
        for ti in 0..t {
            for r in 0..n {
                let got = out[ti * n + r];
                if r < r0 {
                    assert!(
                        got.is_nan(),
                        "fallback overwrote row {r} ti={ti} outside [{r0}, {n})"
                    );
                } else {
                    let want = reference[ti * n + r];
                    let d = (got - want).abs();
                    assert!(
                        d <= 1e-4 * want.abs().max(1.0),
                        "fallback n={n} t={t} ti={ti} r={r}: {got} vs {want}"
                    );
                }
            }
        }
    }
}
