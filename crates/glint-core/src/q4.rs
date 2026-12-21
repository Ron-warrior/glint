//! INT4(gs=256, fp16 scale + fractional fp16 offset) x INT8(per-token) linear
//! layers, exactly as Muse Glimmer was quantization-aware trained:
//!
//!   W[n,k] = (q[n,k] + off[n,g]) * s[n,g]          (bit-exact trained weight)
//!   x[t,k] = xq[t,k] * xs[t]                        (dynamic per-token INT8)
//!   y[t,n] = xs[t] * sum_g s[n,g] * ( sum_k q*xq  +  off[n,g] * sum_k xq )
//!
//! The inner sum is pure integer math (SDOT on ARMv8.2+), so the only rounding
//! is fp32 accumulation — strictly finer than the bf16 reference.

use crate::num::{f16_table, fp16_round};
use crate::pool::Pool;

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
}

impl QAct {
    pub fn new() -> QAct {
        QAct { t: 0, k: 0, xq: Vec::new(), xs: Vec::new(), gsum: Vec::new() }
    }
    /// Quantize `x` ([t][k], row-major) with the spec's formula:
    /// scale = fp16(max(amax/127, 2^-24)); q = rtne(x/scale).clamp(-127,127)
    pub fn quantize(&mut self, x: &[f32], t: usize, k: usize) {
        assert_eq!(x.len(), t * k);
        assert!(k % GS == 0);
        self.t = t;
        self.k = k;
        self.xq.resize(t * k, 0);
        self.xs.resize(t, 0.0);
        self.gsum.resize(t * (k / GS), 0);
        let min = 2f32.powi(-24);
        for ti in 0..t {
            let row = &x[ti * k..(ti + 1) * k];
            let amax = row.iter().fold(0f32, |m, v| m.max(v.abs()));
            let s = fp16_round((amax / 127.0).max(min));
            self.xs[ti] = s;
            let q = &mut self.xq[ti * k..(ti + 1) * k];
            for b in 0..k / 32 {
                for j in 0..16 {
                    let e = (row[b * 32 + 2 * j] / s).round_ties_even().clamp(-127.0, 127.0) as i8;
                    let o = (row[b * 32 + 2 * j + 1] / s).round_ties_even().clamp(-127.0, 127.0) as i8;
                    q[b * 32 + j] = e;
                    q[b * 32 + 16 + j] = o;
                }
            }
            for g in 0..k / GS {
                self.gsum[ti * (k / GS) + g] = q[g * GS..(g + 1) * GS].iter().map(|&v| v as i32).sum();
            }
        }
    }
}

pub const MAX_T: usize = 256;

/// y[t][n] = W · x[t]   (out is [t][n], overwritten)
pub fn matmul(pool: &Pool, w: &Q4, a: &QAct, out: &mut [f32]) {
    assert_eq!(a.k, w.k, "k mismatch");
    assert!(a.t <= MAX_T);
    assert_eq!(out.len(), a.t * w.n);
    let rows_per_task = if a.t == 1 { 32 } else { 16 };
    let tasks = w.n.div_ceil(rows_per_task);
    let outp = SendPtr(out.as_mut_ptr());
    pool.run(tasks, |task| {
        let r0 = task * rows_per_task;
        let r1 = (r0 + rows_per_task).min(w.n);
        let o = outp;
        unsafe { kernel_rows(w, a, r0, r1, o.0) };
    });
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

unsafe fn kernel_rows(w: &Q4, a: &QAct, r0: usize, r1: usize, out: *mut f32) {
    let tab = f16_table();
    let g = w.k / GS;
    let t = a.t;
    let mut acc = [0f32; MAX_T];
    for r in r0..r1 {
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
unsafe fn group_dot(cg: *const u8, a: &QAct, gi: usize, s: f32, o: f32, acc: &mut [f32]) {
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
        let mut s0 = vdupq_n_s32(0);
        let mut s1 = vdupq_n_s32(0);
        for b in 0..8 {
            let xe = vld1q_s8(x.add(b * 32));
            let xo = vld1q_s8(x.add(b * 32 + 16));
            s0 = sdot(s0, lo[b], xe);
            s1 = sdot(s1, hi[b], xo);
        }
        let isum = vaddvq_s32(vaddq_s32(s0, s1));
        let gs = *a.gsum.get_unchecked(ti * gcount + gi);
        acc[ti] += s * (isum as f32 + o * gs as f32);
    }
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
unsafe fn group_dot(cg: *const u8, a: &QAct, gi: usize, s: f32, o: f32, acc: &mut [f32]) {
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
                let idx = if j % 2 == 0 { b * 32 + j / 2 } else { b * 32 + 16 + j / 2 };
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
        let (n, k, t) = (37, 512, 3);
        let mut seed = 12345u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let packed: Vec<u8> = (0..n * k / 2).map(|_| rnd() as u8).collect();
        let scale: Vec<u16> = (0..n * k / GS).map(|_| f32_to_f16(0.001 + (rnd() % 100) as f32 * 1e-4)).collect();
        let offset: Vec<u16> = (0..n * k / GS).map(|_| f32_to_f16(-7.5 + (rnd() % 100) as f32 * 0.01)).collect();
        let w = Q4 { n, k, packed: packed.as_ptr(), scale: scale.as_ptr(), offset: offset.as_ptr() };
        let x: Vec<f32> = (0..t * k).map(|_| ((rnd() % 2001) as f32 - 1000.0) / 300.0).collect();
        let reference = matmul_reference(&w, &x, t);
        let pool = Pool::new(3);
        let mut a = QAct::new();
        a.quantize(&x, t, k);
        let mut out = vec![0f32; t * n];
        matmul(&pool, &w, &a, &mut out);
        for i in 0..t * n {
            let d = (out[i] - reference[i]).abs();
            assert!(d <= 1e-4 * reference[i].abs().max(1.0), "i={i} {} vs {}", out[i], reference[i]);
        }
    }
}
