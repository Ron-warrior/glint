//! Muse Glimmer 1.5 text decoder, written from the reference definition:
//!
//!  x = rmsnorm(embed[tok])                                   (weight-less)
//!  per layer (52):  3 x sliding-window(2048)+RoPE : 1 x global NoPE
//!    h  = crms(x, in);  q,k,v,g = W·int8(h)
//!    q  = rms(q)*3.87;  k = rms(k);  rope (SWA only);  GQA 32q / 2kv, scale 1/sqrt(128)
//!    a  = attn * sigmoid(g);  x += crms(Wo·int8(a), post_attn)        (eps 1e-8)
//!    h  = crms(x, pre_ff);  x += crms(Wd·int8(silu(Wg·h) * Wu·h), post_ff)
//!  logits = 20*tanh( (lm_head·int8(rms(x)*w)) * 0.196 / 20 )
//!
//!  crms = centred RMSNorm  x*rsqrt(ms+eps)*(1+w)
//!  KV: SWA layers bf16 ring; global layers fractional-Q4 gs32 (as trained).

use crate::config::Config;
use crate::num::{bf16_to_f32, f16_table, f32_to_bf16, f32_to_f16, fp16_round};
use crate::pool::Pool;
use crate::q4::{matmul, QAct, MAX_T};
use crate::store::{LayerW, Store};

// ---------------------------------------------------------------- KV cache

pub struct SwaCache {
    cap: usize,
    k: Vec<u16>, // [cap][kvh][hd] bf16
    v: Vec<u16>,
}

/// 4-bit fractional KV entry for one (token, kv_head): hd/32 groups.
pub struct GlobalCache {
    hd: usize,
    kvh: usize,
    k: Vec<u8>, // per (tok, head): hd/2 code bytes
    v: Vec<u8>,
    ks: Vec<u16>, // per (tok, head, group): scale, offset pairs
    vs: Vec<u16>,
}

pub enum LayerCache {
    Swa(SwaCache),
    Global(GlobalCache),
}

pub struct KvCache {
    pub len: usize,
    /// highest position count written since the cache was last consistent;
    /// used to know whether the sliding-window ring still holds what a rewind needs
    pub hi: usize,
    pub layers: Vec<LayerCache>,
    pub max_ctx: usize,
}

impl KvCache {
    pub fn new(c: &Config, max_ctx: usize) -> KvCache {
        let kvd = c.kv_heads * c.head_dim;
        let layers = (0..c.layers)
            .map(|l| {
                if c.sliding[l] {
                    let cap = c.sliding_window + MAX_T;
                    LayerCache::Swa(SwaCache { cap, k: vec![0; cap * kvd], v: vec![0; cap * kvd] })
                } else {
                    LayerCache::Global(GlobalCache {
                        hd: c.head_dim,
                        kvh: c.kv_heads,
                        k: Vec::new(),
                        v: Vec::new(),
                        ks: Vec::new(),
                        vs: Vec::new(),
                    })
                }
            })
            .collect();
        KvCache { len: 0, hi: 0, layers, max_ctx }
    }
    /// Whether rewinding to `len` keeps every sliding-window entry it needs.
    pub fn can_rewind_to(&self, len: usize) -> bool {
        len >= self.len || self.hi.saturating_sub(len) <= MAX_T
    }
    pub fn clear(&mut self) {
        self.truncate(0);
        self.hi = 0;
    }
    /// Drop everything at positions >= len (speculative rollback / edits).
    pub fn truncate(&mut self, len: usize) {
        if len >= self.len {
            return;
        }
        self.len = len;
        for l in &mut self.layers {
            if let LayerCache::Global(g) = l {
                let per = g.kvh * g.hd / 2;
                let pg = g.kvh * (g.hd / 32) * 2;
                g.k.truncate(len * per);
                g.v.truncate(len * per);
                g.ks.truncate(len * pg);
                g.vs.truncate(len * pg);
            }
        }
        // SWA ring: positions beyond len are simply ignored / overwritten.
    }
    /// Serialise only the filled part of the cache (a parked chat on disk).
    pub fn save(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        fn u16s(w: &mut dyn std::io::Write, v: &[u16]) -> std::io::Result<()> {
            w.write_all(&(v.len() as u64).to_le_bytes())?;
            w.write_all(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) })
        }
        fn u8s(w: &mut dyn std::io::Write, v: &[u8]) -> std::io::Result<()> {
            w.write_all(&(v.len() as u64).to_le_bytes())?;
            w.write_all(v)
        }
        let len = self.len;
        w.write_all(&(len as u64).to_le_bytes())?;
        w.write_all(&(self.hi.max(len) as u64).to_le_bytes())?;
        for l in &self.layers {
            match l {
                LayerCache::Swa(s) => {
                    let stride = s.k.len() / s.cap;
                    let slots = if self.hi.max(len) <= s.cap { len } else { s.cap };
                    u16s(w, &s.k[..slots * stride])?;
                    u16s(w, &s.v[..slots * stride])?;
                }
                LayerCache::Global(g) => {
                    let st = g.k.len() / self.max_ctx;
                    let ss = g.ks.len() / self.max_ctx;
                    u8s(w, &g.k[..len * st])?;
                    u8s(w, &g.v[..len * st])?;
                    u16s(w, &g.ks[..len * ss])?;
                    u16s(w, &g.vs[..len * ss])?;
                }
            }
        }
        Ok(())
    }
    pub fn load(&mut self, r: &mut impl std::io::Read) -> std::io::Result<()> {
        fn n(r: &mut dyn std::io::Read) -> std::io::Result<usize> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b) as usize)
        }
        fn u16s(r: &mut dyn std::io::Read, v: &mut [u16]) -> std::io::Result<()> {
            let len = n(r)?;
            if len > v.len() {
                return Err(std::io::Error::other("session larger than cache"));
            }
            r.read_exact(unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, len * 2) })
        }
        fn u8s(r: &mut dyn std::io::Read, v: &mut [u8]) -> std::io::Result<()> {
            let len = n(r)?;
            if len > v.len() {
                return Err(std::io::Error::other("session larger than cache"));
            }
            r.read_exact(&mut v[..len])
        }
        let len = n(r)?;
        let hi = n(r)?;
        if len > self.max_ctx {
            return Err(std::io::Error::other("session longer than context"));
        }
        for l in &mut self.layers {
            match l {
                LayerCache::Swa(s) => {
                    u16s(r, &mut s.k)?;
                    u16s(r, &mut s.v)?;
                }
                LayerCache::Global(g) => {
                    u8s(r, &mut g.k)?;
                    u8s(r, &mut g.v)?;
                    u16s(r, &mut g.ks)?;
                    u16s(r, &mut g.vs)?;
                }
            }
        }
        self.len = len;
        self.hi = hi;
        Ok(())
    }
    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match l {
                LayerCache::Swa(s) => (s.k.len() + s.v.len()) * 2,
                LayerCache::Global(g) => g.k.len() + g.v.len() + (g.ks.len() + g.vs.len()) * 2,
            })
            .sum()
    }
}

/// spec: span=hi-lo (or |hi|); scale=fp16(max(span/15,2^-24)); off=fp16(lo/scale);
/// q=rtne(x/scale-off).clamp(0,15); x' = (q+off)*scale
fn quant_q4_group(x: &[f32], codes: &mut [u8], so: &mut [u16]) {
    let lo = x.iter().cloned().fold(f32::INFINITY, f32::min);
    let hi = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let span = if hi - lo > 0.0 { hi - lo } else { hi.abs() };
    let scale = fp16_round((span / 15.0).max(2f32.powi(-24)));
    let off = fp16_round(lo / scale);
    for j in 0..x.len() / 2 {
        let a = (x[2 * j] / scale - off).round_ties_even().clamp(0.0, 15.0) as u8;
        let b = (x[2 * j + 1] / scale - off).round_ties_even().clamp(0.0, 15.0) as u8;
        codes[j] = a | (b << 4);
    }
    so[0] = f32_to_f16(scale);
    so[1] = f32_to_f16(off);
}

// ---------------------------------------------------------------- helpers

fn rms_inplace(x: &mut [f32], eps: f32) {
    let ms = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / x.len() as f64;
    let r = ((ms + eps as f64).powf(-0.5)) as f32;
    x.iter_mut().for_each(|v| *v *= r);
}

fn crms(x: &[f32], w: *const u16, eps: f32, out: &mut [f32]) {
    let ms = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / x.len() as f64;
    let r = (1.0 / (ms + eps as f64).sqrt()) as f32;
    for i in 0..x.len() {
        let wi = unsafe { bf16_to_f32(*w.add(i)) };
        out[i] = x[i] * r * (1.0 + wi);
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// ---- pooled per-token helpers (wide prefill / drafter batches) ----
fn crms_par(pool: &Pool, x: &[f32], w: *const u16, eps: f32, out: &mut [f32], t: usize, d: usize) {
    if t < 8 {
        for i in 0..t {
            crms(&x[i * d..(i + 1) * d], w, eps, &mut out[i * d..(i + 1) * d]);
        }
        return;
    }
    let xp = P(x.as_ptr() as *mut f32);
    let op = P(out.as_mut_ptr());
    let wp = P(w as *mut u16);
    pool.run(t, move |i| unsafe {
        let xi = std::slice::from_raw_parts(xp.get().add(i * d), d);
        let oi = std::slice::from_raw_parts_mut(op.get().add(i * d), d);
        crms(xi, wp.get(), eps, oi);
    });
}
fn sigmoid_gate_par(pool: &Pool, att: &mut [f32], g: &[f32], t: usize, qd: usize) {
    if t < 8 {
        for i in 0..t * qd {
            att[i] *= sigmoid(g[i]);
        }
        return;
    }
    let ap = P(att.as_mut_ptr());
    let gp = P(g.as_ptr() as *mut f32);
    pool.run(t, move |i| unsafe {
        let a = std::slice::from_raw_parts_mut(ap.get().add(i * qd), qd);
        let gg = std::slice::from_raw_parts(gp.get().add(i * qd), qd);
        for j in 0..qd {
            a[j] *= sigmoid(gg[j]);
        }
    });
}
fn silu_mul_par(pool: &Pool, m1: &mut [f32], m2: &[f32], t: usize, inter: usize) {
    if t < 8 {
        for i in 0..t * inter {
            m1[i] = silu(m1[i]) * m2[i];
        }
        return;
    }
    let p1 = P(m1.as_mut_ptr());
    let p2 = P(m2.as_ptr() as *mut f32);
    pool.run(t, move |i| unsafe {
        let a = std::slice::from_raw_parts_mut(p1.get().add(i * inter), inter);
        let b = std::slice::from_raw_parts(p2.get().add(i * inter), inter);
        for j in 0..inter {
            a[j] = silu(a[j]) * b[j];
        }
    });
}
fn softcap_par(pool: &Pool, logits: &mut [f32], m: f32, cap: f32) {
    const CH: usize = 16384;
    let n = logits.len();
    if n <= CH * 2 {
        logits.iter_mut().for_each(|z| *z = cap * ((*z * m) / cap).tanh());
        return;
    }
    let p = P(logits.as_mut_ptr());
    let tasks = n.div_ceil(CH);
    pool.run(tasks, move |c| unsafe {
        let s = c * CH;
        let e = (s + CH).min(n);
        let sl = std::slice::from_raw_parts_mut(p.get().add(s), e - s);
        for z in sl {
            *z = cap * ((*z * m) / cap).tanh();
        }
    });
}

#[derive(Clone, Copy)]
struct P<T>(*mut T);
unsafe impl<T> Send for P<T> {}
unsafe impl<T> Sync for P<T> {}
impl<T> P<T> {
    #[inline(always)]
    fn get(&self) -> *mut T {
        self.0
    }
}

// ---------------------------------------------------------------- model

pub struct Model {
    pub cfg: Config,
    pub store: Store,
    pub pool: Pool,
    inv_freq: Vec<f32>,
    /// decoder layers whose outputs are exported (DFlash drafter context features)
    pub taps: Vec<usize>,
    /// nanoseconds spent in forward passes (compute + waiting on flash)
    pub fwd_ns: std::sync::atomic::AtomicU64,
    pub passes: std::sync::atomic::AtomicU64,
}

pub struct Forward {
    /// logits for each requested position, row-major [n][vocab]
    pub logits: Vec<f32>,
    pub n: usize,
    /// tapped layer outputs for every input token, [t][taps.len() * hidden]
    pub taps: Vec<f32>,
}

impl Model {
    pub fn new(store: Store, threads: usize) -> Model {
        let cfg = store.header.config.clone();
        let hd = cfg.head_dim;
        let theta = cfg.rope_theta.iter().cloned().find(|t| *t > 0.0).unwrap_or(500000.0);
        let inv_freq = (0..hd / 2).map(|i| (1.0 / (theta as f64).powf((2 * i) as f64 / hd as f64)) as f32).collect();
        Model { cfg, store, pool: Pool::new(threads), inv_freq, taps: Vec::new(), fwd_ns: Default::default(), passes: Default::default() }
    }

    /// Change compute threads in place (the speed test applies its new choice live).
    pub fn set_threads(&mut self, n: usize) {
        let n = n.max(1);
        if n != self.pool.threads() {
            self.pool = Pool::new(n);
        }
    }

    /// Run `tokens` at positions kv.len.. ; returns logits for the last
    /// `want` positions (want=0 -> none, e.g. prompt prefill chunks).
    pub fn forward(&self, tokens: &[u32], kv: &mut KvCache, want: usize) -> Forward {
        let c = &self.cfg;
        let t = tokens.len();
        assert!(t > 0 && t <= MAX_T);
        let (d, hd, nh, nkv) = (c.hidden, c.head_dim, c.heads, c.kv_heads);
        let qd = nh * hd;
        let kvd = nkv * hd;
        let pos0 = kv.len;
        assert!(pos0 + t <= kv.max_ctx, "context full");
        let t_start = std::time::Instant::now();
        let nt = self.taps.len();
        let mut taps = vec![0f32; if nt > 0 { t * nt * d } else { 0 }];

        // embeddings (weight-less RMSNorm)
        let emb = self.store.embed();
        let mut x = vec![0f32; t * d];
        for (i, &tok) in tokens.iter().enumerate() {
            let row = &mut x[i * d..(i + 1) * d];
            emb.row_f32(tok as usize, row);
            rms_inplace(row, c.rms_eps);
        }

        // RoPE sin/cos depends only on (position, frequency): compute it once per
        // forward pass instead of per layer and per head (all heads share it).
        let half = hd / 2;
        let mut rope_tab = vec![0f32; t * half * 2];
        for i in 0..t {
            let pos = (pos0 + i) as f32;
            for j in 0..half {
                let f = (pos * self.inv_freq[j]) as f64;
                rope_tab[(i * half + j) * 2] = f.sin() as f32;
                rope_tab[(i * half + j) * 2 + 1] = f.cos() as f32;
            }
        }
        let mut h = vec![0f32; t * d];
        let mut qa = QAct::new();
        let mut q = vec![0f32; t * qd];
        let mut k = vec![0f32; t * kvd];
        let mut v = vec![0f32; t * kvd];
        let mut g = vec![0f32; t * qd];
        let mut att = vec![0f32; t * qd];
        let mut o = vec![0f32; t * d];
        let mut m1 = vec![0f32; t * c.inter];
        let mut m2 = vec![0f32; t * c.inter];
        let qp = P(q.as_mut_ptr());
        let kp = P(k.as_mut_ptr());
        let rtp = P(rope_tab.as_ptr() as *mut f32);

        for l in 0..c.layers {
            let (_guard, w): (_, LayerW) = self.store.layer(l);
            // --- attention
            crms_par(&self.pool, &x, w.norms[0], c.rms_eps, &mut h, t, d);
            qa.quantize_pooled(&self.pool, &h, t, d);
            matmul(&self.pool, &w.q, &qa, &mut q);
            matmul(&self.pool, &w.k, &qa, &mut k);
            matmul(&self.pool, &w.v, &qa, &mut v);
            matmul(&self.pool, &w.g, &qa, &mut g);
            let rope = c.rope_theta[l] > 0.0;
            let (qs, eps) = (c.qk_scale_factor, c.rms_eps);
            let (qp, kp, rtp) = (qp, kp, rtp);
            self.pool.run(t, move |i| unsafe {
                let qi = std::slice::from_raw_parts_mut(qp.get().add(i * qd), qd);
                for hh in 0..nh {
                    let s = &mut qi[hh * hd..(hh + 1) * hd];
                    rms_inplace(s, eps);
                    s.iter_mut().for_each(|v| *v *= qs);
                    if rope {
                        rope_tab_apply(s, rtp.get().add(i * half * 2), half);
                    }
                }
                let ki = std::slice::from_raw_parts_mut(kp.get().add(i * kvd), kvd);
                for hh in 0..nkv {
                    let s = &mut ki[hh * hd..(hh + 1) * hd];
                    rms_inplace(s, eps);
                    if rope {
                        rope_tab_apply(s, rtp.get().add(i * half * 2), half);
                    }
                }
            });
            self.write_kv(&mut kv.layers[l], pos0, t, &k, &v);
            self.attention(&kv.layers[l], l, pos0, t, &q, &mut att);
            sigmoid_gate_par(&self.pool, &mut att, &g, t, qd);
            qa.quantize_pooled(&self.pool, &att, t, qd);
            matmul(&self.pool, &w.o, &qa, &mut o);
            crms_par(&self.pool, &o, w.norms[1], c.post_norm_eps, &mut h, t, d);
            for i in 0..t * d {
                x[i] += h[i];
            }
            // --- MLP
            crms_par(&self.pool, &x, w.norms[2], c.rms_eps, &mut h, t, d);
            qa.quantize_pooled(&self.pool, &h, t, d);
            matmul(&self.pool, &w.mg, &qa, &mut m1);
            matmul(&self.pool, &w.mu, &qa, &mut m2);
            silu_mul_par(&self.pool, &mut m1, &m2, t, c.inter);
            qa.quantize_pooled(&self.pool, &m1, t, c.inter);
            matmul(&self.pool, &w.md, &qa, &mut o);
            crms_par(&self.pool, &o, w.norms[3], c.post_norm_eps, &mut h, t, d);
            for i in 0..t * d {
                x[i] += h[i];
            }
            if let Some(ti) = self.taps.iter().position(|&x| x == l) {
                for i in 0..t {
                    taps[(i * nt + ti) * d..(i * nt + ti + 1) * d].copy_from_slice(&x[i * d..(i + 1) * d]);
                }
            }
            if std::env::var_os("GLINT_DEBUG").is_some() {
                let m: f64 = x.iter().map(|v| v.abs() as f64).sum::<f64>() / x.len() as f64;
                let per: Vec<String> = (0..t).map(|i| format!("{:.4}", x[i * d..(i + 1) * d].iter().map(|v| v.abs() as f64).sum::<f64>() / d as f64)).collect();
                eprintln!("layer {l} done |x|={m:.4} per-token {}", per.join(" "));
            }
        }
        kv.len = pos0 + t;
        kv.hi = kv.hi.max(kv.len);

        let want = want.min(t);
        if want == 0 {
            self.account(t_start);
            return Forward { logits: Vec::new(), n: 0, taps };
        }
        let mut fin = x[(t - want) * d..].to_vec();
        for i in 0..want {
            let r = &mut fin[i * d..(i + 1) * d];
            rms_inplace(r, c.rms_eps);
            for j in 0..d {
                r[j] *= self.store.final_norm[j];
            }
        }
        qa.quantize_pooled(&self.pool, &fin, want, d);
        let head = self.store.lm_head();
        let mut logits = vec![0f32; want * head.n];
        matmul(&self.pool, &head, &qa, &mut logits);
        let (m, cap) = (c.output_multiplier, c.softcap);
        softcap_par(&self.pool, &mut logits, m, cap);
        self.account(t_start);
        Forward { logits, n: want, taps }
    }

    fn account(&self, t0: std::time::Instant) {
        use std::sync::atomic::Ordering::Relaxed;
        self.fwd_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        self.passes.fetch_add(1, Relaxed);
    }

    /// Raw (un-normalised) token embedding — the DFlash drafter's input.
    pub fn embed_raw(&self, tok: u32, out: &mut [f32]) {
        self.store.embed().row_f32(tok as usize, out);
    }


    fn write_kv(&self, lc: &mut LayerCache, pos0: usize, t: usize, k: &[f32], v: &[f32]) {
        let c = &self.cfg;
        let kvd = c.kv_heads * c.head_dim;
        match lc {
            LayerCache::Swa(s) => {
                for i in 0..t {
                    let slot = (pos0 + i) % s.cap;
                    for j in 0..kvd {
                        s.k[slot * kvd + j] = f32_to_bf16(k[i * kvd + j]);
                        s.v[slot * kvd + j] = f32_to_bf16(v[i * kvd + j]);
                    }
                }
            }
            LayerCache::Global(gc) => {
                let hd = gc.hd;
                let ng = hd / 32;
                let need = (pos0 + t) * gc.kvh;
                gc.k.resize(need * hd / 2, 0);
                gc.v.resize(need * hd / 2, 0);
                gc.ks.resize(need * ng * 2, 0);
                gc.vs.resize(need * ng * 2, 0);
                for i in 0..t {
                    for hh in 0..gc.kvh {
                        let e = (pos0 + i) * gc.kvh + hh;
                        for gi in 0..ng {
                            let src = i * kvd + hh * hd + gi * 32;
                            let cb = e * hd / 2 + gi * 16;
                            let sb = (e * ng + gi) * 2;
                            quant_q4_group(&k[src..src + 32], &mut gc.k[cb..cb + 16], &mut gc.ks[sb..sb + 2]);
                            quant_q4_group(&v[src..src + 32], &mut gc.v[cb..cb + 16], &mut gc.vs[sb..sb + 2]);
                        }
                    }
                }
            }
        }
    }

    fn attention(&self, lc: &LayerCache, l: usize, pos0: usize, t: usize, q: &[f32], out: &mut [f32]) {
        let c = &self.cfg;
        let (hd, nh, nkv) = (c.head_dim, c.heads, c.kv_heads);
        let qd = nh * hd;
        let kvd = nkv * hd;
        let group = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        let window = if c.sliding[l] { c.sliding_window } else { usize::MAX };
        let outp = P(out.as_mut_ptr());
        // one task per (token, kv head): dequantize each key once, reuse for 16 q heads
        self.pool.run(t * nkv, |task| {
            let (i, kh) = (task / nkv, task % nkv);
            let pos = pos0 + i;
            let first = if window == usize::MAX { 0 } else { (pos + 1).saturating_sub(window) };
            let n = pos + 1 - first;
            let mut scores = vec![0f32; group * n];
            let mut kbuf = [0f32; 256];
            let mut vacc = vec![0f32; group * hd];
            let qh = |hq: usize| &q[i * qd + hq * hd..i * qd + (hq + 1) * hd];
            for (jn, p) in (first..=pos).enumerate() {
                load_kv(lc, p, kh, kvd, hd, true, &mut kbuf[..hd]);
                for gq in 0..group {
                    let qv = qh(kh * group + gq);
                    let mut s = 0f32;
                    for e in 0..hd {
                        s += qv[e] * kbuf[e];
                    }
                    scores[gq * n + jn] = s * scale;
                }
            }
            for gq in 0..group {
                let row = &mut scores[gq * n..(gq + 1) * n];
                let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0f32;
                for r in row.iter_mut() {
                    *r = (*r - mx).exp();
                    sum += *r;
                }
                let inv = 1.0 / sum;
                row.iter_mut().for_each(|r| *r *= inv);
            }
            for (jn, p) in (first..=pos).enumerate() {
                load_kv(lc, p, kh, kvd, hd, false, &mut kbuf[..hd]);
                for gq in 0..group {
                    let w = scores[gq * n + jn];
                    let acc = &mut vacc[gq * hd..(gq + 1) * hd];
                    for e in 0..hd {
                        acc[e] += w * kbuf[e];
                    }
                }
            }
            for gq in 0..group {
                let hq = kh * group + gq;
                unsafe {
                    let dst = outp.get().add(i * qd + hq * hd);
                    std::ptr::copy_nonoverlapping(vacc[gq * hd..].as_ptr(), dst, hd);
                }
            }
        });
    }
}

/// Apply the precomputed rotation table (sin, cos pairs) to one head.
#[inline]
fn rope_tab_apply(s: &mut [f32], tab: *const f32, half: usize) {
    unsafe {
        for j in 0..half {
            let sn = *tab.add(2 * j);
            let cs = *tab.add(2 * j + 1);
            let (a, b) = (s[j], s[j + half]);
            s[j] = a * cs - b * sn;
            s[j + half] = b * cs + a * sn;
        }
    }
}

#[inline]
fn load_kv(lc: &LayerCache, p: usize, kh: usize, kvd: usize, hd: usize, key: bool, out: &mut [f32]) {
    match lc {
        LayerCache::Swa(s) => {
            let slot = p % s.cap;
            let src = if key { &s.k } else { &s.v };
            let b = slot * kvd + kh * hd;
            for e in 0..hd {
                out[e] = bf16_to_f32(src[b + e]);
            }
        }
        LayerCache::Global(g) => {
            let tab = f16_table();
            let ng = hd / 32;
            let e_idx = p * g.kvh + kh;
            let (codes, so) = if key { (&g.k, &g.ks) } else { (&g.v, &g.vs) };
            for gi in 0..ng {
                let sc = tab.get(so[(e_idx * ng + gi) * 2]);
                let of = tab.get(so[(e_idx * ng + gi) * 2 + 1]);
                let cb = e_idx * hd / 2 + gi * 16;
                for j in 0..16 {
                    let b = codes[cb + j];
                    out[gi * 32 + 2 * j] = ((b & 15) as f32 + of) * sc;
                    out[gi * 32 + 2 * j + 1] = ((b >> 4) as f32 + of) * sc;
                }
            }
        }
    }
}

#[cfg(test)]
mod kv_tests {
    use super::*;
    #[test]
    fn session_roundtrip() {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../weights/int4/config.json");
        let Ok(b) = std::fs::read(&p) else { return };
        let cfg = Config::from_hf(&serde_json::from_slice(&b).unwrap()).unwrap();
        let mut a = KvCache::new(&cfg, 4096);
        for (i, l) in a.layers.iter_mut().enumerate() {
            match l {
                LayerCache::Swa(s) => s.k.iter_mut().enumerate().for_each(|(j, x)| *x = (i * 7 + j) as u16),
                LayerCache::Global(g) => g.k.iter_mut().enumerate().for_each(|(j, x)| *x = (i + j) as u8),
            }
        }
        a.len = 300;
        a.hi = 300;
        let mut buf = Vec::new();
        a.save(&mut buf).unwrap();
        let mut c = KvCache::new(&cfg, 4096);
        c.load(&mut buf.as_slice()).unwrap();
        assert_eq!(c.len, 300);
        for (x, y) in a.layers.iter().zip(&c.layers) {
            match (x, y) {
                (LayerCache::Swa(s), LayerCache::Swa(t)) => {
                    let st = s.k.len() / s.cap;
                    assert_eq!(&s.k[..300 * st], &t.k[..300 * st]);
                }
                (LayerCache::Global(g), LayerCache::Global(h)) => {
                    let st = g.k.len() / 4096;
                    assert_eq!(&g.k[..300 * st], &h.k[..300 * st]);
                }
                _ => panic!(),
            }
        }
        assert!(buf.len() < 40 << 20, "saved {} bytes", buf.len());
    }
}
