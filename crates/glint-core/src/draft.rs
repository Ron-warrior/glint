//! Meta's official DFlash-2 drafter for Muse Glimmer 1.5 (5 layers, ~2.8B,
//! exact QAT INT4 weights), ported from z-lab/dflash `DFlash2DraftModel`.
//!
//! One drafter pass proposes a whole block of 15 tokens in parallel: the block
//! is [last token, mask x15] attending to the target's own hidden features
//! (layers 1, 13, 25, 37, 49) of the recent context. A two-tap dynamic
//! convolution around each sublayer carries information across the block, and
//! a low-rank pairwise selector walks one coherent path through each
//! position's top-16 candidates. The target then verifies all 16 positions in
//! a single weight pass; rejection sampling keeps the output distribution
//! exactly the target model's.

use crate::mmap::{AlignedBuf, Mmap};
use crate::num::{bf16_to_f32, f32_to_bf16};
use crate::pool::Pool;
use crate::q4::{matmul, QAct, Q4};
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

pub const BLOCK: usize = 16;

struct Bf16Mat {
    n: usize,
    k: usize,
    p: *const u16,
}
unsafe impl Send for Bf16Mat {}
unsafe impl Sync for Bf16Mat {}

struct Conv {
    base: Vec<f32>, // [2 (prepare/finish)][ks][hidden]
    proj: Bf16Mat,  // [2*ks*groups, hidden]
}

struct Layer {
    in_norm: Vec<f32>,
    post_norm: Vec<f32>,
    q: Q4,
    k: Q4,
    v: Q4,
    o: Q4,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    gate: Q4,
    up: Q4,
    down: Q4,
    attn_conv: Conv,
    mlp_conv: Conv,
}

pub struct Drafter {
    _buf: AlignedBuf,
    layers: Vec<Layer>,
    fc: Q4,
    hidden_norm: Vec<f32>,
    norm: Vec<f32>,
    sel_proj: Bf16Mat, // [rank, hidden]
    pred_cb: *const u16,
    succ_cb: *const u16,
    pub rank: usize,
    pub top_k: usize,
    pub mask_token: u32,
    pub target_layers: Vec<usize>,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    inter: usize,
    eps: f32,
    window: usize,
    ks: usize,
    group: usize,
    inv_freq: Vec<f32>,
    // context cache: per layer K (normed+roped) and V, bf16 ring [cap][kv_heads*hd]
    cap: usize,
    ck: Vec<Vec<u16>>,
    cv: Vec<Vec<u16>>,
    pub ctx_len: usize,
    pub ctx_hi: usize,
}
unsafe impl Send for Drafter {}
unsafe impl Sync for Drafter {}

pub struct Draft {
    pub tokens: Vec<u32>,
    pub cands: Vec<[u32; 16]>,
    /// selector distribution over the candidates at each step (temperature > 0)
    pub q: Vec<[f32; 16]>,
}

fn rms_w(x: &mut [f32], w: &[f32], eps: f32) {
    let ms = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / x.len() as f64;
    let r = (1.0 / (ms + eps as f64).sqrt()) as f32;
    for i in 0..x.len() {
        x[i] = x[i] * r * w[i];
    }
}

/// out[t][n] = W[n,:] · x[t]  for a bf16 matrix (f32 accumulate)
fn bf16_matmul(pool: &Pool, w: &Bf16Mat, x: &[f32], t: usize, out: &mut [f32]) {
    let (n, k) = (w.n, w.k);
    let rows = 16;
    let tasks = n.div_ceil(rows);
    let o = SendPtr(out.as_mut_ptr());
    pool.run(tasks, |task| {
        let mut row = vec![0f32; k];
        let o = o;
        for r in task * rows..((task + 1) * rows).min(n) {
            let src = unsafe { std::slice::from_raw_parts(w.p.add(r * k), k) };
            for (d, s) in row.iter_mut().zip(src) {
                *d = bf16_to_f32(*s);
            }
            for ti in 0..t {
                let xr = &x[ti * k..(ti + 1) * k];
                let mut acc = [0f32; 8];
                let mut c = 0;
                while c + 8 <= k {
                    for j in 0..8 {
                        acc[j] += row[c + j] * xr[c + j];
                    }
                    c += 8;
                }
                let mut s: f32 = acc.iter().sum();
                while c < k {
                    s += row[c] * xr[c];
                    c += 1;
                }
                unsafe { *o.0.add(ti * n + r) = s };
            }
        }
    });
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

impl Drafter {
    /// Load `model.safetensors` + `config.json` of Muse-Glimmer-1.5-30B-INT4-assistant
    /// fully into RAM.
    pub fn load(dir: &Path, max_t: usize) -> Result<Drafter, String> {
        let cfg: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        let dc = &cfg["dflash_config"];
        let path = dir.join("model.safetensors");
        let f = File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let map = Mmap::open(&f).map_err(|e| e.to_string())?;
        let b = map.as_slice();
        let hlen = u64::from_le_bytes(b[0..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&b[8..8 + hlen]).map_err(|e| e.to_string())?;
        let base = 8 + hlen;
        // copy the whole file into anonymous memory so it stays resident
        let mut buf = AlignedBuf::new(b.len());
        buf.as_mut_slice()[..b.len()].copy_from_slice(b);
        drop(map);
        let bp = buf.as_ptr();
        let mut tens: HashMap<String, (String, Vec<usize>, usize)> = HashMap::new();
        for (k, v) in header.as_object().ok_or("header")? {
            if k == "__metadata__" {
                continue;
            }
            let off = v["data_offsets"][0].as_u64().unwrap() as usize + base;
            let shape = v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            tens.insert(k.clone(), (v["dtype"].as_str().unwrap().to_string(), shape, off));
        }
        let get = |n: &str| tens.get(n).cloned().ok_or(format!("drafter tensor {n} missing"));
        let q4 = |n: &str| -> Result<Q4, String> {
            let (_, sh, po) = get(&format!("{n}.weight_packed"))?;
            let (_, _, so) = get(&format!("{n}.weight_scale"))?;
            let (_, _, oo) = get(&format!("{n}.weight_offset"))?;
            Ok(unsafe { Q4 { n: sh[0], k: sh[1] * 2, packed: bp.add(po), scale: bp.add(so) as *const u16, offset: bp.add(oo) as *const u16 } })
        };
        let vecf = |n: &str| -> Result<Vec<f32>, String> {
            let (dt, sh, o) = get(n)?;
            let cnt: usize = sh.iter().product();
            Ok(unsafe {
                match dt.as_str() {
                    "BF16" => std::slice::from_raw_parts(bp.add(o) as *const u16, cnt).iter().map(|x| bf16_to_f32(*x)).collect(),
                    "F16" => std::slice::from_raw_parts(bp.add(o) as *const u16, cnt).iter().map(|x| crate::num::f16_to_f32(*x)).collect(),
                    _ => std::slice::from_raw_parts(bp.add(o) as *const f32, cnt).to_vec(),
                }
            })
        };
        let bmat = |n: &str| -> Result<Bf16Mat, String> {
            let (dt, sh, o) = get(n)?;
            if dt != "BF16" {
                return Err(format!("{n}: expected BF16, got {dt}"));
            }
            Ok(Bf16Mat { n: sh[0], k: sh[1], p: unsafe { bp.add(o) as *const u16 } })
        };
        let nl = cfg["num_hidden_layers"].as_u64().unwrap() as usize;
        let mut layers = Vec::new();
        for l in 0..nl {
            let p = format!("layers.{l}");
            let conv = |c: &str| -> Result<Conv, String> {
                Ok(Conv { base: vecf(&format!("{p}.{c}.base_kernel"))?, proj: bmat(&format!("{p}.{c}.kernel_projection.weight"))? })
            };
            layers.push(Layer {
                in_norm: vecf(&format!("{p}.input_layernorm.weight"))?,
                post_norm: vecf(&format!("{p}.post_attention_layernorm.weight"))?,
                q: q4(&format!("{p}.self_attn.q_proj"))?,
                k: q4(&format!("{p}.self_attn.k_proj"))?,
                v: q4(&format!("{p}.self_attn.v_proj"))?,
                o: q4(&format!("{p}.self_attn.o_proj"))?,
                q_norm: vecf(&format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: vecf(&format!("{p}.self_attn.k_norm.weight"))?,
                gate: q4(&format!("{p}.mlp.gate_proj"))?,
                up: q4(&format!("{p}.mlp.up_proj"))?,
                down: q4(&format!("{p}.mlp.down_proj"))?,
                attn_conv: conv("attention_conv")?,
                mlp_conv: conv("mlp_conv")?,
            });
        }
        let (_, cbs, pco) = get("candidate_selector.predecessor_codebook")?;
        let (_, _, sco) = get("candidate_selector.successor_codebook")?;
        let hidden = cfg["hidden_size"].as_u64().unwrap() as usize;
        let head_dim = cfg["head_dim"].as_u64().unwrap() as usize;
        let kv_heads = cfg["num_key_value_heads"].as_u64().unwrap() as usize;
        let theta = cfg["rope_parameters"]["rope_theta"].as_f64().unwrap_or(500000.0);
        let window = cfg["sliding_window"].as_u64().unwrap_or(2048) as usize;
        let cap = window + max_t + BLOCK;
        let kvd = kv_heads * head_dim;
        Ok(Drafter {
            fc: q4("fc")?,
            hidden_norm: vecf("hidden_norm.weight")?,
            norm: vecf("norm.weight")?,
            sel_proj: bmat("candidate_selector.hidden_projection.weight")?,
            pred_cb: unsafe { bp.add(pco) as *const u16 },
            succ_cb: unsafe { bp.add(sco) as *const u16 },
            rank: cbs[1],
            top_k: dc["selector_top_k"].as_u64().unwrap_or(16) as usize,
            mask_token: dc["mask_token_id"].as_u64().unwrap() as u32,
            target_layers: dc["target_layer_ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect(),
            hidden,
            heads: cfg["num_attention_heads"].as_u64().unwrap() as usize,
            kv_heads,
            head_dim,
            inter: cfg["intermediate_size"].as_u64().unwrap() as usize,
            eps: cfg["rms_norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            window,
            ks: dc["conv_kernel_size"].as_u64().unwrap_or(2) as usize,
            group: dc["conv_group_size"].as_u64().unwrap_or(16) as usize,
            inv_freq: (0..head_dim / 2).map(|i| (1.0 / theta.powf((2 * i) as f64 / head_dim as f64)) as f32).collect(),
            ck: (0..nl).map(|_| vec![0u16; cap * kvd]).collect(),
            cv: (0..nl).map(|_| vec![0u16; cap * kvd]).collect(),
            cap,
            layers,
            _buf: buf,
            ctx_len: 0,
            ctx_hi: 0,
        })
    }

    pub fn resident_bytes(&self) -> usize {
        self._buf.len() + self.ck.iter().map(|v| v.len() * 4).sum::<usize>()
    }

    fn rope(&self, s: &mut [f32], pos: usize) {
        let half = s.len() / 2;
        for i in 0..half {
            let f = (pos as f32 * self.inv_freq[i]) as f64;
            let (sn, cs) = (f.sin() as f32, f.cos() as f32);
            let (a, b) = (s[i], s[i + half]);
            s[i] = a * cs - b * sn;
            s[i + half] = b * cs + a * sn;
        }
    }

    pub fn can_rewind_to(&self, len: usize) -> bool {
        len >= self.ctx_len || self.ctx_hi.saturating_sub(len) + self.window <= self.cap
    }
    pub fn truncate(&mut self, len: usize) {
        self.ctx_len = self.ctx_len.min(len);
    }
    pub fn clear(&mut self) {
        self.ctx_len = 0;
        self.ctx_hi = 0;
    }

    /// Append target features for positions ctx_len.. (feats: [n][taps*hidden]).
    pub fn add_context(&mut self, pool: &Pool, feats: &[f32], n: usize) {
        if n == 0 {
            return;
        }
        let d = self.hidden;
        let mut qa = QAct::new();
        let mut c = vec![0f32; n * d];
        // fc in chunks (activation width 33280)
        for start in (0..n).step_by(64) {
            let m = (n - start).min(64);
            qa.quantize_pooled(pool, &feats[start * self.fc.k..(start + m) * self.fc.k], m, self.fc.k);
            matmul(pool, &self.fc, &qa, &mut c[start * d..(start + m) * d]);
        }
        for i in 0..n {
            rms_w(&mut c[i * d..(i + 1) * d], &self.hidden_norm, self.eps);
        }
        let kvd = self.kv_heads * self.head_dim;
        let hd = self.head_dim;
        let mut k = vec![0f32; n * kvd];
        let mut v = vec![0f32; n * kvd];
        for l in 0..self.layers.len() {
            qa.quantize_pooled(pool, &c, n, d);
            matmul(pool, &self.layers[l].k, &qa, &mut k);
            matmul(pool, &self.layers[l].v, &qa, &mut v);
            for i in 0..n {
                let pos = self.ctx_len + i;
                let slot = pos % self.cap;
                for h in 0..self.kv_heads {
                    let s = &mut k[i * kvd + h * hd..i * kvd + (h + 1) * hd];
                    rms_w(s, &self.layers[l].k_norm, self.eps);
                    self.rope(s, pos);
                }
                for j in 0..kvd {
                    self.ck[l][slot * kvd + j] = f32_to_bf16(k[i * kvd + j]);
                    self.cv[l][slot * kvd + j] = f32_to_bf16(v[i * kvd + j]);
                }
            }
        }
        self.ctx_len += n;
        self.ctx_hi = self.ctx_hi.max(self.ctx_len);
    }

    fn conv(&self, x: &mut [f32], b: usize, dynk: &[f32], dyn_part: usize, base: &[f32], part: usize) {
        // x [b][hidden]; dynk [b][2][ks][groups]; base [2][ks][hidden]
        let d = self.hidden;
        let groups = d / self.group;
        let ks = self.ks;
        let src = x.to_vec();
        for t in 0..b {
            for c in 0..d {
                let g = c / self.group;
                let mut acc = 0f32;
                for o in 0..ks.min(t + 1) {
                    let val = src[(t - o) * d + c];
                    let kb = base[(part * ks + o) * d + c];
                    let kd = dynk[((t * 2 + dyn_part) * ks + o) * groups + g];
                    acc += (kb + kd) * val;
                }
                x[t * d + c] = acc;
            }
        }
    }

    /// Draft BLOCK-1 tokens after `anchor`, which sits at position `pos`
    /// (= ctx_len). `embed` gives raw target embeddings, `lm_head` is the
    /// target's output head.
    pub fn draft(
        &self,
        pool: &Pool,
        anchor: u32,
        embed: &dyn Fn(u32, &mut [f32]),
        lm_head: &Q4,
        temperature: f32,
        rng: &mut dyn FnMut() -> f32,
    ) -> Draft {
        let b = BLOCK;
        let d = self.hidden;
        let (nh, nkv, hd) = (self.heads, self.kv_heads, self.head_dim);
        let qd = nh * hd;
        let kvd = nkv * hd;
        let pos0 = self.ctx_len;
        let mut h = vec![0f32; b * d];
        embed(anchor, &mut h[..d]);
        let mut mrow = vec![0f32; d];
        embed(self.mask_token, &mut mrow);
        for i in 1..b {
            h[i * d..(i + 1) * d].copy_from_slice(&mrow);
        }
        let groups = d / self.group;
        let mut qa = QAct::new();
        let mut x = vec![0f32; b * d];
        let mut dynk = vec![0f32; b * 2 * self.ks * groups];
        let mut q = vec![0f32; b * qd];
        let mut kk = vec![0f32; b * kvd];
        let mut vv = vec![0f32; b * kvd];
        let mut att = vec![0f32; b * qd];
        let mut o = vec![0f32; b * d];
        let mut g = vec![0f32; b * self.inter];
        let mut u = vec![0f32; b * self.inter];
        let scale = 1.0 / (hd as f32).sqrt();
        let lo = (pos0 + 1).saturating_sub(self.window).max(pos0.saturating_sub(self.cap - b));
        for (li, l) in self.layers.iter().enumerate() {
            // --- attention sublayer
            x.copy_from_slice(&h);
            for t in 0..b {
                rms_w(&mut x[t * d..(t + 1) * d], &l.in_norm, self.eps);
            }
            bf16_matmul(pool, &l.attn_conv.proj, &x, b, &mut dynk);
            self.conv(&mut x, b, &dynk, 0, &l.attn_conv.base, 0);
            qa.quantize_pooled(pool, &x, b, d);
            matmul(pool, &l.q, &qa, &mut q);
            matmul(pool, &l.k, &qa, &mut kk);
            matmul(pool, &l.v, &qa, &mut vv);
            for t in 0..b {
                for hh in 0..nh {
                    let s = &mut q[t * qd + hh * hd..t * qd + (hh + 1) * hd];
                    rms_w(s, &l.q_norm, self.eps);
                    self.rope(s, pos0 + t);
                }
                for hh in 0..nkv {
                    let s = &mut kk[t * kvd + hh * hd..t * kvd + (hh + 1) * hd];
                    rms_w(s, &l.k_norm, self.eps);
                    self.rope(s, pos0 + t);
                }
            }
            let ck = &self.ck[li];
            let cv = &self.cv[li];
            let rep = nh / nkv;
            let ap = SendPtr(att.as_mut_ptr());
            let (qr, kr, vr) = (&q, &kk, &vv);
            pool.run(b * nkv, |task| {
                let ap = ap;
                let (t, kh) = (task / nkv, task % nkv);
                let qpos = pos0 + t;
                // context keys visible when qpos - j < window
                let c0 = (qpos + 1).saturating_sub(self.window).max(lo);
                let nctx = pos0.saturating_sub(c0);
                let n = nctx + b;
                let mut kbuf = vec![0f32; n * hd];
                let mut vbuf = vec![0f32; n * hd];
                for j in 0..nctx {
                    let slot = (c0 + j) % self.cap;
                    for e in 0..hd {
                        kbuf[j * hd + e] = bf16_to_f32(ck[slot * kvd + kh * hd + e]);
                        vbuf[j * hd + e] = bf16_to_f32(cv[slot * kvd + kh * hd + e]);
                    }
                }
                for j in 0..b {
                    kbuf[(nctx + j) * hd..(nctx + j + 1) * hd].copy_from_slice(&kr[j * kvd + kh * hd..j * kvd + (kh + 1) * hd]);
                    vbuf[(nctx + j) * hd..(nctx + j + 1) * hd].copy_from_slice(&vr[j * kvd + kh * hd..j * kvd + (kh + 1) * hd]);
                }
                let mut sc = vec![0f32; n];
                for r in 0..rep {
                    let hq = kh * rep + r;
                    let qv = &qr[t * qd + hq * hd..t * qd + (hq + 1) * hd];
                    let mut mx = f32::NEG_INFINITY;
                    for j in 0..n {
                        let mut s = 0f32;
                        for e in 0..hd {
                            s += qv[e] * kbuf[j * hd + e];
                        }
                        sc[j] = s * scale;
                        mx = mx.max(sc[j]);
                    }
                    let mut sum = 0f32;
                    for v in sc.iter_mut() {
                        *v = (*v - mx).exp();
                        sum += *v;
                    }
                    let mut acc = vec![0f32; hd];
                    for j in 0..n {
                        let w = sc[j] / sum;
                        for e in 0..hd {
                            acc[e] += w * vbuf[j * hd + e];
                        }
                    }
                    unsafe { std::ptr::copy_nonoverlapping(acc.as_ptr(), ap.0.add(t * qd + hq * hd), hd) };
                }
            });
            qa.quantize_pooled(pool, &att, b, qd);
            matmul(pool, &l.o, &qa, &mut o);
            self.conv(&mut o, b, &dynk, 1, &l.attn_conv.base, 1);
            for i in 0..b * d {
                h[i] += o[i];
            }
            // --- MLP sublayer
            x.copy_from_slice(&h);
            for t in 0..b {
                rms_w(&mut x[t * d..(t + 1) * d], &l.post_norm, self.eps);
            }
            bf16_matmul(pool, &l.mlp_conv.proj, &x, b, &mut dynk);
            self.conv(&mut x, b, &dynk, 0, &l.mlp_conv.base, 0);
            qa.quantize_pooled(pool, &x, b, d);
            matmul(pool, &l.gate, &qa, &mut g);
            matmul(pool, &l.up, &qa, &mut u);
            for i in 0..b * self.inter {
                g[i] = g[i] / (1.0 + (-g[i]).exp()) * u[i];
            }
            qa.quantize_pooled(pool, &g, b, self.inter);
            matmul(pool, &l.down, &qa, &mut o);
            self.conv(&mut o, b, &dynk, 1, &l.mlp_conv.base, 1);
            for i in 0..b * d {
                h[i] += o[i];
            }
        }
        // final norm, rows 1..b
        let n = b - 1;
        let mut out = h[d..].to_vec();
        for t in 0..n {
            rms_w(&mut out[t * d..(t + 1) * d], &self.norm, self.eps);
        }
        qa.quantize_pooled(pool, &out, n, d);
        let vocab = lm_head.n;
        let mut logits = vec![0f32; n * vocab];
        matmul(pool, lm_head, &qa, &mut logits);
        let mut hp = vec![0f32; n * self.rank];
        bf16_matmul(pool, &self.sel_proj, &out, n, &mut hp);
        // candidates
        let k = self.top_k.min(16);
        let mut cands = vec![[0u32; 16]; n];
        let mut unary = vec![[f32::NEG_INFINITY; 16]; n];
        let lp = SendPtr(logits.as_mut_ptr());
        let cp = std::sync::Mutex::new(&mut cands);
        let up = std::sync::Mutex::new(&mut unary);
        pool.run(n, |t| {
            let lp = lp;
            let row = unsafe { std::slice::from_raw_parts(lp.0.add(t * vocab), vocab) };
            let mut idx: Vec<u32> = (0..vocab as u32).collect();
            idx.select_nth_unstable_by(k - 1, |a, b| row[*b as usize].partial_cmp(&row[*a as usize]).unwrap());
            let mut c = [0u32; 16];
            let mut uu = [f32::NEG_INFINITY; 16];
            for j in 0..k {
                c[j] = idx[j];
                uu[j] = row[idx[j] as usize];
            }
            cp.lock().unwrap()[t] = c;
            up.lock().unwrap()[t] = uu;
        });
        // path walk: score(a,b) = U(b) + <A(a) * H(h_t), B(b)>
        let r = self.rank;
        let cb = |p: *const u16, tok: u32, j: usize| unsafe { bf16_to_f32(*p.add(tok as usize * r + j)) };
        let mut pred = anchor;
        let mut tokens = Vec::with_capacity(n);
        let mut qs = Vec::with_capacity(n);
        for t in 0..n {
            let mut gate = vec![0f32; r];
            for j in 0..r {
                gate[j] = cb(self.pred_cb, pred, j) * hp[t * r + j];
            }
            let mut sc = [f32::NEG_INFINITY; 16];
            for c in 0..k {
                let tok = cands[t][c];
                let mut s = 0f32;
                for j in 0..r {
                    s += gate[j] * cb(self.succ_cb, tok, j);
                }
                sc[c] = unary[t][c] + s;
            }
            let mut qrow = [0f32; 16];
            let pick = if temperature > 0.0 {
                let mx = sc[..k].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0f32;
                for c in 0..k {
                    qrow[c] = ((sc[c] - mx) / temperature).exp();
                    sum += qrow[c];
                }
                for c in 0..k {
                    qrow[c] /= sum;
                }
                let x = rng();
                let mut acc = 0f32;
                let mut chosen = k - 1;
                for c in 0..k {
                    acc += qrow[c];
                    if x < acc {
                        chosen = c;
                        break;
                    }
                }
                chosen
            } else {
                let mut best = 0;
                for c in 1..k {
                    if sc[c] > sc[best] {
                        best = c;
                    }
                }
                qrow[best] = 1.0;
                best
            };
            pred = cands[t][pick];
            tokens.push(pred);
            qs.push(qrow);
        }
        Draft { tokens, cands, q: qs }
    }

    pub fn save(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        w.write_all(&(self.ctx_len as u64).to_le_bytes())?;
        w.write_all(&(self.ctx_hi.max(self.ctx_len) as u64).to_le_bytes())?;
        let kvd = self.kv_heads * self.head_dim;
        let slots = if self.ctx_hi.max(self.ctx_len) <= self.cap { self.ctx_len } else { self.cap };
        w.write_all(&(slots as u64).to_le_bytes())?;
        for l in 0..self.ck.len() {
            for v in [&self.ck[l], &self.cv[l]] {
                w.write_all(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, slots * kvd * 2) })?;
            }
        }
        Ok(())
    }
    pub fn load_state(&mut self, r: &mut impl std::io::Read) -> std::io::Result<()> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b)?;
        let len = u64::from_le_bytes(b) as usize;
        r.read_exact(&mut b)?;
        let hi = u64::from_le_bytes(b) as usize;
        r.read_exact(&mut b)?;
        let slots = u64::from_le_bytes(b) as usize;
        if slots > self.cap {
            return Err(std::io::Error::other("bad drafter state"));
        }
        let kvd = self.kv_heads * self.head_dim;
        for l in 0..self.ck.len() {
            for v in [&mut self.ck[l], &mut self.cv[l]] {
                r.read_exact(unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, slots * kvd * 2) })?;
            }
        }
        self.ctx_len = len;
        self.ctx_hi = hi;
        Ok(())
    }
}
