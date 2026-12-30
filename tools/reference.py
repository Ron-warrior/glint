#!/usr/bin/env python3
"""Independent NumPy reference for Muse Glimmer 1.5 (text), written directly from
transformers' modeling_muse_glimmer.py + qat_quantization_spec.json, reading Meta's
INT4 safetensors (not the .glint file). Used to validate glint's Rust forward pass.

usage: reference.py <INT4 dir> <comma-separated token ids>   (needs Python 3 + NumPy)
"""
import json, sys, struct
import numpy as np

src, ids = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
cfg = json.load(open(f"{src}/config.json"))["text_config"]
wm = json.load(open(f"{src}/model.safetensors.index.json"))["weight_map"]
_maps = {}

def tensor(name):
    f = wm[name]
    if f not in _maps:
        raw = np.memmap(f"{src}/{f}", dtype=np.uint8, mode="r")
        hl = struct.unpack("<Q", bytes(raw[:8]))[0]
        _maps[f] = (raw, json.loads(bytes(raw[8:8 + hl])), 8 + hl)
    raw, hdr, base = _maps[f]
    t = hdr[name]; s, e = t["data_offsets"]
    b = raw[base + s: base + e]
    if t["dtype"] == "BF16":
        u = np.frombuffer(b, dtype=np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).reshape(t["shape"])
    dt = {"F16": np.float16, "U8": np.uint8, "F32": np.float32}[t["dtype"]]
    return np.frombuffer(b, dtype=dt).reshape(t["shape"])

def deq(prefix, rows=None):
    p = tensor(prefix + ".weight_packed"); sc = tensor(prefix + ".weight_scale").astype(np.float32)
    of = tensor(prefix + ".weight_offset").astype(np.float32)
    if rows is not None:
        p, sc, of = p[rows], sc[rows], of[rows]
    N = p.shape[0]; K = p.shape[1] * 2
    q = np.stack([p & 15, p >> 4], -1).reshape(N, K).astype(np.float32)
    return ((q.reshape(N, K // 256, 256) + of[..., None]) * sc[..., None]).reshape(N, K)

def fp16(x): return np.float32(np.float16(x))

def actq(x):  # dynamic per-token symmetric int8 fake-quant
    amax = np.abs(x).max(-1, keepdims=True)
    s = np.maximum(amax / 127.0, 2.0 ** -24).astype(np.float16).astype(np.float32)
    return np.clip(np.round(x / s), -127, 127) * s

def lin(x, w): return actq(x) @ w.T

def rms(x, eps): return x * np.power((x.astype(np.float64) ** 2).mean(-1, keepdims=True) + eps, -0.5).astype(np.float32)
def crms(x, w, eps): return x / np.sqrt((x.astype(np.float64) ** 2).mean(-1, keepdims=True) + eps).astype(np.float32) * (1 + w)

def kvq4(x):  # fractional q4, groups of 32 along head_dim
    sh = x.shape; g = x.reshape(*sh[:-1], sh[-1] // 32, 32)
    lo = g.min(-1, keepdims=True); hi = g.max(-1, keepdims=True)
    span = np.where(hi - lo > 0, hi - lo, np.abs(hi))
    sc = np.maximum(span / 15.0, 2.0 ** -24).astype(np.float16).astype(np.float32)
    of = (lo / sc).astype(np.float16).astype(np.float32)
    q = np.clip(np.round(g / sc - of), 0, 15)
    return ((q + of) * sc).reshape(sh)

T = len(ids); D = cfg["hidden_size"]; HD = cfg["head_dim"]; NH = cfg["num_attention_heads"]; NKV = cfg["num_key_value_heads"]
eps, peps = cfg["rms_norm_eps"], cfg["post_norm_eps"]
lm = "model.language_model"
x = rms(deq(f"{lm}.embed_tokens", np.array(ids)), eps)
pos = np.arange(T, dtype=np.float32)
inv = 1.0 / (500000.0 ** (np.arange(0, HD, 2, dtype=np.float32) / HD))
fr = pos[:, None] * inv[None]; emb = np.concatenate([fr, fr], -1); cos, sin = np.cos(emb), np.sin(emb)
def rope(t):  # t [T, H, HD]
    h = HD // 2; rot = np.concatenate([-t[..., h:], t[..., :h]], -1)
    return t * cos[:, None] + rot * sin[:, None]

for l in range(cfg["num_hidden_layers"]):
    P = f"{lm}.layers.{l}"
    nw = lambda n: tensor(f"{P}.{n}.weight")
    h = crms(x, nw("input_layernorm"), eps)
    q = lin(h, deq(f"{P}.self_attn.q_proj")).reshape(T, NH, HD)
    k = lin(h, deq(f"{P}.self_attn.k_proj")).reshape(T, NKV, HD)
    v = lin(h, deq(f"{P}.self_attn.v_proj")).reshape(T, NKV, HD)
    g = lin(h, deq(f"{P}.self_attn.gate_proj"))
    q = rms(q, eps) * cfg["qk_scale_factor"]; k = rms(k, eps)
    sliding = cfg["layer_types"][l] == "sliding_attention"
    if cfg["layer_rope_theta"][l]:
        q, k = rope(q), rope(k)
    if not sliding:
        k, v = kvq4(k), kvq4(v)
    else:  # bf16 cache
        bf = lambda a: ((a.view(np.uint32) + 0x7fff + ((a.view(np.uint32) >> 16) & 1)) & 0xffff0000).view(np.float32)
        k, v = bf(k.astype(np.float32)), bf(v.astype(np.float32))
    rep = NH // NKV
    kk = np.repeat(k, rep, axis=1); vv = np.repeat(v, rep, axis=1)
    s = np.einsum("thd,shd->hts", q, kk) / np.sqrt(HD)
    mask = np.tril(np.ones((T, T), bool))
    if sliding:
        mask &= (np.arange(T)[:, None] - np.arange(T)[None]) < cfg["sliding_window"]
    s = np.where(mask[None], s, -np.inf); s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
    a = np.einsum("hts,shd->thd", s, vv).reshape(T, NH * HD)
    a = a * (1 / (1 + np.exp(-g)))
    x = x + crms(lin(a, deq(f"{P}.self_attn.o_proj")), nw("post_attention_layernorm"), peps)
    h = crms(x, nw("pre_feedforward_layernorm"), eps)
    gt = lin(h, deq(f"{P}.mlp.gate_proj")); up = lin(h, deq(f"{P}.mlp.up_proj"))
    m = gt / (1 + np.exp(-gt)) * up
    x = x + crms(lin(m, deq(f"{P}.mlp.down_proj")), nw("post_feedforward_layernorm"), peps)
    print(f"layer {l} done |x|={np.abs(x).mean():.4f} per-token " + " ".join(f"{v:.4f}" for v in np.abs(x).mean(-1)), file=sys.stderr, flush=True)
    if l + 1 == int(__import__("os").environ.get("REF_LAYERS", "999")): sys.exit(0)

x = rms(x, eps) * tensor(f"{lm}.norm.weight")
V = cfg["vocab_size"]; xa = actq(x)
logits = np.concatenate([xa @ deq("lm_head", np.arange(i, min(i + 16384, V))).T for i in range(0, V, 16384)], -1)
c = cfg["final_logit_softcapping"]; logits = c * np.tanh(logits * cfg["output_multiplier"] / c)
for p in range(T):
    top = np.argsort(-logits[p])[:5]
    print(f"pos {p}: " + "  ".join(f"{i}={logits[p, i]:.3f}" for i in top))
