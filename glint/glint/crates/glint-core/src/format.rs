//! The `.glint` container: Meta's exact QAT INT4 codes, re-laid out so each
//! decoder layer is one contiguous, 64 KiB-aligned region that can be streamed
//! from flash with a single large read. No value is ever re-quantized: packed
//! codes, fp16 scales and fp16 fractional offsets are copied byte for byte.

use crate::config::Config;
use crate::safetensors::SafeTensors;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"GLINT001";
pub const REGION_ALIGN: u64 = 65536;
pub const TENSOR_ALIGN: u64 = 4096;

/// Q4 modules inside a decoder layer, in storage order.
pub const LAYER_Q4: [(&str, &str); 8] = [
    ("q", "self_attn.q_proj"),
    ("k", "self_attn.k_proj"),
    ("v", "self_attn.v_proj"),
    ("g", "self_attn.gate_proj"),
    ("o", "self_attn.o_proj"),
    ("mg", "mlp.gate_proj"),
    ("mu", "mlp.up_proj"),
    ("md", "mlp.down_proj"),
];
pub const LAYER_NORMS: [(&str, &str); 4] = [
    ("n_in", "input_layernorm"),
    ("n_pa", "post_attention_layernorm"),
    ("n_pf", "pre_feedforward_layernorm"),
    ("n_po", "post_feedforward_layernorm"),
];

#[derive(Clone, Debug)]
pub struct Entry {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub off: u64, // absolute
    pub len: u64,
}

#[derive(Clone, Debug)]
pub struct Region {
    pub off: u64,
    pub len: u64,
}

#[derive(Clone, Debug)]
pub struct Header {
    pub config: Config,
    pub tensors: BTreeMap<String, Entry>,
    pub layers: Vec<Region>,
    pub lm_head: Region,
    pub embed: Region,
}

fn align(x: u64, a: u64) -> u64 {
    x.div_ceil(a) * a
}

pub fn read_header(path: &Path) -> Result<Header, String> {
    use std::io::Read;
    let mut f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut head = [0u8; 16];
    f.read_exact(&mut head).map_err(|e| e.to_string())?;
    if &head[0..8] != MAGIC {
        return Err("not a .glint file".into());
    }
    let hlen = u64::from_le_bytes(head[8..16].try_into().unwrap()) as usize;
    let mut hb = vec![0u8; hlen];
    f.read_exact(&mut hb).map_err(|e| e.to_string())?;
    let v: Value = serde_json::from_slice(&hb).map_err(|e| e.to_string())?;
    let config = Config::from_hf(&v["config"])?;
    let mut tensors = BTreeMap::new();
    for (k, e) in v["tensors"].as_object().ok_or("tensors")? {
        tensors.insert(
            k.clone(),
            Entry {
                dtype: e["dtype"].as_str().unwrap().into(),
                shape: e["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect(),
                off: e["off"].as_u64().unwrap(),
                len: e["len"].as_u64().unwrap(),
            },
        );
    }
    let reg = |x: &Value| Region { off: x["off"].as_u64().unwrap(), len: x["len"].as_u64().unwrap() };
    Ok(Header {
        config,
        tensors,
        layers: v["layers"].as_array().ok_or("layers")?.iter().map(reg).collect(),
        lm_head: reg(&v["lm_head"]),
        embed: reg(&v["embed"]),
    })
}

/// One byte range to copy from a source shard into the `.glint` file.
#[derive(Clone, Debug)]
pub struct CopyOp {
    pub dst: u64,
    pub file: String,
    pub src_start: u64,
    pub src_end: u64,
}

pub struct Layout {
    pub header_bytes: Vec<u8>, // MAGIC + len + json, written at offset 0
    pub total_len: u64,
    pub copies: Vec<CopyOp>,
}

/// Parse a safetensors header blob (the bytes after the 8-byte length) into
/// tensor infos with absolute offsets.
pub fn parse_st_header(hjson: &[u8]) -> Result<BTreeMap<String, crate::safetensors::TensorInfo>, String> {
    let header: Value = serde_json::from_slice(hjson).map_err(|e| format!("header: {e}"))?;
    let base = 8 + hjson.len();
    let mut out = BTreeMap::new();
    for (k, v) in header.as_object().ok_or("bad header")? {
        if k == "__metadata__" {
            continue;
        }
        let off = v["data_offsets"].as_array().ok_or("offsets")?;
        out.insert(
            k.clone(),
            crate::safetensors::TensorInfo {
                dtype: v["dtype"].as_str().unwrap_or("").into(),
                shape: v["shape"].as_array().ok_or("shape")?.iter().map(|x| x.as_u64().unwrap() as usize).collect(),
                start: off[0].as_u64().unwrap() as usize + base,
                end: off[1].as_u64().unwrap() as usize + base,
            },
        );
    }
    Ok(out)
}

/// Plan the `.glint` layout from config.json, the index and each shard's tensor table.
pub fn plan_layout(
    cfg_v: &Value,
    idx: &Value,
    shards: &BTreeMap<String, BTreeMap<String, crate::safetensors::TensorInfo>>,
) -> Result<Layout, String> {
    let config = Config::from_hf(cfg_v)?;
    let wm = idx["weight_map"].as_object().ok_or("weight_map")?;
    let find = |name: &str| -> Result<(String, crate::safetensors::TensorInfo), String> {
        let file = wm.get(name).and_then(|x| x.as_str()).ok_or(format!("missing tensor {name}"))?;
        let st = shards.get(file).ok_or(format!("missing shard {file}"))?;
        Ok((file.to_string(), st.get(name).ok_or(format!("{name} not in {file}"))?.clone()))
    };
    let lm = "model.language_model";
    let q4 = |g: &str, h: &str| -> Vec<(String, String)> {
        ["packed", "scale", "offset"].iter().map(|s| (format!("{g}.{s}"), format!("{h}.weight_{s}"))).collect()
    };
    let mut regions: Vec<(String, Vec<(String, String)>)> = Vec::new();
    let mut emb = q4("embed", &format!("{lm}.embed_tokens"));
    emb.push(("norm".into(), format!("{lm}.norm.weight")));
    regions.push(("embed".into(), emb));
    for l in 0..config.layers {
        let mut v = Vec::new();
        for (g, h) in LAYER_Q4 {
            v.extend(q4(&format!("L{l}.{g}"), &format!("{lm}.layers.{l}.{h}")));
        }
        for (g, h) in LAYER_NORMS {
            v.push((format!("L{l}.{g}"), format!("{lm}.layers.{l}.{h}.weight")));
        }
        regions.push((format!("L{l}"), v));
    }
    regions.push(("lm_head".into(), q4("lm_head", "lm_head")));

    let mut tensors = serde_json::Map::new();
    let mut region_json: Vec<(String, Value)> = Vec::new();
    let mut cursor = 0u64;
    let mut rel: Vec<(u64, String, crate::safetensors::TensorInfo)> = Vec::new();
    for (rname, list) in &regions {
        cursor = align(cursor, REGION_ALIGN);
        let rstart = cursor;
        for (g, h) in list {
            let (file, ti) = find(h)?;
            cursor = align(cursor, TENSOR_ALIGN);
            let len = (ti.end - ti.start) as u64;
            tensors.insert(g.clone(), json!({"dtype": ti.dtype, "shape": ti.shape, "off": cursor, "len": len}));
            rel.push((cursor, file, ti));
            cursor += len;
        }
        cursor = align(cursor, REGION_ALIGN);
        region_json.push((rname.clone(), json!({"off": rstart, "len": cursor - rstart})));
    }
    let build = |data_start: u64| -> Value {
        let mut t = serde_json::Map::new();
        for (k, v) in &tensors {
            let mut v = v.clone();
            v["off"] = json!(v["off"].as_u64().unwrap() + data_start);
            t.insert(k.clone(), v);
        }
        let fix = |v: &Value| json!({"off": v["off"].as_u64().unwrap() + data_start, "len": v["len"]});
        let layers: Vec<Value> = region_json.iter().filter(|(n, _)| n.starts_with('L')).map(|(_, v)| fix(v)).collect();
        let get = |n: &str| fix(&region_json.iter().find(|(x, _)| x == n).unwrap().1);
        json!({
            "format": "glint/1",
            "source": "meta-models/Muse-Glimmer-1.5-30B-INT4 (exact QAT codes, unmodified)",
            "quant": {"weights": "fractional_q4 gs256 fp16 scale+offset", "activations": "int8 dynamic per-token symmetric", "kv_global": "fractional_q4 gs32"},
            "config": config.to_json(),
            "tensors": t, "layers": layers, "embed": get("embed"), "lm_head": get("lm_head"),
        })
    };
    let mut data_start = REGION_ALIGN;
    let header = loop {
        let h = serde_json::to_vec(&build(data_start)).unwrap();
        let need = align(16 + h.len() as u64, REGION_ALIGN);
        if need == data_start {
            break h;
        }
        data_start = need;
    };
    let mut header_bytes = Vec::with_capacity(16 + header.len());
    header_bytes.extend_from_slice(MAGIC);
    header_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    header_bytes.extend_from_slice(&header);
    let copies = rel
        .into_iter()
        .map(|(off, file, ti)| CopyOp { dst: data_start + off, file, src_start: ti.start as u64, src_end: ti.end as u64 })
        .collect();
    Ok(Layout { header_bytes, total_len: data_start + cursor, copies })
}

fn read_json(p: &Path) -> Result<Value, String> {
    serde_json::from_slice(&std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?).map_err(|e| e.to_string())
}

/// Convert Meta's `Muse-Glimmer-1.5-30B-INT4` safetensors directory into one `.glint` file.
pub fn convert(src_dir: &Path, out: &Path, mut progress: impl FnMut(&str)) -> Result<(), String> {
    let cfg_v = read_json(&src_dir.join("config.json"))?;
    let idx = read_json(&src_dir.join("model.safetensors.index.json"))?;
    let wm = idx["weight_map"].as_object().ok_or("weight_map")?;
    let mut shards: BTreeMap<String, SafeTensors> = BTreeMap::new();
    for (name, file) in wm {
        if name.contains("vision") {
            continue;
        }
        let file = file.as_str().unwrap();
        if !shards.contains_key(file) {
            progress(&format!("open {file}"));
            shards.insert(file.into(), SafeTensors::open(&src_dir.join(file))?);
        }
    }
    let tables = shards.iter().map(|(k, v)| (k.clone(), v.tensors.clone())).collect();
    let lay = plan_layout(&cfg_v, &idx, &tables)?;
    let mut f = File::create(out).map_err(|e| e.to_string())?;
    f.write_all(&lay.header_bytes).map_err(|e| e.to_string())?;
    f.set_len(lay.total_len).map_err(|e| e.to_string())?;
    for (i, c) in lay.copies.iter().enumerate() {
        let b = &shards[&c.file].map.as_slice()[c.src_start as usize..c.src_end as usize];
        f.seek(SeekFrom::Start(c.dst)).map_err(|e| e.to_string())?;
        f.write_all(b).map_err(|e| e.to_string())?;
        if i % 50 == 0 {
            progress(&format!("copied {}/{} tensors", i + 1, lay.copies.len()));
        }
    }
    f.sync_all().ok();
    progress(&format!("done: {} ({:.2} GB)", out.display(), lay.total_len as f64 / 1e9));
    Ok(())
}

/// Phone-side install without storing the 15 GB of shards: given config.json,
/// the index and each shard's raw header (`<shard>.header`, the bytes after the
/// 8-byte length), write the .glint header + size and return the byte ranges
/// the app must download (HTTP Range) into their destination offsets.
pub fn fetch_plan(meta_dir: &Path, out: &Path) -> Result<Layout, String> {
    let cfg_v = read_json(&meta_dir.join("config.json"))?;
    let idx = read_json(&meta_dir.join("model.safetensors.index.json"))?;
    let wm = idx["weight_map"].as_object().ok_or("weight_map")?;
    let mut tables = BTreeMap::new();
    for (name, file) in wm {
        if name.contains("vision") {
            continue;
        }
        let file = file.as_str().unwrap().to_string();
        if !tables.contains_key(&file) {
            let hb = std::fs::read(meta_dir.join(format!("{file}.header"))).map_err(|e| format!("{file}.header: {e}"))?;
            tables.insert(file, parse_st_header(&hb)?);
        }
    }
    let lay = plan_layout(&cfg_v, &idx, &tables)?;
    let mut f = std::fs::OpenOptions::new().create(true).write(true).open(out).map_err(|e| e.to_string())?;
    f.write_all(&lay.header_bytes).map_err(|e| e.to_string())?;
    f.set_len(lay.total_len).map_err(|e| e.to_string())?;
    Ok(lay)
}
