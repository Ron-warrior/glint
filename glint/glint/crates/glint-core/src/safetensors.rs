//! Minimal safetensors reader over mmap (used only by the converter).

use crate::mmap::Mmap;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: usize, // absolute byte offset in file
    pub end: usize,
}

pub struct SafeTensors {
    pub map: Mmap,
    pub tensors: BTreeMap<String, TensorInfo>,
}

impl SafeTensors {
    pub fn open(path: &Path) -> Result<SafeTensors, String> {
        let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let map = Mmap::open(&f).map_err(|e| e.to_string())?;
        let b = map.as_slice();
        if b.len() < 8 {
            return Err("file too small".into());
        }
        let hlen = u64::from_le_bytes(b[0..8].try_into().unwrap()) as usize;
        let header: Value =
            serde_json::from_slice(&b[8..8 + hlen]).map_err(|e| format!("header: {e}"))?;
        let base = 8 + hlen;
        let mut tensors = BTreeMap::new();
        for (k, v) in header.as_object().ok_or("bad header")? {
            if k == "__metadata__" {
                continue;
            }
            let dtype = v["dtype"].as_str().ok_or("dtype")?.to_string();
            let shape = v["shape"]
                .as_array()
                .ok_or("shape")?
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect();
            let off = v["data_offsets"].as_array().ok_or("offsets")?;
            let s = off[0].as_u64().unwrap() as usize + base;
            let e = off[1].as_u64().unwrap() as usize + base;
            tensors.insert(k.clone(), TensorInfo { dtype, shape, start: s, end: e });
        }
        Ok(SafeTensors { map, tensors })
    }
    pub fn bytes(&self, name: &str) -> Option<&[u8]> {
        let t = self.tensors.get(name)?;
        Some(&self.map.as_slice()[t.start..t.end])
    }
}
