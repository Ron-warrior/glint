//! Byte-level BPE tokenizer reading HF `tokenizer.json` (Muse Glimmer / o200k-style
//! split regex, 200k vocab, ranked merges, special tokens).

use fancy_regex::Regex;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Mutex;

pub struct Tokenizer {
    encoder: HashMap<Vec<u8>, u32>,
    decoder: Vec<Vec<u8>>,
    ranks: HashMap<(u32, u32), (u32, u32)>, // (a,b) -> (rank, merged id)
    specials: Vec<(String, u32)>,           // longest first
    special_ids: HashMap<u32, String>,
    split: Regex,
    cache: Mutex<HashMap<Vec<u8>, Vec<u32>>>,
}

fn bytes_to_unicode() -> (HashMap<char, u8>, [char; 256]) {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs: Vec<u32> = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut fwd = ['\0'; 256];
    let mut rev = HashMap::new();
    for (b, c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(*c).unwrap();
        fwd[*b as usize] = ch;
        rev.insert(ch, *b as u8);
    }
    (rev, fwd)
}

impl Tokenizer {
    pub fn from_file(path: &std::path::Path) -> Result<Tokenizer, String> {
        let v: Value = serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        Self::from_json(&v)
    }

    pub fn from_json(v: &Value) -> Result<Tokenizer, String> {
        let (rev, _) = bytes_to_unicode();
        let to_bytes = |s: &str| -> Vec<u8> { s.chars().map(|c| *rev.get(&c).unwrap_or(&b'?')).collect() };
        let model = &v["model"];
        let vocab = model["vocab"].as_object().ok_or("vocab")?;
        let mut encoder = HashMap::with_capacity(vocab.len());
        let mut max_id = 0u32;
        for (k, id) in vocab {
            let id = id.as_u64().unwrap() as u32;
            max_id = max_id.max(id);
            encoder.insert(to_bytes(k), id);
        }
        let mut specials = Vec::new();
        let mut special_ids = HashMap::new();
        for a in v["added_tokens"].as_array().ok_or("added_tokens")? {
            let id = a["id"].as_u64().unwrap() as u32;
            let s = a["content"].as_str().unwrap().to_string();
            max_id = max_id.max(id);
            special_ids.insert(id, s.clone());
            specials.push((s, id));
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let mut decoder = vec![Vec::new(); max_id as usize + 1];
        for (b, id) in &encoder {
            decoder[*id as usize] = b.clone();
        }
        for (id, s) in &special_ids {
            decoder[*id as usize] = s.as_bytes().to_vec();
        }
        let mut ranks = HashMap::new();
        for (r, m) in model["merges"].as_array().ok_or("merges")?.iter().enumerate() {
            let (a, b) = match m {
                Value::String(s) => {
                    let mut it = s.splitn(2, ' ');
                    (it.next().unwrap().to_string(), it.next().unwrap_or("").to_string())
                }
                Value::Array(x) => (x[0].as_str().unwrap().to_string(), x[1].as_str().unwrap().to_string()),
                _ => continue,
            };
            let (ab, bb) = (to_bytes(&a), to_bytes(&b));
            let mut cat = ab.clone();
            cat.extend_from_slice(&bb);
            if let (Some(&ia), Some(&ib), Some(&ic)) = (encoder.get(&ab), encoder.get(&bb), encoder.get(&cat)) {
                ranks.entry((ia, ib)).or_insert((r as u32, ic));
            }
        }
        let pat = v["pre_tokenizer"]["pretokenizers"]
            .as_array()
            .and_then(|a| a.iter().find(|p| p["type"] == "Split"))
            .and_then(|p| p["pattern"]["Regex"].as_str())
            .ok_or("split regex")?;
        let split = Regex::new(pat).map_err(|e| e.to_string())?;
        Ok(Tokenizer { encoder, decoder, ranks, specials, special_ids, split, cache: Mutex::new(HashMap::new()) })
    }

    pub fn vocab_size(&self) -> usize {
        self.decoder.len()
    }

    pub fn special(&self, s: &str) -> Option<u32> {
        self.specials.iter().find(|(x, _)| x == s).map(|(_, id)| *id)
    }

    /// Find a special token by its bare name (e.g. "eot" matches "<|eot|>" even
    /// if the stored form carries invisible characters).
    pub fn special_named(&self, name: &str) -> Option<u32> {
        let want = format!("|{name}|>");
        self.specials
            .iter()
            .find(|(x, _)| x.ends_with(&want) && x.starts_with('<') && x.len() <= want.len() + 4)
            .map(|(_, id)| *id)
    }

    pub fn special_text(&self, id: u32) -> Option<&str> {
        self.special_ids.get(&id).map(|s| s.as_str())
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special_ids.contains_key(&id)
    }

    /// Encode text; special-token strings in `text` are recognised.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // earliest special occurrence
            let mut best: Option<(usize, &str, u32)> = None;
            for (s, id) in &self.specials {
                if let Some(p) = rest.find(s.as_str()) {
                    if best.map_or(true, |(bp, bs, _)| p < bp || (p == bp && s.len() > bs.len())) {
                        best = Some((p, s, *id));
                    }
                }
            }
            match best {
                Some((p, s, id)) => {
                    self.encode_ordinary(&rest[..p], &mut out);
                    out.push(id);
                    rest = &rest[p + s.len()..];
                }
                None => {
                    self.encode_ordinary(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    pub fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        for m in self.split.find_iter(text) {
            let piece = match m {
                Ok(m) => m.as_str().as_bytes(),
                Err(_) => continue,
            };
            if let Some(&id) = self.encoder.get(piece) {
                out.push(id);
                continue;
            }
            if let Some(c) = self.cache.lock().unwrap().get(piece) {
                out.extend_from_slice(c);
                continue;
            }
            let ids = self.bpe(piece);
            out.extend_from_slice(&ids);
            let mut cache = self.cache.lock().unwrap();
            if cache.len() > 100_000 {
                cache.clear();
            }
            cache.insert(piece.to_vec(), ids);
        }
    }

    fn bpe(&self, piece: &[u8]) -> Vec<u32> {
        let mut ids: Vec<u32> = piece.iter().map(|b| self.encoder[&vec![*b]]).collect();
        loop {
            let mut best: Option<(u32, usize, u32)> = None;
            for i in 0..ids.len().saturating_sub(1) {
                if let Some(&(r, m)) = self.ranks.get(&(ids[i], ids[i + 1])) {
                    if best.map_or(true, |(br, _, _)| r < br) {
                        best = Some((r, i, m));
                    }
                }
            }
            match best {
                Some((_, i, m)) => {
                    ids[i] = m;
                    ids.remove(i + 1);
                }
                None => break,
            }
        }
        ids
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.decoder.get(id as usize).map(|v| v.as_slice()).unwrap_or(&[])
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut b = Vec::new();
        for &id in ids {
            b.extend_from_slice(self.token_bytes(id));
        }
        String::from_utf8_lossy(&b).into_owned()
    }
}

/// Incremental UTF-8 assembler for streaming token output.
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}
impl Utf8Stream {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let s = s.to_string();
                self.pending.clear();
                s
            }
            Err(e) => {
                let ok = e.valid_up_to();
                let s = String::from_utf8_lossy(&self.pending[..ok]).into_owned();
                if e.error_len().is_some() {
                    // invalid sequence: emit lossy and reset
                    let s2 = String::from_utf8_lossy(&self.pending).into_owned();
                    self.pending.clear();
                    return s2;
                }
                self.pending.drain(..ok);
                s
            }
        }
    }
}
