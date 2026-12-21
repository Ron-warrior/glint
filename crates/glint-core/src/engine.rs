//! Generation loop with lossless speculative decoding.
//!
//! On a phone the 30B model is bound by how fast weights stream from flash, not
//! by arithmetic, so one weight pass can score many tokens for nearly the same
//! cost as one. Each step feeds the sampled token plus up to `draft` guessed
//! continuations; a guess is kept only if the target model, sampling normally,
//! produces exactly that token. The output distribution is therefore identical
//! to plain sampling — speculation changes speed, never the model's answer.

use crate::chat::{self, ChatOptions, Event, Message, OutputParser, Specials};
use crate::draft::{Drafter, BLOCK};
use crate::model::{KvCache, Model};
use crate::q4::MAX_T;
use crate::sampler::{Sampler, SamplerCfg};
use crate::tokenizer::{Tokenizer, Utf8Stream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub struct Engine {
    pub model: Model,
    pub tok: Tokenizer,
    pub sp: Specials,
    pub kv: KvCache,
    pub ctx: Vec<u32>, // tokens currently in the KV cache
    stop_ids: Vec<u32>,
    pub draft_max: usize,
    pub drafter: Option<Drafter>,
    /// conversation whose state is in the KV cache; others are parked on disk
    pub session: String,
    pub session_dir: Option<PathBuf>,
    /// the last reply exactly as generated, so the next turn's prompt can reuse
    /// its tokens (and the cache) instead of re-reading it
    last_reply: Option<LastReply>,
}

struct LastReply {
    reasoning: String,
    content: String,
    tokens: Vec<u32>, // everything generated after "<|start|>assistant", without the final <|eot|>
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub prompt_tokens: usize,
    pub reused_tokens: usize,
    pub prefill_secs: f64,
    pub gen_tokens: usize,
    pub gen_secs: f64,
    pub passes: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// time inside target forward passes / waiting on flash / in the drafter
    pub fwd_secs: f64,
    pub io_wait_secs: f64,
    pub draft_secs: f64,
}
impl Stats {
    pub fn tok_per_sec(&self) -> f64 {
        if self.gen_secs > 0.0 { self.gen_tokens as f64 / self.gen_secs } else { 0.0 }
    }
    /// tokens produced per target weight pass
    pub fn per_pass(&self) -> f64 {
        if self.passes > 0 { (self.accepted + self.passes) as f64 / self.passes as f64 } else { 0.0 }
    }
}

pub struct GenParams {
    pub max_new: usize,
    pub sampler: SamplerCfg,
}

/// Fallback drafter: copy what followed the most recent earlier occurrence of
/// the context's last n-gram (n = 4..1).
pub fn lookup_draft(ctx: &[u32], max: usize) -> Vec<u32> {
    if max == 0 || ctx.len() < 2 {
        return Vec::new();
    }
    for n in (1..=4usize).rev() {
        if ctx.len() <= n {
            continue;
        }
        let tail = &ctx[ctx.len() - n..];
        let lo = ctx.len().saturating_sub(8192);
        let mut i = ctx.len() - n;
        while i > lo {
            i -= 1;
            if &ctx[i..i + n] == tail {
                let s = i + n;
                let e = (s + max).min(ctx.len() - n);
                if e > s && (n >= 2 || e - s >= 2) {
                    return ctx[s..e].to_vec();
                }
                break;
            }
        }
    }
    Vec::new()
}

fn sanitize(id: &str) -> String {
    id.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_').take(64).collect()
}

impl Engine {
    pub fn new(model: Model, tok: Tokenizer, max_ctx: usize) -> Engine {
        let sp = Specials::from_tokenizer(&tok);
        let kv = KvCache::new(&model.cfg, max_ctx);
        let mut stop_ids: Vec<u32> = vec![];
        for n in ["eot", "end_of_text"] {
            if let Some(id) = tok.special_named(n) {
                stop_ids.push(id);
            }
        }
        Engine { model, tok, sp, kv, ctx: Vec::new(), stop_ids, draft_max: 15, drafter: None, session: String::new(), session_dir: None, last_reply: None }
    }

    pub fn attach_drafter(&mut self, d: Drafter) {
        self.model.taps = d.target_layers.clone();
        // the drafter needs features for everything already in the cache
        self.kv.clear();
        self.ctx.clear();
        self.drafter = Some(d);
    }

    pub fn render(&self, msgs: &[Message], opt: &ChatOptions) -> Vec<u32> {
        let mut out = Vec::new();
        let eot = self.tok.special_named("eot");
        for (mi, text) in chat::render_parts(&self.sp, msgs, opt) {
            if let (Some(i), Some(last), Some(eot)) = (mi, &self.last_reply, eot) {
                let m = &msgs[i];
                if m.role == "assistant" && m.content == last.content && m.reasoning == last.reasoning && !last.tokens.is_empty() {
                    out.extend(self.tok.encode(&format!("{}assistant", self.sp.start)));
                    out.extend_from_slice(&last.tokens);
                    out.push(eot);
                    continue;
                }
            }
            out.extend(self.tok.encode(&text));
        }
        out
    }

    // ---------------------------------------------------------------- sessions
    fn session_path(&self, id: &str) -> Option<PathBuf> {
        self.session_dir.as_ref().map(|d| d.join(format!("{}.kv", sanitize(id))))
    }

    /// Park the current conversation's cache on disk and restore `id`'s, so
    /// switching between chats doesn't re-read the whole history.
    pub fn switch_session(&mut self, id: &str) {
        if id == self.session || self.session_dir.is_none() {
            self.session = id.to_string();
            return;
        }
        if !self.session.is_empty() && self.ctx.len() > 64 {
            if let Some(p) = self.session_path(&self.session.clone()) {
                let _ = self.save_state(&p);
            }
        }
        self.session = id.to_string();
        let restored = self.session_path(id).map(|p| self.load_state(&p).is_ok()).unwrap_or(false);
        if !restored {
            // keep the current cache: the shared system prompt prefix still matches
        }
    }

    pub fn forget_session(&mut self, id: &str) {
        if let Some(p) = self.session_path(id) {
            let _ = std::fs::remove_file(p);
        }
    }

    fn save_state(&self, p: &Path) -> std::io::Result<()> {
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d)?;
        }
        let tmp = p.with_extension("tmp");
        let mut w = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&tmp)?);
        use std::io::Write;
        w.write_all(b"GLKV0001")?;
        w.write_all(&(self.ctx.len() as u64).to_le_bytes())?;
        for t in &self.ctx {
            w.write_all(&t.to_le_bytes())?;
        }
        self.kv.save(&mut w)?;
        w.write_all(&[self.drafter.is_some() as u8])?;
        if let Some(d) = &self.drafter {
            d.save(&mut w)?;
        }
        w.flush()?;
        drop(w);
        std::fs::rename(tmp, p)?;
        // keep only the 8 most recently used chats parked on disk
        if let Some(dir) = p.parent() {
            let mut files: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(dir)?
                .filter_map(|e| e.ok())
                .filter(|e| e.path().extension().map(|x| x == "kv").unwrap_or(false))
                .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
                .collect();
            files.sort_by(|a, b| b.0.cmp(&a.0));
            for (_, f) in files.into_iter().skip(8) {
                let _ = std::fs::remove_file(f);
            }
        }
        Ok(())
    }

    fn load_state(&mut self, p: &Path) -> std::io::Result<()> {
        use std::io::Read;
        let mut r = std::io::BufReader::with_capacity(8 << 20, std::fs::File::open(p)?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != b"GLKV0001" {
            return Err(std::io::Error::other("bad session file"));
        }
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b8)?;
        let n = u64::from_le_bytes(b8) as usize;
        let mut ctx = vec![0u32; n];
        for t in ctx.iter_mut() {
            let mut b4 = [0u8; 4];
            r.read_exact(&mut b4)?;
            *t = u32::from_le_bytes(b4);
        }
        let res = (|| -> std::io::Result<()> {
            self.kv.load(&mut r)?;
            let mut f = [0u8; 1];
            r.read_exact(&mut f)?;
            match (&mut self.drafter, f[0]) {
                (Some(d), 1) => d.load_state(&mut r)?,
                (Some(d), _) => d.clear(),
                _ => {}
            }
            Ok(())
        })();
        if res.is_err() {
            self.kv.clear();
            self.ctx.clear();
            if let Some(d) = &mut self.drafter {
                d.clear();
            }
            return res;
        }
        self.ctx = ctx;
        Ok(())
    }

    // ----------------------------------------------------------------- prefill
    fn rewind(&mut self, len: usize) -> usize {
        let mut len = len.min(self.ctx.len());
        let drafter_ok = self.drafter.as_ref().map(|d| d.can_rewind_to(len)).unwrap_or(true);
        if !self.kv.can_rewind_to(len) || !drafter_ok {
            len = 0;
            self.kv.clear();
            if let Some(d) = &mut self.drafter {
                d.clear();
            }
        }
        self.kv.truncate(len);
        if let Some(d) = &mut self.drafter {
            d.truncate(len);
        }
        self.ctx.truncate(len);
        len
    }

    /// Bring the KV cache to the prompt and return logits of its last token.
    fn prefill(&mut self, prompt: &[u32], stats: &mut Stats, on_progress: &mut dyn FnMut(usize, usize)) -> Vec<f32> {
        let mut common = self.ctx.iter().zip(prompt.iter()).take_while(|(a, b)| a == b).count();
        if common >= prompt.len() {
            common = prompt.len() - 1;
        }
        let common = self.rewind(common);
        stats.reused_tokens = common;
        let t0 = Instant::now();
        let mut pos = common;
        let mut logits = Vec::new();
        while pos < prompt.len() {
            let end = (pos + MAX_T).min(prompt.len());
            let last = end == prompt.len();
            let f = self.model.forward(&prompt[pos..end], &mut self.kv, if last { 1 } else { 0 });
            if let Some(d) = &mut self.drafter {
                d.add_context(&self.model.pool, &f.taps, end - pos);
            }
            self.ctx.extend_from_slice(&prompt[pos..end]);
            pos = end;
            on_progress(pos - common, prompt.len() - common);
            if last {
                logits = f.logits;
            }
        }
        stats.prefill_secs = t0.elapsed().as_secs_f64();
        logits
    }

    /// Generate a chat reply. `emit` receives parsed channel events; return
    /// false from it (or set `cancel`) to stop early.
    pub fn chat(
        &mut self,
        msgs: &[Message],
        opt: &ChatOptions,
        params: &GenParams,
        cancel: &AtomicBool,
        on_prefill: &mut dyn FnMut(usize, usize),
        emit: &mut dyn FnMut(&Event, &Stats) -> bool,
    ) -> Stats {
        crate::cpu::pin_current_to_big();
        let prompt = self.render(msgs, opt);
        let mut stats = Stats { prompt_tokens: prompt.len(), ..Default::default() };
        let vocab = self.model.cfg.vocab;
        let wait0 = self.model.store.wait_ns.load(Ordering::Relaxed);
        let fwd0 = self.model.fwd_ns.load(Ordering::Relaxed);
        let logits = self.prefill(&prompt, &mut stats, on_prefill);
        let mut sampler = Sampler::new(params.sampler.clone());
        let mut parser = OutputParser::new(&self.sp);
        if !opt.think {
            parser.start_in("user");
        }
        let mut utf8 = Utf8Stream::default();
        let t0 = Instant::now();
        let mut next = sampler.sample(&logits[..vocab]);
        let lm_head = self.model.store.lm_head();
        let tail = if opt.think { 0 } else { self.tok.encode(&format!(" to=user{}", self.sp.message)).len() };
        let gen_start = prompt.len() - tail;
        let mut said_r = String::new();
        let mut said_c = String::new();
        let mut emit = |e: &Event, s: &Stats| -> bool {
            if let Event::Text { channel, text } = e {
                if channel == "self" {
                    said_r.push_str(text);
                } else if channel == "user" {
                    said_c.push_str(text);
                }
            }
            emit(e, s)
        };
        let emit = &mut emit;
        loop {
            if self.emit_token(next, &mut parser, &mut utf8, &mut stats, emit) {
                break;
            }
            stats.gen_tokens += 1;
            stats.gen_secs = t0.elapsed().as_secs_f64();
            if stats.gen_tokens >= params.max_new || cancel.load(Ordering::Relaxed) {
                break;
            }
            if self.kv.len + 1 + BLOCK >= self.kv.max_ctx {
                break;
            }
            // ---- draft
            let td = Instant::now();
            let budget = self.draft_max.min(BLOCK - 1);
            let (draft, qrows): (Vec<u32>, Option<crate::draft::Draft>) = match &self.drafter {
                Some(d) if budget > 0 => {
                    let model = &self.model;
                    let embed = |t: u32, out: &mut [f32]| model.embed_raw(t, out);
                    let temp = if sampler.greedy() { 0.0 } else { sampler.cfg.temperature };
                    let mut rng = || sampler.uniform();
                    let dr = d.draft(&model.pool, next, &embed, &lm_head, temp, &mut rng);
                    (dr.tokens[..budget].to_vec(), Some(dr))
                }
                _ => {
                    let mut probe = self.ctx.clone();
                    probe.push(next);
                    (lookup_draft(&probe, budget), None)
                }
            };
            stats.draft_secs += td.elapsed().as_secs_f64();
            // ---- verify all of them in one weight pass
            let mut input = vec![next];
            input.extend_from_slice(&draft);
            let base = self.kv.len;
            let f = self.model.forward(&input, &mut self.kv, input.len());
            stats.passes += 1;
            stats.drafted += draft.len();
            self.ctx.push(next);
            let mut accepted = 0;
            let mut follow = 0u32;
            let mut stop = false;
            for i in 0..input.len() {
                let row = &f.logits[i * vocab..(i + 1) * vocab];
                let (ok, tok) = if i < draft.len() {
                    match &qrows {
                        // lossless rejection sampling against the drafter's own distribution
                        Some(dr) if !sampler.greedy() => {
                            let p = sampler.dist(row);
                            let d = draft[i];
                            let pd = p.iter().find(|x| x.0 == d).map(|x| x.1).unwrap_or(0.0);
                            let ci = dr.cands[i].iter().position(|&c| c == d).unwrap_or(0);
                            let qd = dr.q[i][ci].max(1e-12);
                            if sampler.uniform() * qd < pd {
                                (true, d)
                            } else {
                                let mut resid: Vec<(u32, f32)> = p
                                    .iter()
                                    .map(|&(t, pt)| {
                                        let qt = dr.cands[i].iter().position(|&c| c == t).map(|j| dr.q[i][j]).unwrap_or(0.0);
                                        (t, (pt - qt).max(0.0))
                                    })
                                    .filter(|x| x.1 > 0.0)
                                    .collect();
                                if resid.is_empty() {
                                    resid = p;
                                }
                                (false, sampler.pick(&resid))
                            }
                        }
                        _ => {
                            // greedy, or the n-gram drafter (deterministic proposal)
                            let s = sampler.sample(row);
                            (s == draft[i], s)
                        }
                    }
                } else {
                    (false, sampler.sample(row))
                };
                if ok {
                    accepted += 1;
                    self.ctx.push(tok);
                    if self.emit_token(tok, &mut parser, &mut utf8, &mut stats, emit) {
                        stop = true;
                        break;
                    }
                    stats.gen_tokens += 1;
                    if stats.gen_tokens >= params.max_new {
                        stop = true;
                        break;
                    }
                } else {
                    follow = tok;
                    break;
                }
            }
            stats.accepted += accepted;
            self.kv.truncate(base + 1 + accepted);
            if let Some(d) = &mut self.drafter {
                let nt = self.model.taps.len() * self.model.cfg.hidden;
                d.add_context(&self.model.pool, &f.taps[..(1 + accepted) * nt], 1 + accepted);
            }
            if stop {
                break;
            }
            next = follow;
        }
        stats.gen_secs = t0.elapsed().as_secs_f64();
        let tokens = self.ctx.get(gen_start..).map(|t| t.to_vec()).unwrap_or_default();
        self.last_reply = Some(LastReply { reasoning: said_r, content: said_c, tokens });
        stats.io_wait_secs = (self.model.store.wait_ns.load(Ordering::Relaxed) - wait0) as f64 / 1e9;
        stats.fwd_secs = (self.model.fwd_ns.load(Ordering::Relaxed) - fwd0) as f64 / 1e9;
        stats
    }

    /// Returns true when generation must stop.
    fn emit_token(
        &self,
        id: u32,
        parser: &mut OutputParser,
        utf8: &mut Utf8Stream,
        stats: &mut Stats,
        emit: &mut dyn FnMut(&Event, &Stats) -> bool,
    ) -> bool {
        let special = self.tok.is_special(id);
        let text = if special { self.tok.special_text(id).unwrap_or("").to_string() } else { utf8.push(self.tok.token_bytes(id)) };
        let mut stop = self.stop_ids.contains(&id);
        for e in parser.feed(&text, special) {
            if e == Event::End {
                stop = true;
            }
            if !emit(&e, stats) {
                stop = true;
            }
        }
        stop
    }
}
