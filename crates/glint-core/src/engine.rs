//! Generation loop with lossless speculative decoding.
//!
//! On a phone the 30B model is bound by how fast weights stream from flash, not
//! by arithmetic, so one weight pass can score many tokens for nearly the same
//! cost as one. Each step feeds the sampled token plus up to `draft` guessed
//! continuations; a guess is kept only if the target model, sampling normally,
//! produces exactly that token. The output distribution is therefore identical
//! to plain sampling — speculation changes speed, never the model's answer.

use crate::chat::{self, ChatOptions, Event, Message, OutputParser, Specials};
use crate::model::{KvCache, Model};
use crate::q4::MAX_T;
use crate::sampler::{Sampler, SamplerCfg};
use crate::tokenizer::{Tokenizer, Utf8Stream};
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
}
impl Stats {
    pub fn tok_per_sec(&self) -> f64 {
        if self.gen_secs > 0.0 { self.gen_tokens as f64 / self.gen_secs } else { 0.0 }
    }
}

pub struct GenParams {
    pub max_new: usize,
    pub sampler: SamplerCfg,
}

/// Propose a continuation by finding the most recent earlier occurrence of the
/// context's last n-gram (n = 4..1) and copying what followed it.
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
        Engine { model, tok, sp, kv, ctx: Vec::new(), stop_ids, draft_max: 8 }
    }

    pub fn render(&self, msgs: &[Message], opt: &ChatOptions) -> Vec<u32> {
        self.tok.encode(&chat::render(&self.sp, msgs, opt))
    }

    /// Bring the KV cache to `prompt[..len-1]`-plus-last and return logits of the last token.
    fn prefill(&mut self, prompt: &[u32], stats: &mut Stats, on_progress: &mut dyn FnMut(usize, usize)) -> Vec<f32> {
        let mut common = self.ctx.iter().zip(prompt.iter()).take_while(|(a, b)| a == b).count();
        if common >= prompt.len() {
            common = prompt.len() - 1;
        }
        self.kv.truncate(common);
        self.ctx.truncate(common);
        stats.reused_tokens = common;
        let t0 = Instant::now();
        let mut pos = common;
        let mut logits = Vec::new();
        while pos < prompt.len() {
            let end = (pos + MAX_T).min(prompt.len());
            let last = end == prompt.len();
            let f = self.model.forward(&prompt[pos..end], &mut self.kv, if last { 1 } else { 0 });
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
        let prompt = self.render(msgs, opt);
        let mut stats = Stats { prompt_tokens: prompt.len(), ..Default::default() };
        let vocab = self.model.cfg.vocab;
        let mut logits = self.prefill(&prompt, &mut stats, on_prefill);
        let mut sampler = Sampler::new(params.sampler.clone());
        let mut parser = OutputParser::new(&self.sp);
        let mut utf8 = Utf8Stream::default();
        let t0 = Instant::now();
        let mut next = sampler.sample(&logits[..vocab]);
        'outer: loop {
            // emit `next`
            if self.emit_token(next, &mut parser, &mut utf8, &mut stats, emit) {
                break;
            }
            stats.gen_tokens += 1;
            stats.gen_secs = t0.elapsed().as_secs_f64();
            if stats.gen_tokens >= params.max_new || cancel.load(Ordering::Relaxed) {
                break;
            }
            if self.kv.len + 1 + self.draft_max >= self.kv.max_ctx {
                break;
            }
            // draft and verify in one pass
            let mut probe = self.ctx.clone();
            probe.push(next);
            let draft = lookup_draft(&probe, self.draft_max);
            let mut input = vec![next];
            input.extend_from_slice(&draft);
            let base = self.kv.len;
            let f = self.model.forward(&input, &mut self.kv, input.len());
            stats.passes += 1;
            stats.drafted += draft.len();
            self.ctx.push(next);
            let mut accepted = 0;
            let mut sampled = 0u32;
            for i in 0..input.len() {
                let s = sampler.sample(&f.logits[i * vocab..(i + 1) * vocab]);
                if i < draft.len() && s == draft[i] {
                    accepted += 1;
                    // a drafted token is now a real output token
                    if self.emit_token(s, &mut parser, &mut utf8, &mut stats, emit) {
                        self.ctx.push(s);
                        self.kv.truncate(base + 1 + accepted);
                        break 'outer;
                    }
                    self.ctx.push(s);
                    stats.gen_tokens += 1;
                    if stats.gen_tokens >= params.max_new {
                        self.kv.truncate(base + 1 + accepted);
                        break 'outer;
                    }
                } else {
                    sampled = s;
                    break;
                }
            }
            stats.accepted += accepted;
            self.kv.truncate(base + 1 + accepted);
            logits.clear();
            next = sampled;
        }
        stats.gen_secs = t0.elapsed().as_secs_f64();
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
