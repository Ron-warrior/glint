//! Minimal local HTTP server (no dependencies): OpenAI-compatible
//! `/v1/chat/completions` with SSE streaming, plus `/v1/status` for the app.

use crate::{chat_options, load_engine, Opts};
use glint_core::chat::{Event, Message};
use glint_core::engine::{Engine, GenParams, Stats};
use glint_core::sampler::SamplerCfg;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

struct State {
    engine: Mutex<Option<Engine>>,
    status: Mutex<Value>,
    cancel: AtomicBool,
    opts: Opts,
}

pub fn serve(o: Opts) {
    let addr = format!("{}:{}", o.host, o.port);
    // A restart starts the new engine while the old one may still be exiting:
    // retry the bind for a few seconds before giving up.
    let listener = {
        let mut last = None;
        let mut got = None;
        for _ in 0..50 {
            match TcpListener::bind(&addr) {
                Ok(l) => {
                    got = Some(l);
                    break;
                }
                Err(e) => {
                    last = Some(e);
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
            }
        }
        match got {
            Some(l) => l,
            None => {
                eprintln!("bind {addr}: {}", last.unwrap());
                std::process::exit(1)
            }
        }
    };
    eprintln!("[glint] listening on http://{addr}");
    let st = Arc::new(State {
        engine: Mutex::new(None),
        status: Mutex::new(json!({"state": "loading", "log": []})),
        cancel: AtomicBool::new(false),
        opts: o,
    });
    {
        let st = st.clone();
        std::thread::spawn(move || {
            let mut log = |m: &str| {
                eprintln!("[glint] {m}");
                let mut s = st.status.lock().unwrap();
                s["message"] = json!(m);
                if let Some(a) = s["log"].as_array_mut() {
                    a.push(json!(m));
                    if a.len() > 50 {
                        a.remove(0);
                    }
                }
            };
            match load_engine(&st.opts, &mut log) {
                Ok(e) => {
                    let mut s = st.status.lock().unwrap();
                    s["state"] = json!("ready");
                    s["plan"] = plan_json(&e);
                    drop(s);
                    *st.engine.lock().unwrap() = Some(e);
                    spawn_watchdog(st.clone());
                }
                Err(err) => {
                    let mut s = st.status.lock().unwrap();
                    s["state"] = json!("error");
                    s["message"] = json!(err);
                }
            }
        });
    }
    for conn in listener.incoming() {
        let Ok(c) = conn else { continue };
        let st = st.clone();
        std::thread::spawn(move || {
            let _ = handle(c, st);
        });
    }
}

fn reason_phrase(code: u16) -> &'static str {
    match code {
        200 => "OK",
        202 => "Accepted",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        503 => "Service Unavailable",
        _ => "OK",
    }
}

fn respond(c: &mut TcpStream, code: u16, body: &Value) -> std::io::Result<()> {
    let b = body.to_string();
    write!(
        c,
        "HTTP/1.1 {code} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{b}",
        reason_phrase(code),
        b.len()
    )
}

fn handle(mut c: TcpStream, sta: Arc<State>) -> std::io::Result<()> {
    let st: &State = &sta;
    let mut r = BufReader::new(c.try_clone()?);
    let mut line = String::new();
    r.read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").split('?').next().unwrap_or("").to_string();
    let mut len = 0usize;
    loop {
        let mut h = String::new();
        r.read_line(&mut h)?;
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body)?;
    match (method.as_str(), path.as_str()) {
        ("OPTIONS", _) => write!(c, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST\r\nConnection: close\r\n\r\n"),
        ("GET", "/v1/status") | ("GET", "/status") => {
            let mut s = st.status.lock().unwrap().clone();
            let m = glint_core::diag::memory();
            s["live"] = json!({
                "available_gb": m["available_gb"], "engine_swapped_gb": m["engine_swapped_gb"],
                "flash_swap_gb": m["flash_swap_gb"], "gpu_share": glint_core::gpu::share(),
            });
            respond(&mut c, 200, &s)
        }
        ("GET", "/v1/diag") => respond(&mut c, 200, &glint_core::diag::system()),
        ("POST", "/v1/tune") => {
            {
                let mut s = st.status.lock().unwrap();
                if s["tune"]["state"] == "running" {
                    return respond(&mut c, 409, &json!({"error": "already running"}));
                }
                s["tune"] = json!({"state": "running", "log": []});
            }
            let sta2 = sta.clone();
            std::thread::spawn(move || run_tune(sta2));
            respond(&mut c, 202, &json!({"ok": true}))
        }
        ("GET", "/health") | ("GET", "/v1/health") => respond(&mut c, 200, &json!({"ok": true, "state": st.status.lock().unwrap()["state"]})),
        ("GET", "/v1/models") => respond(&mut c, 200, &json!({"object":"list","data":[{"id":"glimmer_1_5","object":"model","owned_by":"meta"}]})),
        ("POST", "/v1/forget") => {
            let v: Value = serde_json::from_slice(&body).unwrap_or(json!({}));
            if let (Some(id), Ok(mut g)) = (v["session"].as_str(), st.engine.lock()) {
                if let Some(e) = g.as_mut() {
                    e.forget_session(id);
                }
            }
            respond(&mut c, 200, &json!({"ok": true}))
        }
        ("POST", "/v1/cancel") => {
            st.cancel.store(true, Ordering::Relaxed);
            respond(&mut c, 200, &json!({"ok": true}))
        }
        ("POST", "/v1/chat/completions") => chat(c, st, &body),
        _ => respond(&mut c, 404, &json!({"error": "not found"})),
    }
}

/// Request fields the server understands from an OpenAI-style chat request.
struct ChatReq {
    msgs: Vec<Message>,
    stream: bool,
    effort: String,
    sampler: SamplerCfg,
    max_new: usize,
    stops: Vec<String>,
    session: Option<String>,
}

fn parse_messages(req: &Value) -> Vec<Message> {
    req["messages"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|m| Message {
                    role: m["role"].as_str().unwrap_or("user").into(),
                    content: match &m["content"] {
                        Value::String(s) => s.clone(),
                        Value::Array(parts) => parts.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join(""),
                        _ => String::new(),
                    },
                    reasoning: m["reasoning_content"].as_str().or(m["reasoning"].as_str()).unwrap_or("").to_string(),
                })
                .collect()
        })
        .unwrap_or_default()
}

/// `stop` may be one string or an array of up to four strings. Empty ones are ignored.
fn parse_stops(v: &Value) -> Vec<String> {
    let mut out = Vec::new();
    match v {
        Value::String(s) => {
            if !s.is_empty() {
                out.push(s.clone());
            }
        }
        Value::Array(items) => {
            for item in items {
                if let Some(s) = item.as_str() {
                    if !s.is_empty() {
                        out.push(s.to_string());
                    }
                }
            }
        }
        _ => {}
    }
    out.truncate(16);
    out
}

fn parse_chat_request(body: &[u8], default_effort: &str, default_sampler: &SamplerCfg) -> Result<ChatReq, String> {
    let req: Value = serde_json::from_slice(body).map_err(|e| e.to_string())?;
    if !req.is_object() {
        return Err("request body must be a JSON object".into());
    }
    let mut sampler = default_sampler.clone();
    if let Some(t) = req["temperature"].as_f64() {
        sampler.temperature = t as f32;
    }
    if let Some(t) = req["top_p"].as_f64() {
        sampler.top_p = t as f32;
    }
    let max_new = req["max_completion_tokens"]
        .as_u64()
        .or_else(|| req["max_tokens"].as_u64())
        .unwrap_or(8192)
        .max(1) as usize;
    Ok(ChatReq {
        msgs: parse_messages(&req),
        stream: req["stream"].as_bool().unwrap_or(false),
        effort: req["reasoning_effort"].as_str().unwrap_or(default_effort).to_string(),
        sampler,
        max_new,
        stops: parse_stops(&req["stop"]),
        session: req["glint_session"].as_str().or(req["user"].as_str()).map(|s| s.to_string()),
    })
}

/// Finds the first place any stop string begins in `text`.
fn earliest_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops.iter().filter_map(|stop| text.find(stop.as_str())).min()
}

/// Trims streamed answer text at the first stop sequence. Text that might be the
/// start of a stop sequence is held back until the next piece arrives.
struct StopFilter {
    stops: Vec<String>,
    pending: String,
    out: String,
    hit: bool,
}

impl StopFilter {
    fn new(stops: &[String]) -> Self {
        StopFilter {
            stops: stops.iter().filter(|s| !s.is_empty()).cloned().collect(),
            pending: String::new(),
            out: String::new(),
            hit: false,
        }
    }

    fn max_len(&self) -> usize {
        self.stops.iter().map(|s| s.len()).max().unwrap_or(0)
    }

    fn hit(&self) -> bool {
        self.hit
    }

    /// Everything emitted so far (the answer without the stop sequence).
    fn text(&self) -> &str {
        &self.out
    }

    /// Adds a piece of generated text and returns the part that is safe to send now.
    fn push(&mut self, text: &str) -> String {
        if self.hit {
            return String::new();
        }
        self.pending.push_str(text);
        if self.stops.is_empty() {
            let emit = std::mem::take(&mut self.pending);
            self.out.push_str(&emit);
            return emit;
        }
        if let Some(pos) = earliest_stop(&self.pending, &self.stops) {
            let emit = self.pending[..pos].to_string();
            self.pending.clear();
            self.hit = true;
            self.out.push_str(&emit);
            return emit;
        }
        let hold = self.max_len().saturating_sub(1);
        if self.pending.len() <= hold {
            return String::new();
        }
        let mut cut = self.pending.len() - hold;
        while cut > 0 && !self.pending.is_char_boundary(cut) {
            cut -= 1;
        }
        let emit: String = self.pending.drain(..cut).collect();
        self.out.push_str(&emit);
        emit
    }

    /// Flushes the held-back tail at the end of the reply.
    fn finish(&mut self) -> String {
        let tail = std::mem::take(&mut self.pending);
        if !self.hit {
            self.out.push_str(&tail);
        }
        tail
    }
}

fn usage_json(stats: &Stats) -> Value {
    json!({
        "prompt_tokens": stats.prompt_tokens, "completion_tokens": stats.gen_tokens,
        "total_tokens": stats.prompt_tokens + stats.gen_tokens,
        "glint": {"tok_s": stats.tok_per_sec(), "prefill_s": stats.prefill_secs, "reused": stats.reused_tokens,
                   "passes": stats.passes, "drafted": stats.drafted, "accepted": stats.accepted,
                   "per_pass": stats.per_pass(), "gen_s": stats.gen_secs, "fwd_s": stats.fwd_secs,
                   "io_wait_s": stats.io_wait_secs, "draft_s": stats.draft_secs}
    })
}

fn finish_reason(hit_stop: bool, gen_tokens: usize, max_new: usize) -> &'static str {
    if hit_stop || gen_tokens < max_new {
        "stop"
    } else {
        "length"
    }
}

fn chat(mut c: TcpStream, st: &State, body: &[u8]) -> std::io::Result<()> {
    let req = match parse_chat_request(body, &st.opts.effort, &st.opts.sampler) {
        Ok(r) => r,
        Err(e) => return respond(&mut c, 400, &json!({"error": e})),
    };
    let mut guard = st.engine.lock().unwrap();
    let Some(engine) = guard.as_mut() else {
        return respond(&mut c, 503, &json!({"error": "model still loading"}));
    };
    st.cancel.store(false, Ordering::Relaxed);
    if let Some(sess) = req.session.as_deref() {
        engine.switch_session(sess);
    }
    let id = format!("chatcmpl-{}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis());
    if req.stream {
        write!(c, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n")?;
    }
    let mut reasoning = String::new();
    let mut answer = StopFilter::new(&req.stops);
    let mut alive = true;
    let send = |c: &mut TcpStream, v: Value| -> bool { write!(c, "data: {}\n\n", v).and_then(|_| c.flush()).is_ok() };
    let params = GenParams { max_new: req.max_new, sampler: req.sampler.clone() };
    let mut cs = c.try_clone()?;
    let mut cs2 = c.try_clone()?;
    let stats = engine.chat(
        &req.msgs,
        &chat_options(&req.effort),
        &params,
        &st.cancel,
        &mut |done, total| {
            if req.stream {
                send(&mut cs2, json!({"id": id, "object": "glint.progress", "prefill": {"done": done, "total": total}}));
            }
        },
        &mut |ev, s| {
            if let Event::Text { channel, text } = ev {
                if channel == "self" {
                    reasoning.push_str(text);
                    if req.stream && alive {
                        alive = send(&mut cs, json!({
                            "id": id, "object": "chat.completion.chunk", "model": "glimmer_1_5",
                            "choices": [{"index": 0, "delta": {"reasoning_content": text}, "finish_reason": null}],
                            "glint": {"tok_s": s.tok_per_sec(), "tokens": s.gen_tokens}
                        }));
                    }
                } else {
                    let piece = answer.push(text);
                    if req.stream && alive && !piece.is_empty() {
                        alive = send(&mut cs, json!({
                            "id": id, "object": "chat.completion.chunk", "model": "glimmer_1_5",
                            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": null}],
                            "glint": {"tok_s": s.tok_per_sec(), "tokens": s.gen_tokens}
                        }));
                    }
                    if answer.hit() {
                        alive = false;
                    }
                }
            }
            alive
        },
    );
    if !answer.hit() {
        let tail = answer.finish();
        if req.stream && alive && !tail.is_empty() {
            send(&mut cs, json!({
                "id": id, "object": "chat.completion.chunk", "model": "glimmer_1_5",
                "choices": [{"index": 0, "delta": {"content": tail}, "finish_reason": null}]
            }));
        }
    }
    let reason = finish_reason(answer.hit(), stats.gen_tokens, req.max_new);
    let usage = usage_json(&stats);
    st.status.lock().unwrap()["last"] = usage["glint"].clone();
    if req.stream {
        send(&mut c, json!({"id": id, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": reason}], "usage": usage}));
        write!(c, "data: [DONE]\n\n")?;
        Ok(())
    } else {
        respond(&mut c, 200, &json!({
            "id": id, "object": "chat.completion", "model": "glimmer_1_5",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": answer.text(), "reasoning_content": reasoning}, "finish_reason": reason}],
            "usage": usage
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(v: Value) -> Result<ChatReq, String> {
        parse_chat_request(v.to_string().as_bytes(), "high", &SamplerCfg::default())
    }

    #[test]
    fn stop_accepts_a_string_or_a_list() {
        assert_eq!(parse_stops(&json!("END")), vec!["END".to_string()]);
        assert_eq!(parse_stops(&json!(["a", "", "b"])), vec!["a".to_string(), "b".to_string()]);
        assert!(parse_stops(&json!(null)).is_empty());
        assert!(parse_stops(&json!(5)).is_empty());
    }

    #[test]
    fn max_completion_tokens_is_used_when_given() {
        let r = parse(json!({"messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 64, "max_tokens": 10})).unwrap();
        assert_eq!(r.max_new, 64);
        let r = parse(json!({"messages": [], "max_tokens": 10})).unwrap();
        assert_eq!(r.max_new, 10);
        let r = parse(json!({"messages": []})).unwrap();
        assert_eq!(r.max_new, 8192);
    }

    #[test]
    fn request_fields_are_parsed() {
        let r = parse(json!({
            "messages": [{"role": "user", "content": "hello"}],
            "stream": true,
            "reasoning_effort": "low",
            "temperature": 0.5,
            "top_p": 0.8,
            "stop": "STOP",
            "user": "sess-1"
        }))
        .unwrap();
        assert!(r.stream);
        assert_eq!(r.effort, "low");
        assert_eq!(r.max_new, 8192);
        assert_eq!(r.stops, vec!["STOP".to_string()]);
        assert_eq!(r.session.as_deref(), Some("sess-1"));
        assert_eq!(r.msgs.len(), 1);
        assert_eq!(r.msgs[0].content, "hello");
        assert_eq!(r.msgs[0].role, "user");
        assert!((r.sampler.temperature - 0.5).abs() < 1e-6);
        assert!((r.sampler.top_p - 0.8).abs() < 1e-6);
    }

    #[test]
    fn bad_json_is_rejected() {
        assert!(parse_chat_request(b"{nope", "high", &SamplerCfg::default()).is_err());
        assert!(parse_chat_request(b"[1,2]", "high", &SamplerCfg::default()).is_err());
    }

    #[test]
    fn stop_filter_holds_back_partial_sequence() {
        let mut f = StopFilter::new(&["END".to_string()]);
        assert_eq!(f.push("hello EN"), "hello ");
        assert!(!f.hit());
        assert_eq!(f.push("D and more"), "");
        assert!(f.hit());
        assert_eq!(f.text(), "hello ");
        assert_eq!(f.push("later"), "");
        assert_eq!(f.text(), "hello ");
    }

    #[test]
    fn stop_filter_flushes_tail_when_no_stop_hits() {
        let mut f = StopFilter::new(&["END".to_string()]);
        // Only the last two characters can be the start of "END", so "a" goes out at once.
        assert_eq!(f.push("abc"), "a");
        assert!(!f.hit());
        assert_eq!(f.finish(), "bc");
        assert_eq!(f.text(), "abc");
    }

    #[test]
    fn stop_filter_passes_text_when_no_stop_configured() {
        let mut f = StopFilter::new(&[]);
        assert_eq!(f.push("abc"), "abc");
        assert_eq!(f.push("def"), "def");
        assert_eq!(f.text(), "abcdef");
    }

    #[test]
    fn stop_filter_uses_the_earliest_sequence() {
        let stops = vec!["ZZ".to_string(), "bc".to_string()];
        let mut f = StopFilter::new(&stops);
        assert_eq!(f.push("abcZZ"), "a");
        assert!(f.hit());
        assert_eq!(f.text(), "a");
    }

    #[test]
    fn stop_filter_handles_multi_byte_text() {
        let stops = vec!["é!".to_string()];
        let mut f = StopFilter::new(&stops);
        let first = f.push("café");
        assert!(!f.hit());
        assert_eq!(first, "caf");
        assert_eq!(f.push("!"), "");
        assert!(f.hit());
        assert_eq!(f.text(), "caf");
    }

    #[test]
    fn finish_reason_is_length_only_at_the_limit() {
        assert_eq!(finish_reason(false, 100, 100), "length");
        assert_eq!(finish_reason(false, 99, 100), "stop");
        assert_eq!(finish_reason(true, 100, 100), "stop");
    }

    #[test]
    fn usage_includes_total_tokens() {
        let mut s = Stats::default();
        s.prompt_tokens = 12;
        s.gen_tokens = 30;
        let u = usage_json(&s);
        assert_eq!(u["prompt_tokens"], 12);
        assert_eq!(u["completion_tokens"], 30);
        assert_eq!(u["total_tokens"], 42);
        assert!(u["glint"]["tok_s"].is_number());
    }

    #[test]
    fn status_lines_have_reason_phrases() {
        assert_eq!(reason_phrase(200), "OK");
        assert_eq!(reason_phrase(400), "Bad Request");
        assert_eq!(reason_phrase(404), "Not Found");
        assert_eq!(reason_phrase(503), "Service Unavailable");
    }
}

fn plan_json(e: &Engine) -> Value {
    let p = &e.model.store.plan;
    json!({
        "layers_in_ram": p.pinned_count(), "layers_total": p.pinned.len(),
        "streamed_gb_per_pass": p.streamed_bytes_per_pass() as f64 / 1e9,
        "budget_gb": p.budget as f64 / 1e9, "summary": p.describe(),
        "drafter": e.drafter.is_some(),
        "drafter_gb": e.drafter.as_ref().map(|d| d.resident_bytes() as f64 / 1e9).unwrap_or(0.0),
        "cpu": glint_core::cpu::describe(), "threads": e.model.pool.threads(),
    })
}

enum BudgetResult {
    /// The new plan is in use now.
    Applied,
    /// The phone could not hold the new plan; the previous plan stays.
    Kept,
    /// The target plan is the one already running.
    Unchanged,
}

fn save_budget(path: &std::path::Path, gb: f64) {
    let mut t = glint_core::diag::Tune::load(path).unwrap_or_default();
    t.budget_gb = Some(gb);
    let _ = t.save(path);
}

/// Weights budget the engine must keep: the LM head, two stream buffers and the
/// drafter are never given up, or a pass would read the LM head twice and stall.
fn min_weights(e: &Engine, ring: usize) -> u64 {
    e.model.store.header.lm_head.len + e.model.store.plan.layer_bytes.max(1) * ring.max(2) as u64
}

/// Rebuild the RAM plan to `target_total` bytes (weights + drafter), then check
/// that the phone did not start swapping. If it did, restore the old plan.
fn apply_budget(
    engine: &mut Engine,
    path: &std::path::Path,
    ring: usize,
    target_total: u64,
    drafter_b: u64,
    log: &dyn Fn(&str),
) -> Result<BudgetResult, String> {
    let old_weights = engine.model.store.plan.budget;
    let old_total = old_weights + drafter_b;
    let want = target_total.saturating_sub(drafter_b).max(min_weights(engine, ring));
    if want == old_weights {
        save_budget(path, old_total as f64 / 1e9);
        return Ok(BudgetResult::Unchanged);
    }
    let sw0 = glint_core::diag::swapped_gb();
    engine.model.store.rebuild(path, want, ring, |m| eprintln!("[plan] {m}"))?;
    std::thread::sleep(std::time::Duration::from_millis(600));
    let sw1 = glint_core::diag::swapped_gb();
    if sw1 > sw0 + 0.15 {
        // Not enough RAM: return to the plan that was running before.
        engine
            .model
            .store
            .rebuild(path, old_weights, ring, |m| eprintln!("[plan] {m}"))
            .map_err(|e| format!("{e} (while restoring the old plan)"))?;
        save_budget(path, old_total as f64 / 1e9);
        log(&format!("the new RAM plan did not fit ({:.2} GB swapped out): kept {:.1} GB", sw1, old_total as f64 / 1e9));
        return Ok(BudgetResult::Kept);
    }
    save_budget(path, (want + drafter_b) as f64 / 1e9);
    log(&format!("RAM plan now: {}", engine.model.store.plan.describe()));
    Ok(BudgetResult::Applied)
}

/// When Android swaps Glint's memory out, give RAM back by itself so the next
/// reply does not read its weights through page faults.
fn spawn_watchdog(st: Arc<State>) {
    std::thread::spawn(move || loop {
        std::thread::sleep(std::time::Duration::from_secs(15));
        let Ok(mut guard) = st.engine.try_lock() else { continue };
        let Some(engine) = guard.as_mut() else { continue };
        let sw = glint_core::diag::swapped_gb();
        if sw <= 0.25 {
            continue;
        }
        let drafter_b = engine.drafter.as_ref().map(|d| d.resident_bytes() as u64).unwrap_or(0);
        let old = engine.model.store.plan.budget;
        let floor = min_weights(engine, st.opts.ring);
        if old <= floor {
            continue; // already as small as it can work
        }
        let cut = ((sw + 0.5) * 1e9) as u64;
        let want = old.saturating_sub(cut).max(floor);
        let path = st.opts.model.clone();
        match engine.model.store.rebuild(&path, want, st.opts.ring, |m| eprintln!("[plan] {m}")) {
            Ok(()) => {
                let total = (want + drafter_b) as f64 / 1e9;
                save_budget(&path, total);
                let mut s = st.status.lock().unwrap();
                s["plan"] = plan_json(engine);
                s["message"] = json!(format!("lowered the RAM plan to {:.1} GB: Android had swapped {:.1} GB to flash", total, sw));
            }
            Err(e) => eprintln!("[plan] watchdog rebuild failed: {e}"),
        }
    });
}

/// The app's "Speed test": tune flash/cores/GPU, apply the new RAM plan live,
/// then time a short reply.
fn run_tune(st: Arc<State>) {
    let log = |m: &str| {
        eprintln!("[tune] {m}");
        let mut s = st.status.lock().unwrap();
        if let Some(a) = s["tune"]["log"].as_array_mut() {
            a.push(json!(m));
        }
        s["tune"]["message"] = json!(m);
    };
    let mut guard = st.engine.lock().unwrap();
    let prev = glint_core::diag::Tune::load(&st.opts.model).unwrap_or_default();
    // Measure from the budget the running engine actually holds.
    let (cur_weights, drafter_b) = match guard.as_ref() {
        Some(e) => (e.model.store.plan.budget, e.drafter.as_ref().map(|d| d.resident_bytes() as u64).unwrap_or(0)),
        None => (0, 0),
    };
    let budget_gb = (cur_weights + drafter_b) as f64 / 1e9;
    let mut rep = match glint_core::diag::tune(&st.opts.model, &prev, budget_gb, log) {
        Ok(r) => r.report,
        Err(e) => {
            st.status.lock().unwrap()["tune"] = json!({"state": "error", "message": e});
            return;
        }
    };
    // apply what can change live (threads, GPU) so the timed reply uses the new settings
    let fresh = glint_core::diag::Tune::load(&st.opts.model).unwrap_or_default();
    if let Some(engine) = guard.as_mut() {
        if engine.model.pool.threads() != fresh.threads {
            engine.model.set_threads(fresh.threads);
            log(&format!("switched to {} compute threads", fresh.threads));
        }
        glint_core::gpu::enable(fresh.gpu_share);
        // Apply the new RAM budget right away by rebuilding the residency plan in place.
        let path = st.opts.model.clone();
        let old_total = cur_weights + drafter_b;
        let mut shrank = false;
        if rep["budget_changed"].as_bool() == Some(true) {
            if let Some(gb) = fresh.budget_gb {
                let target = (gb.max(0.0) * 1e9) as u64;
                match apply_budget(engine, &path, st.opts.ring, target, drafter_b, &log) {
                    Ok(BudgetResult::Applied) => {
                        shrank = target < old_total;
                        let total = (engine.model.store.plan.budget + drafter_b) as f64 / 1e9;
                        rep["budget_gb"] = json!(total);
                        rep["budget_changed"] = json!(false);
                        rep["budget_applied"] = json!(true);
                    }
                    Ok(BudgetResult::Kept) => {
                        let total = (engine.model.store.plan.budget + drafter_b) as f64 / 1e9;
                        rep["budget_gb"] = json!(total);
                        rep["budget_changed"] = json!(false);
                        rep["budget_kept"] = json!(true);
                    }
                    Ok(BudgetResult::Unchanged) => {
                        let total = (engine.model.store.plan.budget + drafter_b) as f64 / 1e9;
                        rep["budget_gb"] = json!(total);
                        rep["budget_changed"] = json!(false);
                    }
                    Err(e) => log(&format!("could not apply the new RAM plan: {e}")),
                }
            }
        }
        log("timing a short reply");
        let msgs = vec![Message { role: "user".into(), content: "List the planets of the solar system, one per line.".into(), ..Default::default() }];
        let mut sampler = st.opts.sampler.clone();
        sampler.temperature = 0.0;
        let params = GenParams { max_new: 48, sampler };
        let cancel = AtomicBool::new(false);
        engine.switch_session("__speedtest");
        let s = engine.chat(&msgs, &chat_options("off"), &params, &cancel, &mut |_, _| {}, &mut |_, _| true);
        engine.forget_session("__speedtest");
        let passes = s.passes.max(1) as f64;
        rep["generate"] = json!({
            "tok_s": (s.tok_per_sec() * 100.0).round() / 100.0, "tokens": s.gen_tokens, "passes": s.passes,
            "tokens_per_pass": (s.gen_tokens as f64 / passes * 100.0).round() / 100.0,
            "s_per_pass": (s.gen_secs / passes * 100.0).round() / 100.0,
            "storage_wait_pct": if s.gen_secs > 0.0 { (s.io_wait_secs / s.gen_secs * 100.0).round() } else { 0.0 },
            "drafting_pct": if s.gen_secs > 0.0 { (s.draft_secs / s.gen_secs * 100.0).round() } else { 0.0 },
            "prefill_s": (s.prefill_secs * 10.0).round() / 10.0,
            "prompt_tokens": s.prompt_tokens.saturating_sub(s.reused_tokens),
            "prefill_tok_s": if s.prefill_secs > 0.0 { (s.prompt_tokens.saturating_sub(s.reused_tokens) as f64 / s.prefill_secs * 10.0).round() / 10.0 } else { 0.0 },
            "fwd_s": (s.fwd_secs * 100.0).round() / 100.0,
            "io_wait_s": (s.io_wait_secs * 100.0).round() / 100.0,
            "draft_s": (s.draft_secs * 100.0).round() / 100.0,
            "drafted": s.drafted, "accepted": s.accepted,
        });
        // If the plan had to shrink because of swap, the reply brought those pages
        // back in. Use the RAM that is really free now (after the swap is repaid).
        if shrank {
            if let Some(avail) = glint_core::diag::mem_available_gb() {
                let spare = avail - glint_core::diag::swapped_gb() - glint_core::diag::RESERVE_GB;
                let now_total = engine.model.store.plan.budget + drafter_b;
                if spare > 0.5 {
                    let up = now_total + (spare * 1e9) as u64;
                    if up > now_total + (0.25e9) as u64 {
                        if let Ok(BudgetResult::Applied) = apply_budget(engine, &path, st.opts.ring, up, drafter_b, &log) {
                            let total = (engine.model.store.plan.budget + drafter_b) as f64 / 1e9;
                            rep["budget_gb"] = json!(total);
                        }
                    }
                }
            }
        }
    }
    let plan = guard.as_ref().map(plan_json);
    if let Some(engine) = guard.as_ref() {
        let p = &engine.model.store.plan;
        rep["plan"] = json!({
            "layers_in_ram": p.pinned_count(), "layers_total": p.pinned.len(),
            "streamed_gb": p.streamed_bytes_per_pass() as f64 / 1e9, "ring": p.ring,
            "lm_head_pinned": p.lm_head_pinned, "budget_gb": p.budget as f64 / 1e9
        });
    }
    drop(guard);
    let text = glint_core::diag::text_report(&rep);
    let note = if rep["budget_applied"].as_bool() == Some(true) {
        "Threads, GPU and the new RAM plan are active now."
    } else if rep["budget_kept"].as_bool() == Some(true) {
        "Threads and GPU are active now. The new RAM plan caused swap, so the old plan was kept."
    } else if rep["budget_changed"].as_bool() == Some(true) {
        "Threads and GPU are active now. Restart the engine to apply the new RAM budget."
    } else {
        "Threads, GPU and the RAM plan are active now."
    };
    let mut stt = st.status.lock().unwrap();
    if let Some(p) = plan {
        stt["plan"] = p;
    }
    stt["tune"] = json!({"state": "done", "report": rep, "text": text, "note": note});
}
