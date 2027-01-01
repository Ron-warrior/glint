//! Minimal local HTTP server (no dependencies): OpenAI-compatible
//! `/v1/chat/completions` with SSE streaming, plus `/v1/status` for the app.

use crate::{chat_options, load_engine, Opts};
use ai_wire::{
    finish_reason, parse_max_tokens, parse_messages as parse_wire_messages, parse_stops,
    ProviderAccess, ProviderCapabilities, StopFilter, Usage,
};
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
        401 => "Unauthorized",
        409 => "Conflict",
        503 => "Service Unavailable",
        _ => "OK",
    }
}

/// Compare two byte strings without stopping at the first difference.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    let n = a.len().max(b.len());
    for i in 0..n {
        let x = *a.get(i).unwrap_or(&0);
        let y = *b.get(i).unwrap_or(&0);
        diff |= (x ^ y) as usize;
    }
    diff == 0
}

/// True when the Authorization header is `Bearer <token>` (scheme case-insensitive).
fn auth_ok(header: Option<&str>, token: &str) -> bool {
    let Some(h) = header else { return false };
    let Some((scheme, value)) = h.trim().split_once(' ') else {
        return false;
    };
    scheme.eq_ignore_ascii_case("bearer")
        && constant_time_eq(value.trim().as_bytes(), token.as_bytes())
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

fn respond_unauthorized(c: &mut TcpStream) -> std::io::Result<()> {
    let body = json!({
        "error": {
            "message": "Missing or incorrect API key. Send 'Authorization: Bearer <token>'.",
            "type": "invalid_request_error",
            "param": null,
            "code": "invalid_api_key"
        }
    })
    .to_string();
    write!(
        c,
        "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: {}\r\nWWW-Authenticate: Bearer\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    )
}

/// What this local provider can do, in the shared ai-wire capability shape.
/// Glint is text-only: it streams replies, does not call tools, has no vision
/// decoder in this build, and uses the configured `--ctx` as its context
/// limit. With no `--token` it is free/local; a configured token makes access
/// keyed.
fn provider_capabilities(st: &State) -> ProviderCapabilities {
    let keyed = st.opts.token.as_deref().is_some_and(|t| !t.is_empty());
    ProviderCapabilities::new(
        false,
        true,
        false,
        Some(st.opts.ctx),
        if keyed {
            ProviderAccess::Keyed
        } else {
            ProviderAccess::Free
        },
    )
}

fn handle(mut c: TcpStream, sta: Arc<State>) -> std::io::Result<()> {
    let st: &State = &sta;
    let mut r = BufReader::new(c.try_clone()?);
    let mut line = String::new();
    r.read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts
        .next()
        .unwrap_or("")
        .split('?')
        .next()
        .unwrap_or("")
        .to_string();
    let mut len = 0usize;
    let mut auth: Option<String> = None;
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
            } else if k.eq_ignore_ascii_case("authorization") {
                auth = Some(v.trim().to_string());
            }
        }
    }
    // When a token is configured, every /v1/* request (and the /status alias)
    // needs it, whatever the method. Only /health stays open. The token is
    // never logged.
    if let Some(token) = st.opts.token.as_deref().filter(|t| !t.is_empty()) {
        let protected = path.starts_with("/v1/") || path == "/status";
        if protected && !auth_ok(auth.as_deref(), token) {
            return respond_unauthorized(&mut c);
        }
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body)?;
    match (method.as_str(), path.as_str()) {
        ("OPTIONS", _) => write!(c, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST\r\nConnection: close\r\n\r\n"),
        ("GET", "/v1/status") | ("GET", "/status") => {
            let mut s = st.status.lock().unwrap().clone();
            s["capabilities"] = provider_capabilities(st).to_json();
            let m = glint_core::diag::memory();
            let (npu_share, npu_disabled_reason) = live_npu_status(
                glint_core::npu::get().is_some(),
                glint_core::npu::share(),
                glint_core::npu::unavailable_reason(),
            );
            s["live"] = json!({
                "available_gb": m["available_gb"], "engine_swapped_gb": m["engine_swapped_gb"],
                "flash_swap_gb": m["flash_swap_gb"], "gpu_share": glint_core::gpu::share(),
                "npu_share": npu_share, "npu_disabled_reason": npu_disabled_reason,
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
        ("GET", "/v1/models") => {
            let caps = provider_capabilities(st).to_json();
            respond(
                &mut c,
                200,
                &json!({
                    "object": "list",
                    "data": [{
                        "id": "glimmer_1_5",
                        "object": "model",
                        "owned_by": "meta",
                        "capabilities": caps
                    }],
                    "capabilities": caps
                }),
            )
        }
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

/// Reads `messages` with the shared ai-wire parser and converts them to engine messages.
fn parse_messages(req: &Value) -> Vec<Message> {
    parse_wire_messages(req)
        .into_iter()
        .map(|m| Message {
            role: m.role,
            content: m.content,
            reasoning: m.reasoning,
        })
        .collect()
}

fn parse_chat_request(
    body: &[u8],
    default_effort: &str,
    default_sampler: &SamplerCfg,
) -> Result<ChatReq, String> {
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
    let max_new = parse_max_tokens(&req);
    Ok(ChatReq {
        msgs: parse_messages(&req),
        stream: req["stream"].as_bool().unwrap_or(false),
        effort: req["reasoning_effort"]
            .as_str()
            .unwrap_or(default_effort)
            .to_string(),
        sampler,
        max_new,
        stops: parse_stops(&req["stop"]),
        session: req["glint_session"]
            .as_str()
            .or(req["user"].as_str())
            .map(|s| s.to_string()),
    })
}

fn usage_json(stats: &Stats) -> Value {
    let mut u = Usage::new(stats.prompt_tokens, stats.gen_tokens).to_json();
    u["glint"] = json!({"tok_s": stats.tok_per_sec(), "prefill_s": stats.prefill_secs, "reused": stats.reused_tokens,
                   "passes": stats.passes, "drafted": stats.drafted, "accepted": stats.accepted,
                   "per_pass": stats.per_pass(), "gen_s": stats.gen_secs, "fwd_s": stats.fwd_secs,
                   "io_wait_s": stats.io_wait_secs, "draft_s": stats.draft_secs});
    u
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
    let id = format!(
        "chatcmpl-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis()
    );
    if req.stream {
        write!(c, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n")?;
    }
    let mut reasoning = String::new();
    let mut answer = StopFilter::new(&req.stops);
    let mut alive = true;
    let send = |c: &mut TcpStream, v: Value| -> bool {
        write!(c, "data: {}\n\n", v).and_then(|_| c.flush()).is_ok()
    };
    let params = GenParams {
        max_new: req.max_new,
        sampler: req.sampler.clone(),
    };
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
            send(
                &mut cs,
                json!({
                    "id": id, "object": "chat.completion.chunk", "model": "glimmer_1_5",
                    "choices": [{"index": 0, "delta": {"content": tail}, "finish_reason": null}]
                }),
            );
        }
    }
    let reason = finish_reason(answer.hit(), stats.gen_tokens, req.max_new);
    let usage = usage_json(&stats);
    st.status.lock().unwrap()["last"] = usage["glint"].clone();
    if req.stream {
        send(
            &mut c,
            json!({"id": id, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": reason}], "usage": usage}),
        );
        write!(c, "data: [DONE]\n\n")?;
        Ok(())
    } else {
        respond(
            &mut c,
            200,
            &json!({
                "id": id, "object": "chat.completion", "model": "glimmer_1_5",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": answer.text(), "reasoning_content": reasoning}, "finish_reason": reason}],
                "usage": usage
            }),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(v: Value) -> Result<ChatReq, String> {
        parse_chat_request(v.to_string().as_bytes(), "high", &SamplerCfg::default())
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
    fn capabilities_are_advertised_on_status_and_models() {
        let st = state_with_token(None);
        let r = request(&st, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(status_line(&r).starts_with("HTTP/1.1 200"), "{r}");
        let j = body_json(&r);
        let caps = &j["data"][0]["capabilities"];
        assert_eq!(caps["tool_calls"], false);
        assert_eq!(caps["streaming"], true);
        assert_eq!(caps["vision"], false);
        assert_eq!(caps["max_context"], st.opts.ctx);
        assert_eq!(caps["access"], "free");
        assert_eq!(caps["free"], true);
        assert_eq!(caps["keyed"], false);
        assert_eq!(j["capabilities"], *caps);

        let r = request(&st, "GET /v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(status_line(&r).starts_with("HTTP/1.1 200"), "{r}");
        let j = body_json(&r);
        assert!(j["capabilities"]["tool_calls"].is_boolean());
        assert_eq!(j["capabilities"]["tool_calls"], false);
        assert_eq!(j["capabilities"]["max_context"], st.opts.ctx);

        let st = state_with_token(Some("tok"));
        let r = request(
            &st,
            "GET /v1/status HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer tok\r\n\r\n",
        );
        assert!(status_line(&r).starts_with("HTTP/1.1 200"), "{r}");
        assert_eq!(body_json(&r)["capabilities"]["access"], "keyed");
        assert_eq!(body_json(&r)["capabilities"]["free"], false);
    }

    #[test]
    fn status_lines_have_reason_phrases() {
        assert_eq!(reason_phrase(200), "OK");
        assert_eq!(reason_phrase(400), "Bad Request");
        assert_eq!(reason_phrase(401), "Unauthorized");
        assert_eq!(reason_phrase(404), "Not Found");
        assert_eq!(reason_phrase(503), "Service Unavailable");
    }

    fn state_with_token(token: Option<&str>) -> Arc<State> {
        let mut opts = crate::parse(&["model.glint".to_string()]);
        opts.token = token.map(str::to_string);
        Arc::new(State {
            engine: Mutex::new(None),
            status: Mutex::new(json!({"state": "ready"})),
            cancel: AtomicBool::new(false),
            opts,
        })
    }

    /// Send one raw HTTP request to handle() over loopback and return the raw response.
    fn request(st: &Arc<State>, req: &str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let sta = st.clone();
        let worker = std::thread::spawn(move || {
            let (c, _) = listener.accept().unwrap();
            let _ = handle(c, sta);
        });
        let mut client = TcpStream::connect(addr).unwrap();
        client.write_all(req.as_bytes()).unwrap();
        client.shutdown(std::net::Shutdown::Write).ok();
        let mut out = Vec::new();
        client.read_to_end(&mut out).unwrap();
        worker.join().unwrap();
        String::from_utf8_lossy(&out).into_owned()
    }

    fn status_line(resp: &str) -> &str {
        resp.lines().next().unwrap_or("")
    }

    fn body_json(resp: &str) -> Value {
        let (_, body) = resp.split_once("\r\n\r\n").unwrap();
        serde_json::from_str(body).unwrap()
    }

    #[test]
    fn no_token_set_keeps_v1_open() {
        let st = state_with_token(None);
        let r = request(&st, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(status_line(&r).starts_with("HTTP/1.1 200"), "{r}");
    }

    #[test]
    fn correct_token_allows_v1_requests() {
        let st = state_with_token(Some("s3cret-token"));
        let r = request(
            &st,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer s3cret-token\r\n\r\n",
        );
        assert!(status_line(&r).starts_with("HTTP/1.1 200"), "{r}");
        // The auth scheme is case-insensitive.
        let r = request(
            &st,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: bearer s3cret-token\r\n\r\n",
        );
        assert!(status_line(&r).starts_with("HTTP/1.1 200"), "{r}");
    }

    #[test]
    fn wrong_token_gets_openai_401_error() {
        let st = state_with_token(Some("s3cret-token"));
        let r = request(
            &st,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer wrong-token\r\n\r\n",
        );
        assert!(status_line(&r).starts_with("HTTP/1.1 401"), "{r}");
        assert!(
            r.to_ascii_lowercase().contains("www-authenticate: bearer"),
            "{r}"
        );
        let j = body_json(&r);
        assert_eq!(j["error"]["type"], "invalid_request_error");
        assert_eq!(j["error"]["code"], "invalid_api_key");
        assert!(j["error"]["param"].is_null());
        assert!(j["error"]["message"].is_string());
    }

    #[test]
    fn missing_header_on_health_stays_open_but_v1_is_401() {
        let st = state_with_token(Some("s3cret-token"));
        let r = request(&st, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(status_line(&r).starts_with("HTTP/1.1 200"), "{r}");
        assert_eq!(body_json(&r)["ok"], true);
        for path in ["/v1/models", "/v1/status", "/v1/health", "/status"] {
            let r = request(
                &st,
                &format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n"),
            );
            assert!(status_line(&r).starts_with("HTTP/1.1 401"), "{path}: {r}");
            let j = body_json(&r);
            assert_eq!(j["error"]["code"], "invalid_api_key", "{path}");
        }
        // POST bodies are checked the same way before the handler runs.
        let r = request(
            &st,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}",
        );
        assert!(status_line(&r).starts_with("HTTP/1.1 401"), "{r}");
        // Every method under /v1/* is checked, OPTIONS included.
        let r = request(
            &st,
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert!(status_line(&r).starts_with("HTTP/1.1 401"), "{r}");
        let r = request(
            &st,
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer s3cret-token\r\n\r\n",
        );
        assert!(status_line(&r).starts_with("HTTP/1.1 204"), "{r}");
    }

    #[test]
    fn token_flag_env_and_precedence() {
        let o = crate::parse(&[
            "model.glint".to_string(),
            "--token".to_string(),
            "abc".to_string(),
        ]);
        assert_eq!(o.token.as_deref(), Some("abc"));
        let o = crate::parse(&[
            "model.glint".to_string(),
            "--token".to_string(),
            "".to_string(),
        ]);
        assert_eq!(o.token, None);
        assert_eq!(
            crate::pick_token(Some("flag".into()), Some("env".into())).as_deref(),
            Some("flag")
        );
        assert_eq!(
            crate::pick_token(None, Some("env".into())).as_deref(),
            Some("env")
        );
        assert_eq!(crate::pick_token(Some("".into()), Some("env".into())), None);
        assert_eq!(crate::pick_token(None, Some("".into())), None);
        assert_eq!(crate::pick_token(None, None), None);
    }

    #[test]
    fn bearer_parser_handles_missing_and_malformed_headers() {
        assert!(!auth_ok(None, "abc"));
        assert!(!auth_ok(Some("abc"), "abc"));
        assert!(!auth_ok(Some("Basic abc"), "abc"));
        assert!(!auth_ok(Some("Bearer"), "abc"));
        assert!(!auth_ok(Some("Bearer ab"), "abc"));
        assert!(!auth_ok(Some("Bearer abcdef"), "abc"));
        assert!(auth_ok(Some("Bearer abc"), "abc"));
        assert!(auth_ok(Some("bEaReR   abc"), "abc"));
        assert!(!constant_time_eq(b"abc", b"abd"));
        assert!(!constant_time_eq(b"abc", b"ab"));
    }

    #[test]
    fn runtime_npu_disable_is_reported_honestly() {
        assert_eq!(active_accel(0.3, false, 0.0), Some("NPU"));
        assert_eq!(active_accel(0.3, true, 0.0), None);
        assert_eq!(active_accel(0.3, true, 0.4), Some("GPU"));
        assert_eq!(active_accel(0.0, false, 0.0), None);
        assert_eq!(active_accel(0.0, false, 0.4), Some("GPU"));
        let (s, r) = live_npu_status(true, 0.3, Some("HTP execute failed".into()));
        assert_eq!(s, 0.0);
        assert_eq!(r.as_deref(), Some("HTP execute failed"));
        let (s, r) = live_npu_status(true, 0.3, None);
        assert_eq!((s, r), (0.3, None));
        let (s, r) = live_npu_status(false, 0.0, Some("no QNN library".into()));
        assert_eq!((s, r), (0.0, None));
    }

    #[test]
    fn tune_note_names_the_active_accelerator() {
        let applied = json!({"budget_applied": true});
        assert_eq!(
            tune_note(&applied, Some("NPU")),
            "Threads, NPU and the new RAM plan are active now."
        );
        assert_eq!(
            tune_note(&applied, Some("GPU")),
            "Threads, GPU and the new RAM plan are active now."
        );
        assert_eq!(
            tune_note(&applied, None),
            "Threads and the new RAM plan are active now (CPU only)."
        );
        let kept = json!({"budget_kept": true});
        assert_eq!(
            tune_note(&kept, Some("NPU")),
            "Threads and NPU are active now. The new RAM plan caused swap, so the old plan was kept."
        );
        let changed = json!({"budget_changed": true});
        assert_eq!(
            tune_note(&changed, Some("GPU")),
            "Threads and GPU are active now. Restart the engine to apply the new RAM budget."
        );
        let plain = json!({});
        assert_eq!(
            tune_note(&plain, None),
            "Threads and the RAM plan are active now (CPU only)."
        );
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
    let want = target_total
        .saturating_sub(drafter_b)
        .max(min_weights(engine, ring));
    if want == old_weights {
        save_budget(path, old_total as f64 / 1e9);
        return Ok(BudgetResult::Unchanged);
    }
    let sw0 = glint_core::diag::swapped_gb();
    engine
        .model
        .store
        .rebuild(path, want, ring, |m| eprintln!("[plan] {m}"))?;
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
        log(&format!(
            "the new RAM plan did not fit ({:.2} GB swapped out): kept {:.1} GB",
            sw1,
            old_total as f64 / 1e9
        ));
        return Ok(BudgetResult::Kept);
    }
    save_budget(path, (want + drafter_b) as f64 / 1e9);
    log(&format!(
        "RAM plan now: {}",
        engine.model.store.plan.describe()
    ));
    Ok(BudgetResult::Applied)
}

/// When Android swaps Glint's memory out, give RAM back by itself so the next
/// reply does not read its weights through page faults.
fn spawn_watchdog(st: Arc<State>) {
    std::thread::spawn(move || loop {
        std::thread::sleep(std::time::Duration::from_secs(15));
        let Ok(mut guard) = st.engine.try_lock() else {
            continue;
        };
        let Some(engine) = guard.as_mut() else {
            continue;
        };
        let sw = glint_core::diag::swapped_gb();
        if sw <= 0.25 {
            continue;
        }
        let drafter_b = engine
            .drafter
            .as_ref()
            .map(|d| d.resident_bytes() as u64)
            .unwrap_or(0);
        let old = engine.model.store.plan.budget;
        let floor = min_weights(engine, st.opts.ring);
        if old <= floor {
            continue; // already as small as it can work
        }
        let cut = ((sw + 0.5) * 1e9) as u64;
        let want = old.saturating_sub(cut).max(floor);
        let path = st.opts.model.clone();
        match engine
            .model
            .store
            .rebuild(&path, want, st.opts.ring, |m| eprintln!("[plan] {m}"))
        {
            Ok(()) => {
                let total = (want + drafter_b) as f64 / 1e9;
                save_budget(&path, total);
                let mut s = st.status.lock().unwrap();
                s["plan"] = plan_json(engine);
                s["message"] = json!(format!(
                    "lowered the RAM plan to {:.1} GB: Android had swapped {:.1} GB to flash",
                    total, sw
                ));
            }
            Err(e) => eprintln!("[plan] watchdog rebuild failed: {e}"),
        }
    });
}

/// The accelerator really active after tuning: the NPU only when it has a share
/// and no run-time failure disabled it; else the GPU when it has a share; else
/// CPU only.
fn active_accel(npu_share: f32, npu_disabled: bool, gpu_share: f32) -> Option<&'static str> {
    if npu_share > 0.0 && !npu_disabled {
        Some("NPU")
    } else if gpu_share > 0.0 {
        Some("GPU")
    } else {
        None
    }
}

/// NPU share and disable reason to report over HTTP. A run-time failure (QNN
/// loaded, then disabled by an error) reports share 0 with the reason, so
/// clients do not show a disabled NPU as active. When QNN never loaded there is
/// no run-time failure to report and the share is already 0.
fn live_npu_status(
    loaded: bool,
    enabled_share: f32,
    reason: Option<String>,
) -> (f32, Option<String>) {
    if loaded && reason.is_some() {
        (0.0, reason)
    } else {
        (enabled_share, None)
    }
}

/// Note shown under the Speed test report. `accel` names the accelerator that is
/// switched on after tuning, if any.
fn tune_note(rep: &Value, accel: Option<&str>) -> String {
    let (with_plan, plain, ram_plan) = match accel {
        Some(a) => (
            format!("Threads, {a} and the new RAM plan"),
            format!("Threads and {a}"),
            format!("Threads, {a} and the RAM plan"),
        ),
        None => (
            "Threads and the new RAM plan".to_string(),
            "Threads".to_string(),
            "Threads and the RAM plan".to_string(),
        ),
    };
    let cpu = if accel.is_none() { " (CPU only)" } else { "" };
    if rep["budget_applied"].as_bool() == Some(true) {
        format!("{with_plan} are active now{cpu}.")
    } else if rep["budget_kept"].as_bool() == Some(true) {
        format!(
            "{plain} are active now{cpu}. The new RAM plan caused swap, so the old plan was kept."
        )
    } else if rep["budget_changed"].as_bool() == Some(true) {
        format!("{plain} are active now{cpu}. Restart the engine to apply the new RAM budget.")
    } else {
        format!("{ram_plan} are active now{cpu}.")
    }
}

/// The app's "Speed test": tune flash/cores/GPU/NPU, apply the new RAM plan live,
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
        Some(e) => (
            e.model.store.plan.budget,
            e.drafter
                .as_ref()
                .map(|d| d.resident_bytes() as u64)
                .unwrap_or(0),
        ),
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
    // apply what can change live (threads, NPU/GPU) so the timed reply uses the new settings
    let fresh = glint_core::diag::Tune::load(&st.opts.model).unwrap_or_default();
    if let Some(engine) = guard.as_mut() {
        if engine.model.pool.threads() != fresh.threads {
            engine.model.set_threads(fresh.threads);
            log(&format!("switched to {} compute threads", fresh.threads));
        }
        // One accelerator at a time: NPU wins when tuning gave it a share.
        if fresh.npu_share > 0.0 && glint_core::npu::enable(fresh.npu_share) {
            glint_core::gpu::enable(0.0);
            log(&format!(
                "Hexagon NPU takes {:.0}% of each multi-token matmul",
                glint_core::npu::share() * 100.0
            ));
            match glint_core::npu::prewarm(&engine.model.cfg) {
                Ok(()) => log("NPU graphs ready"),
                Err(e) => log(&format!(
                    "NPU graph preparation failed for some shapes: {e}"
                )),
            }
        } else {
            if crate::share_rounds_to_zero(fresh.npu_share) {
                log(&format!(
                    "NPU off: share {} rounds to 0 (below 0.0005)",
                    fresh.npu_share
                ));
            } else if fresh.npu_share > 0.0 {
                let why =
                    glint_core::npu::unavailable_reason().unwrap_or_else(glint_core::npu::describe);
                log(&format!(
                    "NPU requested but unavailable ({why}); using the GPU or CPU"
                ));
            }
            glint_core::npu::enable(0.0);
            glint_core::gpu::enable(fresh.gpu_share);
        }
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
        let msgs = vec![Message {
            role: "user".into(),
            content: "List the planets of the solar system, one per line.".into(),
            ..Default::default()
        }];
        let mut sampler = st.opts.sampler.clone();
        sampler.temperature = 0.0;
        let params = GenParams {
            max_new: 48,
            sampler,
        };
        let cancel = AtomicBool::new(false);
        engine.switch_session("__speedtest");
        let s = engine.chat(
            &msgs,
            &chat_options("off"),
            &params,
            &cancel,
            &mut |_, _| {},
            &mut |_, _| true,
        );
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
                        if let Ok(BudgetResult::Applied) =
                            apply_budget(engine, &path, st.opts.ring, up, drafter_b, &log)
                        {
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
    let accel = active_accel(
        glint_core::npu::share(),
        glint_core::npu::unavailable_reason().is_some(),
        glint_core::gpu::share(),
    );
    let note = tune_note(&rep, accel);
    let mut stt = st.status.lock().unwrap();
    if let Some(p) = plan {
        stt["plan"] = p;
    }
    stt["tune"] = json!({"state": "done", "report": rep, "text": text, "note": note});
}
