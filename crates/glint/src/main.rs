mod server;

use glint_core::chat::{ChatOptions, Event, Message};
use glint_core::engine::{Engine, GenParams};
use glint_core::model::Model;
use glint_core::sampler::SamplerCfg;
use glint_core::store::{auto_budget, Store};
use glint_core::tokenizer::Tokenizer;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

const USAGE: &str = "glint — Muse Glimmer 1.5 inference engine

USAGE:
  glint convert <Muse-Glimmer-1.5-30B-INT4 dir> <out.glint>
  glint chat    <model.glint> [options]
  glint serve   <model.glint> [options] [--port 8377] [--host 127.0.0.1] [--token VALUE]
  glint bench   <model.glint> [options] [--json]
  glint plan    <model.glint> [--budget-gb N]
  glint tune    <model.glint>             (measure flash/cores/GPU/NPU, writes glint-tune.json)
  glint diag                             (JSON: CPU, memory, NPU report)
  glint gputest [T] [share]              (CPU vs GPU layer check)
  glint nputest [T] [share] [--json]     (CPU vs Hexagon NPU layer check; T 2..16, share 0.0005..1)
  glint kbench  [threads]                (synthetic layer matmul timings)
  glint tokenize <tokenizer.json>        (JSON strings on stdin -> token ids)
  GLINT_TEXT=\"...\" glint logits <model.glint>  (top-5 next-token logits)
  glint fetchplan <meta dir> <out.glint>   (phone install: ranges to download)

OPTIONS:
  --tokenizer <path>    tokenizer.json (default: next to the model)
  --budget-gb <N>       RAM for weights + drafter (default: auto, keeps 2.5 GB free)
  --ring <N>            streaming buffers (default 2)
  --threads <N>         compute threads (default: one per big core)
  --ctx <N>             max context tokens (default 32768)
  --effort <e>          reasoning effort off|low|medium|high|xhigh (default high)
  --draft <N>           max speculative tokens per pass (default 15, 0 = off)
  --drafter <dir|none>  DFlash-2 drafter dir (default: <model dir>/assistant)
  --sessions <dir>      where parked chats' caches go (default: <model dir>/sessions)
  --gpu <share|off>     share of each multi-token matmul on the GPU (default: from glint-tune.json)
  --npu <share|off>     share of each multi-token matmul on the Hexagon NPU: off, 0, or
                        [0.0005, 1] (default: from glint-tune.json; rounds to 0.1% steps;
                        positive values below 0.0005 are rejected; needs the QNN HTP libraries,
                        see docs/NPU.md; falls back to the GPU or CPU when unavailable)
  --token <value>       require \"Authorization: Bearer <value>\" on /v1/* (default: GLINT_TOKEN env;
                        unset or empty = off)
  --temp/--top-k/--top-p/--seed  sampling (defaults 1.0 / 64 / 0.95)
  --json                (bench, nputest) print one JSON object instead of text
";

fn usage_exit() -> ! {
    eprint!("{USAGE}");
    std::process::exit(2);
}

pub struct Opts {
    pub model: PathBuf,
    pub tokenizer: PathBuf,
    pub budget: u64,
    /// true when --budget-gb was given: use it even if RAM is short
    pub budget_fixed: bool,
    pub ring: usize,
    pub threads: usize,
    pub ctx: usize,
    pub effort: String,
    pub draft: usize,
    pub sampler: SamplerCfg,
    pub port: u16,
    pub host: String,
    pub drafter: Option<PathBuf>,
    pub sessions: Option<PathBuf>,
    /// GPU share of each matmul (0 = off); from glint-tune.json unless --gpu is given
    pub gpu: f32,
    /// Hexagon NPU share of each matmul (0 = off); from glint-tune.json unless --npu is given
    pub npu: f32,
    /// true when --json was given: bench prints one JSON object
    pub json: bool,
    /// Required bearer token for /v1/* (None = no authentication)
    pub token: Option<String>,
}

/// Pick the API token: an explicit --token wins over GLINT_TOKEN, and an empty
/// value turns authentication off.
pub fn pick_token(flag: Option<String>, env: Option<String>) -> Option<String> {
    match flag {
        Some(v) => Some(v).filter(|s| !s.is_empty()),
        None => env.filter(|s| !s.is_empty()),
    }
}

/// True when a positive share is below 0.0005: `npu::enable` stores shares in
/// steps of 1/1000 rounded to the nearest step, so such a share rounds to 0 and
/// turns the NPU off.
pub fn share_rounds_to_zero(share: f32) -> bool {
    share > 0.0 && (share * 1000.0).round() < 1.0
}

/// Parse a `--npu` value: `off`, 0, or a finite share in [0, 1]. A positive
/// share below 0.0005 is rejected: it rounds to 0 (NPU off) in `npu::enable`,
/// so accepting it would log "NPU requested" when the NPU is simply off.
pub fn parse_npu_value(v: &str) -> Result<f32, String> {
    let s = v.trim();
    if s.eq_ignore_ascii_case("off") {
        return Ok(0.0);
    }
    match s.parse::<f32>() {
        Ok(x) if x.is_finite() && (0.0..=1.0).contains(&x) => {
            if share_rounds_to_zero(x) {
                Err(format!(
                    "share {x} is below 0.0005 and rounds to 0 (NPU off); use a share of at least 0.0005 (0.1% steps), or 'off'"
                ))
            } else {
                Ok(x)
            }
        }
        Ok(x) => Err(format!("share must be between 0 and 1, got {x}")),
        Err(_) => Err(format!("expected a share in (0, 1] or 'off', got '{v}'")),
    }
}

fn parse(args: &[String]) -> Opts {
    let model = PathBuf::from(args.first().expect("model path"));
    let mut o = Opts {
        tokenizer: model
            .parent()
            .unwrap_or(Path::new("."))
            .join("tokenizer.json"),
        model,
        budget: auto_budget(3 << 29),
        budget_fixed: false,
        ring: 2,
        threads: glint_core::cpu::default_threads(),
        ctx: 32768,
        effort: "high".into(),
        draft: 15,
        sampler: SamplerCfg::default(),
        port: 8377,
        host: "127.0.0.1".into(),
        drafter: None,
        sessions: None,
        gpu: 0.0,
        npu: 0.0,
        json: false,
        token: pick_token(None, std::env::var("GLINT_TOKEN").ok()),
    };
    let dir = o.model.parent().unwrap_or(Path::new(".")).to_path_buf();
    if dir.join("assistant/model.safetensors").exists() {
        o.drafter = Some(dir.join("assistant"));
    }
    o.sessions = Some(dir.join("sessions"));
    o.threads = glint_core::cpu::default_threads();
    // settings measured on this phone by `glint tune` / the app's speed test
    if let Some(t) = glint_core::diag::Tune::load(&o.model) {
        t.apply_io();
        o.threads = t.threads.max(1);
        o.gpu = t.gpu_share;
        o.npu = t.npu_share;
        if let Some(b) = t.budget_gb {
            o.budget = (b * 1e9) as u64;
        }
    }
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--json" {
            o.json = true;
            i += 1;
            continue;
        }
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--tokenizer" => o.tokenizer = v.into(),
            "--budget-gb" => {
                o.budget = (v.parse::<f64>().unwrap() * 1e9) as u64;
                o.budget_fixed = true;
            }
            "--ring" => o.ring = v.parse().unwrap(),
            "--threads" => o.threads = v.parse().unwrap(),
            "--ctx" => o.ctx = v.parse().unwrap(),
            "--effort" => o.effort = v,
            "--draft" => o.draft = v.parse().unwrap(),
            "--temp" => o.sampler.temperature = v.parse().unwrap(),
            "--top-k" => o.sampler.top_k = v.parse().unwrap(),
            "--top-p" => o.sampler.top_p = v.parse().unwrap(),
            "--seed" => o.sampler.seed = v.parse().unwrap(),
            "--port" => o.port = v.parse().unwrap(),
            "--host" => o.host = v,
            "--drafter" => o.drafter = if v == "none" { None } else { Some(v.into()) },
            "--sessions" => o.sessions = Some(v.into()),
            "--gpu" => o.gpu = if v == "off" { 0.0 } else { v.parse().unwrap() },
            "--npu" => match parse_npu_value(&v) {
                Ok(x) => o.npu = x,
                Err(e) => {
                    eprintln!("bad --npu value: {e}\n{USAGE}");
                    std::process::exit(2);
                }
            },
            "--token" => o.token = pick_token(Some(v), None),
            x => {
                eprintln!("unknown option {x}\n{USAGE}");
                std::process::exit(2);
            }
        }
        i += 2;
    }
    o
}

pub fn load_engine(o: &Opts, log: &mut dyn FnMut(&str)) -> Result<Engine, String> {
    let tok = Tokenizer::from_file(&o.tokenizer)?;
    log("tokenizer ready");
    log(&format!(
        "cpu: {}, {} compute threads",
        glint_core::cpu::describe(),
        o.threads
    ));
    // One accelerator at a time: the NPU takes the tail rows if it is on, else the GPU.
    // If the NPU was asked for but cannot start, the GPU (then the CPU) is used.
    let npu_on = o.npu > 0.0 && glint_core::npu::enable(o.npu);
    if npu_on {
        glint_core::gpu::enable(0.0);
        log(&format!(
            "NPU on: {} takes {:.0}% of each multi-token matmul",
            glint_core::npu::describe(),
            glint_core::npu::share() * 100.0
        ));
    } else {
        if share_rounds_to_zero(o.npu) {
            log(&format!(
                "NPU off: share {} rounds to 0 (below 0.0005)",
                o.npu
            ));
        } else if o.npu > 0.0 {
            let why =
                glint_core::npu::unavailable_reason().unwrap_or_else(glint_core::npu::describe);
            log(&format!(
                "NPU requested but unavailable ({why}); using the GPU or CPU"
            ));
        } else if glint_core::npu::share() > 0.0 {
            glint_core::npu::enable(0.0);
        }
        if o.gpu > 0.0 && glint_core::gpu::enable(o.gpu) {
            log(&format!(
                "GPU on: {} takes {:.0}% of each multi-token matmul",
                glint_core::gpu::describe(),
                glint_core::gpu::share() * 100.0
            ));
        } else {
            log(&format!("GPU off ({})", glint_core::gpu::describe()));
        }
    }
    let mut budget = o.budget;
    let mut drafter_b = 0u64;
    let drafter = match &o.drafter {
        Some(d) if o.draft > 0 => {
            log("loading DFlash-2 drafter");
            let t = std::time::Instant::now();
            match glint_core::draft::Drafter::load(d, glint_core::q4::MAX_T) {
                Ok(dr) => {
                    let b = dr.resident_bytes() as u64;
                    drafter_b = b;
                    log(&format!(
                        "drafter ready: {:.2} GB in {:.1}s",
                        b as f64 / 1e9,
                        t.elapsed().as_secs_f64()
                    ));
                    budget = budget.saturating_sub(b);
                    Some(dr)
                }
                Err(e) => {
                    log(&format!("drafter unavailable ({e}); using n-gram drafting"));
                    None
                }
            }
        }
        _ => None,
    };
    let h = glint_core::format::read_header(&o.model)?;
    let layer = h.layers.iter().map(|r| r.len).max().unwrap_or(1);
    let floor = h.lm_head.len + layer * o.ring.max(2) as u64;
    if !o.budget_fixed {
        // A tuned or auto budget is only a wish: never load more than the phone
        // can hold right now, or Android swaps the weights to flash. Keep at
        // least the LM head and the stream buffers so a pass still overlaps.
        let room =
            auto_budget((glint_core::diag::RESERVE_GB * 1e9) as u64).saturating_sub(drafter_b);
        budget = budget.min(room).max(floor);
        log(&format!(
            "RAM budget for this start: {:.1} GB (weights + drafter)",
            (budget + drafter_b) as f64 / 1e9
        ));
    }
    if npu_on {
        let reserve = glint_core::npu::reserve_bytes(&h.config, glint_core::npu::share());
        if reserve > 0 {
            let before = budget;
            budget = budget.saturating_sub(reserve).max(floor);
            if before > budget {
                log(&format!(
                    "NPU weight buffers reserve {:.2} GB of RAM",
                    (before - budget) as f64 / 1e9
                ));
            }
        }
        match glint_core::npu::prewarm(&h.config) {
            Ok(()) => log("NPU graphs ready"),
            Err(e) => log(&format!(
                "NPU graph preparation failed for some shapes: {e}"
            )),
        }
    }
    let store = Store::open(&o.model, budget, o.ring, |m| log(m))?;
    let model = Model::new(store, o.threads);
    let mut e = Engine::new(model, tok, o.ctx);
    e.draft_max = o.draft;
    e.session_dir = o.sessions.clone();
    if let Some(d) = drafter {
        e.attach_drafter(d);
    }
    Ok(e)
}

fn today() -> String {
    // civil date from unix time (UTC)
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64;
    let z = secs / 86400 + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    format!("{:04}-{:02}-{:02}", if m <= 2 { y + 1 } else { y }, m, d)
}

pub fn chat_options(effort: &str) -> ChatOptions {
    let off = matches!(effort, "off" | "none" | "no");
    ChatOptions {
        reasoning_effort: if off { "low".into() } else { effort.into() },
        think: !off,
        current_date: Some(today()),
        ..Default::default()
    }
}

pub struct NpuTestArgs {
    pub t: usize,
    pub share: f32,
    pub json: bool,
}

/// Parse `glint nputest [T] [share] [--json]`. T must be 2..16 (the NPU path only
/// takes 2..16 tokens; single-token decode stays on the CPU) and share in
/// [0.0005, 1] (`off`/0 is not accepted here: nputest must exercise the NPU).
fn parse_nputest_args(rest: &[String]) -> Result<NpuTestArgs, String> {
    let mut t = 16usize;
    let mut share = 0.3f32;
    let mut json = false;
    let mut pos = Vec::new();
    for a in rest {
        if a == "--json" {
            json = true;
        } else if a.starts_with("--") {
            return Err(format!("unknown option {a}"));
        } else {
            pos.push(a.as_str());
        }
    }
    if pos.len() > 2 {
        return Err("expected at most: nputest [T] [share] [--json]".into());
    }
    if let Some(s) = pos.first() {
        t = s
            .parse::<usize>()
            .map_err(|_| format!("bad token count '{s}' (expected 2..16)"))?;
    }
    if let Some(s) = pos.get(1) {
        share = s
            .parse::<f32>()
            .ok()
            .filter(|x| x.is_finite() && *x >= 0.0005 && *x <= 1.0 && !share_rounds_to_zero(*x))
            .ok_or_else(|| {
                format!(
                    "bad share '{s}' (expected a share in [0.0005, 1], e.g. 0.3; shares round to 0.1% steps and values below 0.0005 would round to 0 = off)"
                )
            })?;
    }
    if !(2..=16).contains(&t) {
        return Err(format!("token count T must be between 2 and 16, got {t} (single-token decode stays on the CPU)"));
    }
    Ok(NpuTestArgs { t, share, json })
}

/// Why an `nputest` run that returned numbers must still count as a failure: no
/// NPU matmul launched (nothing was proved), or the NPU path was disabled by a
/// QNN error during the run (so the numbers are not a working NPU result).
fn nputest_failure(
    launches_before: u64,
    launches_after: u64,
    disabled: Option<&str>,
) -> Option<String> {
    if let Some(reason) = disabled {
        return Some(format!("NPU disabled during nputest: {reason}"));
    }
    if launches_after <= launches_before {
        return Some(
            "no NPU matmul ran (nputest needs a working QNN HTP path; set GLINT_NPU_DEBUG=1 for the QNN error)"
                .into(),
        );
    }
    None
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("");
    let rest = if args.len() > 1 { &args[1..] } else { &[] };
    match cmd {
        "convert" => {
            if rest.len() < 2 {
                eprintln!("{USAGE}");
                std::process::exit(2);
            }
            glint_core::format::convert(Path::new(&rest[0]), Path::new(&rest[1]), |m| {
                eprintln!("{m}")
            })
            .unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1)
            });
            let tk = Path::new(&rest[0]).join("tokenizer.json");
            if tk.exists() {
                let dst = Path::new(&rest[1])
                    .parent()
                    .unwrap_or(Path::new("."))
                    .join("tokenizer.json");
                if dst != tk {
                    std::fs::copy(&tk, &dst).ok();
                }
            }
        }
        "fetchplan" => {
            // glint fetchplan <meta dir with config/index/*.header> <out.glint>
            if rest.len() < 2 {
                usage_exit();
            }
            let lay = glint_core::format::fetch_plan(Path::new(&rest[0]), Path::new(&rest[1]))
                .unwrap_or_else(|e| {
                    eprintln!("error: {e}");
                    std::process::exit(1)
                });
            for c in &lay.copies {
                println!(
                    "{}",
                    serde_json::json!({"file": c.file, "start": c.src_start, "end": c.src_end, "dst": c.dst})
                );
            }
        }
        "plan" => {
            if rest.is_empty() {
                usage_exit();
            }
            let o = parse(rest);
            let h = glint_core::format::read_header(&o.model).unwrap();
            let p = glint_core::store::make_plan(&h, o.budget, o.ring);
            println!("{}", p.describe());
        }
        "chat" => {
            if rest.is_empty() {
                usage_exit();
            }
            cmd_chat(parse(rest))
        }
        "bench" => {
            if rest.is_empty() {
                usage_exit();
            }
            cmd_bench(parse(rest))
        }
        "kbench" => {
            // synthetic kernel benchmark: one decoder layer's matmuls from RAM
            use glint_core::q4::{matmul, QAct, Q4};
            let threads: usize = rest.first().and_then(|x| x.parse().ok()).unwrap_or(2);
            let pool = glint_core::pool::Pool::new(threads);
            let shapes = [
                (4096usize, 6656usize),
                (256, 6656),
                (256, 6656),
                (4096, 6656),
                (6656, 4096),
                (19968, 6656),
                (19968, 6656),
                (6656, 19968),
            ];
            let bufs: Vec<(Vec<u8>, Vec<u16>)> = shapes
                .iter()
                .map(|&(n, k)| (vec![0x5au8; n * k / 2], vec![0x2000u16; n * k / 256]))
                .collect();
            let ws: Vec<Q4> = shapes
                .iter()
                .zip(&bufs)
                .map(|(&(n, k), b)| Q4 {
                    n,
                    k,
                    packed: b.0.as_ptr(),
                    scale: b.1.as_ptr(),
                    offset: b.1.as_ptr(),
                })
                .collect();
            let bytes: usize = ws.iter().map(|w| w.bytes()).sum();
            for t in [1usize, 4, 9, 16, 64] {
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let st = std::time::Instant::now();
                    for w in &ws {
                        let x = vec![0.3f32; t * w.k];
                        let mut a = QAct::new();
                        a.quantize(&x, t, w.k);
                        let mut out = vec![0f32; t * w.n];
                        matmul(&pool, w, &a, &mut out);
                    }
                    best = best.min(st.elapsed().as_secs_f64());
                }
                let macs = (bytes as f64 * 2.0 / 1.03) * t as f64;
                println!("T={t:3}: {:.1} ms/layer  -> x52 = {:.2} s/pass  ({:.1} GB/s weights, {:.0} GMAC/s)", best * 1e3, best * 52.0, bytes as f64 / best / 1e9, macs / best / 1e9);
            }
        }
        "tune" => {
            // glint tune <model.glint> : measure flash/cores/GPU and write glint-tune.json
            if rest.is_empty() {
                usage_exit();
            }
            let model = PathBuf::from(&rest[0]);
            let prev = glint_core::diag::Tune::load(&model).unwrap_or_default();
            match glint_core::diag::tune(&model, &prev, 0.0, |m| eprintln!("[tune] {m}")) {
                Ok(r) => println!("{}", glint_core::diag::text_report(&r.report)),
                Err(e) => eprintln!("tune failed: {e}"),
            }
        }
        "diag" => println!(
            "{}",
            serde_json::to_string_pretty(&glint_core::diag::system()).unwrap()
        ),
        "gputest" => {
            let t: usize = rest.first().and_then(|x| x.parse().ok()).unwrap_or(16);
            let share: f32 = rest.get(1).and_then(|x| x.parse().ok()).unwrap_or(0.3);
            match glint_core::diag::gpu_selftest(glint_core::cpu::default_threads(), share, t) {
                Ok((e, c, g)) => println!("{}\nmax rel error {e:.3e} | layer cpu {:.1} ms, cpu+gpu({share}) {:.1} ms | gpu launches {}", glint_core::gpu::describe(), c * 1e3, g * 1e3, glint_core::gpu::LAUNCHES.load(std::sync::atomic::Ordering::Relaxed)),
                Err(e) => println!("GPU {e}"),
            }
        }
        "nputest" => {
            let a = match parse_nputest_args(rest) {
                Ok(a) => a,
                Err(e) => {
                    eprintln!("nputest: {e}");
                    std::process::exit(2);
                }
            };
            let threads = glint_core::cpu::default_threads();
            let (t, share) = (a.t, a.share);
            let launches_before =
                glint_core::npu::LAUNCHES.load(std::sync::atomic::Ordering::Relaxed);
            match glint_core::diag::npu_selftest(threads, share, t) {
                Ok((e, c, g)) => {
                    let launches =
                        glint_core::npu::LAUNCHES.load(std::sync::atomic::Ordering::Relaxed);
                    let disabled = glint_core::npu::unavailable_reason();
                    if let Some(msg) =
                        nputest_failure(launches_before, launches, disabled.as_deref())
                    {
                        if a.json {
                            println!("{}", serde_json::json!({"error": msg, "pass": false}));
                        }
                        eprintln!("nputest: {msg}");
                        std::process::exit(1);
                    }
                    let limit = glint_core::diag::NPU_MAX_ERROR;
                    let pass = e < limit;
                    let device = glint_core::npu::describe();
                    if a.json {
                        let v = serde_json::json!({
                            "device": device, "threads": threads, "tokens": t, "share": share,
                            "max_rel_error": e, "limit": limit, "pass": pass,
                            "cpu_layer_ms": c * 1e3, "split_layer_ms": g * 1e3, "npu_launches": launches,
                        });
                        println!("{}", serde_json::to_string(&v).unwrap());
                    } else {
                        println!("{device}");
                        println!(
                            "max rel error {e:.3e} (limit {limit:.1e}, {}) | layer cpu {:.1} ms, cpu+npu({share}) {:.1} ms | npu launches {launches}",
                            if pass { "pass" } else { "fail" },
                            c * 1e3,
                            g * 1e3
                        );
                    }
                    if !pass {
                        std::process::exit(1);
                    }
                }
                Err(e) => {
                    if a.json {
                        println!("{}", serde_json::json!({"error": e, "pass": false}));
                    }
                    eprintln!("nputest: {e}");
                    std::process::exit(1);
                }
            }
        }
        "tokenize" => {
            // glint tokenize <tokenizer.json>  (reads lines of JSON strings on stdin)
            if rest.is_empty() {
                usage_exit();
            }
            let t = Tokenizer::from_file(Path::new(&rest[0])).unwrap();
            for line in std::io::stdin().lock().lines() {
                let s: String = serde_json::from_str(&line.unwrap()).unwrap();
                let ids = t.encode(&s);
                println!("{}", serde_json::to_string(&ids).unwrap());
            }
        }
        "logits" => {
            // GLINT_TEXT="..." glint logits <model> : top-5 next-token logits (validation)
            if rest.is_empty() {
                usage_exit();
            }
            let text =
                std::env::var("GLINT_TEXT").unwrap_or_else(|_| "The capital of France is".into());
            let o = parse(rest);
            let mut e = load_engine(&o, &mut |m| eprintln!("[glint] {m}")).unwrap();
            let mut ids = vec![e.model.cfg.bos];
            ids.extend(e.tok.encode(&text));
            println!("ids {:?}", ids);
            let f = e.model.forward(&ids, &mut e.kv, ids.len());
            let v = e.model.cfg.vocab;
            for p in 0..f.n {
                let row = &f.logits[p * v..(p + 1) * v];
                let mut idx: Vec<usize> = (0..v).collect();
                idx.sort_by(|a, b| row[*b].partial_cmp(&row[*a]).unwrap());
                let top: Vec<String> = idx[..5]
                    .iter()
                    .map(|&i| format!("{}:{:?}={:.3}", i, e.tok.decode(&[i as u32]), row[i]))
                    .collect();
                println!("pos {p}: {}", top.join("  "));
            }
        }
        "serve" => {
            if rest.is_empty() {
                usage_exit();
            }
            let o = parse(rest);
            server::serve(o);
        }
        _ => eprint!("{USAGE}"),
    }
}

fn cmd_chat(o: Opts) {
    let mut e = load_engine(&o, &mut |m| eprintln!("[glint] {m}")).unwrap_or_else(|err| {
        eprintln!("error: {err}");
        std::process::exit(1)
    });
    let mut history: Vec<Message> = Vec::new();
    let cancel = AtomicBool::new(false);
    let stdin = std::io::stdin();
    loop {
        print!("\n\x1b[1myou ›\x1b[0m ");
        std::io::stdout().flush().ok();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let line = line.trim().to_string();
        if line.is_empty() {
            continue;
        }
        if line == "/reset" {
            history.clear();
            continue;
        }
        history.push(Message {
            role: "user".into(),
            content: line,
            ..Default::default()
        });
        let mut reply = String::new();
        let mut thought = String::new();
        let params = GenParams {
            max_new: 4096,
            sampler: o.sampler.clone(),
        };
        let st = e.chat(
            &history,
            &chat_options(&o.effort),
            &params,
            &cancel,
            &mut |done, total| eprint!("\r\x1b[2mreading prompt {done}/{total}\x1b[0m"),
            &mut |ev, _| {
                match ev {
                    Event::ChannelStart(c) if c == "self" => print!("\n\x1b[2m"),
                    Event::ChannelStart(_) => print!("\x1b[0m\n"),
                    Event::Text { channel, text } => {
                        print!("{text}");
                        if channel == "user" {
                            reply.push_str(text);
                        } else if channel == "self" {
                            thought.push_str(text);
                        }
                    }
                    Event::End => print!("\x1b[0m"),
                }
                std::io::stdout().flush().ok();
                true
            },
        );
        history.push(Message {
            role: "assistant".into(),
            content: reply,
            reasoning: thought,
        });
        eprintln!(
            "\n\x1b[2m[{} tok, {:.2} tok/s, prefill {} tok in {:.1}s, reused {}, {} passes, draft acc {}/{}]\x1b[0m",
            st.gen_tokens, st.tok_per_sec(), st.prompt_tokens - st.reused_tokens, st.prefill_secs,
            st.reused_tokens, st.passes, st.accepted, st.drafted
        );
    }
}

const BENCH_PROMPT: &str = "Write a haiku about a phone that thinks.";
const BENCH_MAX_NEW: usize = 64;

/// JSON must not contain NaN or infinity.
fn finite(x: f64) -> f64 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

/// One machine-readable object with everything `glint bench` measures.
fn bench_json(
    e: &Engine,
    st: &glint_core::engine::Stats,
    o: &Opts,
    prompt: &str,
) -> serde_json::Value {
    use serde_json::json;
    let (io_s, io_b) = e.model.store.io_stats();
    let io_s = finite(io_s);
    let p = &e.model.store.plan;
    let drafter_gb = e
        .drafter
        .as_ref()
        .map(|d| d.resident_bytes() as f64 / 1e9)
        .unwrap_or(0.0);
    let layers_in_ram = p.pinned_count();
    json!({
        "schema": 1,
        "version": env!("CARGO_PKG_VERSION"),
        "config": {
            "model": o.model.display().to_string(),
            "ctx": o.ctx,
            "ring": o.ring,
            "draft_max": o.draft,
            "drafter": e.drafter.is_some(),
            "drafter_gb": finite(drafter_gb),
            "gpu_share": finite(glint_core::gpu::share() as f64),
            "npu_share": finite(glint_core::npu::share() as f64),
            "effort": "low",
            "max_new": BENCH_MAX_NEW,
            "prompt": prompt,
            "sampler": {
                "temperature": finite(o.sampler.temperature as f64),
                "top_p": finite(o.sampler.top_p as f64),
                "top_k": o.sampler.top_k,
                "seed": o.sampler.seed,
            },
        },
        "thread_counts": {
            "compute": e.model.pool.threads(),
            "default_big_cores": glint_core::cpu::default_threads(),
            "cpu": glint_core::cpu::describe(),
        },
        "prefill": {
            "prompt_tokens": st.prompt_tokens,
            "reused_tokens": st.reused_tokens,
            "seconds": finite(st.prefill_secs),
            "tok_s": finite(st.prompt_tokens as f64 / st.prefill_secs),
        },
        "decode": {
            "tokens": st.gen_tokens,
            "seconds": finite(st.gen_secs),
            "tok_s": finite(st.tok_per_sec()),
            "passes": st.passes,
            "tokens_per_pass": finite(st.per_pass()),
            "accepted": st.accepted,
            "drafted": st.drafted,
        },
        "timing": {
            "fwd_s": finite(st.fwd_secs),
            "io_wait_s": finite(st.io_wait_secs),
            "draft_s": finite(st.draft_secs),
        },
        "streaming": {
            "bytes": io_b,
            "gb": finite(io_b as f64 / 1e9),
            "busy_seconds": io_s,
            "gb_s": finite(if io_s > 0.0 { io_b as f64 / 1e9 / io_s } else { 0.0 }),
        },
        "plan": {
            "layers_in_ram": layers_in_ram,
            "layers_total": p.pinned.len(),
            "layers_streamed": p.pinned.len().saturating_sub(layers_in_ram),
            "streamed_bytes_per_pass": p.streamed_bytes_per_pass(),
            "streamed_gb_per_pass": finite(p.streamed_bytes_per_pass() as f64 / 1e9),
            "budget_gb": finite(p.budget as f64 / 1e9),
            "ring": p.ring,
            "lm_head_pinned": p.lm_head_pinned,
            "summary": p.describe(),
        },
        "kv_mb": finite(e.kv.bytes() as f64 / 1e6),
    })
}

fn cmd_bench(o: Opts) {
    let mut e = load_engine(&o, &mut |m| eprintln!("[glint] {m}")).unwrap();
    let cancel = AtomicBool::new(false);
    let msgs = vec![Message {
        role: "user".into(),
        content: BENCH_PROMPT.into(),
        ..Default::default()
    }];
    let params = GenParams {
        max_new: BENCH_MAX_NEW,
        sampler: o.sampler.clone(),
    };
    let quiet = o.json;
    let st = e.chat(
        &msgs,
        &chat_options("low"),
        &params,
        &cancel,
        &mut |_, _| {},
        &mut |ev, _| {
            if !quiet {
                if let Event::Text { text, .. } = ev {
                    print!("{text}");
                    std::io::stdout().flush().ok();
                }
            }
            true
        },
    );
    if o.json {
        let v = bench_json(&e, &st, &o, BENCH_PROMPT);
        println!("{}", serde_json::to_string(&v).unwrap());
        return;
    }
    let (io_s, io_b) = e.model.store.io_stats();
    println!(
        "\nprefill: {} tok in {:.1}s ({:.2} tok/s)\ndecode: {} tok in {:.1}s = {:.3} tok/s over {} passes (draft accepted {}/{})\nstreaming: {:.2} GB in {:.1}s busy ({:.2} GB/s)\nKV cache: {:.1} MB",
        st.prompt_tokens, st.prefill_secs, st.prompt_tokens as f64 / st.prefill_secs,
        st.gen_tokens, st.gen_secs, st.tok_per_sec(), st.passes, st.accepted, st.drafted,
        io_b as f64 / 1e9, io_s, if io_s > 0.0 { io_b as f64 / 1e9 / io_s } else { 0.0 },
        e.kv.bytes() as f64 / 1e6
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_flag_is_parsed_without_a_value() {
        let m = "m.glint".to_string();
        let o = parse(&[m.clone(), "--json".into()]);
        assert!(o.json);
        let o = parse(&[m.clone(), "--json".into(), "--ring".into(), "3".into()]);
        assert!(o.json);
        assert_eq!(o.ring, 3);
        let o = parse(&[m.clone(), "--ring".into(), "3".into(), "--json".into()]);
        assert!(o.json);
        assert_eq!(o.ring, 3);
        assert!(!parse(&[m]).json);
    }

    #[test]
    fn finite_replaces_non_finite_numbers() {
        assert_eq!(finite(1.5), 1.5);
        assert_eq!(finite(f64::NAN), 0.0);
        assert_eq!(finite(f64::INFINITY), 0.0);
    }

    #[test]
    fn npu_flag_accepts_off_and_a_share_between_zero_and_one() {
        assert_eq!(parse_npu_value("0.25"), Ok(0.25));
        assert_eq!(parse_npu_value("off"), Ok(0.0));
        assert_eq!(parse_npu_value("0"), Ok(0.0));
        assert_eq!(parse_npu_value("1"), Ok(1.0));
        assert_eq!(parse_npu_value("0.0005"), Ok(0.0005));
        assert_eq!(parse_npu_value("0.001"), Ok(0.001));
        assert!(parse_npu_value("0.0004").is_err());
        assert!(parse_npu_value("").is_err());
        assert!(parse_npu_value("npu").is_err());
        assert!(parse_npu_value("-0.1").is_err());
        assert!(parse_npu_value("1.5").is_err());
        assert!(parse_npu_value("NaN").is_err());
        assert!(share_rounds_to_zero(0.0004));
        assert!(!share_rounds_to_zero(0.0005));
        assert!(!share_rounds_to_zero(0.0));
        let m = "m.glint".to_string();
        let o = parse(&[m.clone(), "--npu".into(), "0.3".into()]);
        assert_eq!(o.npu, 0.3);
        let o = parse(&[m.clone(), "--npu".into(), "off".into()]);
        assert_eq!(o.npu, 0.0);
    }

    #[test]
    fn nputest_args_are_validated() {
        let a = parse_nputest_args(&[]).unwrap();
        assert_eq!((a.t, a.share, a.json), (16, 0.3, false));
        let a = parse_nputest_args(&["9".into(), "0.5".into(), "--json".into()]).unwrap();
        assert_eq!((a.t, a.share, a.json), (9, 0.5, true));
        let a = parse_nputest_args(&["--json".into(), "16".into(), "1".into()]).unwrap();
        assert_eq!((a.t, a.share, a.json), (16, 1.0, true));
        assert!(parse_nputest_args(&["1".into()]).is_err());
        assert!(parse_nputest_args(&["17".into()]).is_err());
        assert!(parse_nputest_args(&["x".into()]).is_err());
        assert!(parse_nputest_args(&["16".into(), "0".into()]).is_err());
        assert!(parse_nputest_args(&["16".into(), "0.0004".into()]).is_err());
        let a = parse_nputest_args(&["16".into(), "0.0005".into()]).unwrap();
        assert_eq!((a.t, a.share), (16, 0.0005));
        assert!(parse_nputest_args(&["16".into(), "1.2".into()]).is_err());
        assert!(parse_nputest_args(&["16".into(), "0.3".into(), "extra".into()]).is_err());
        assert!(parse_nputest_args(&["--bogus".into()]).is_err());
    }

    #[test]
    fn nputest_failure_requires_a_real_launch_and_no_disable() {
        assert!(nputest_failure(0, 1, None).is_none());
        let no_launch = nputest_failure(3, 3, None).unwrap();
        assert!(no_launch.contains("no NPU matmul ran"), "{no_launch}");
        let disabled = nputest_failure(0, 1, Some("HTP graphExecute failed")).unwrap();
        assert!(disabled.contains("HTP graphExecute failed"), "{disabled}");
        let both = nputest_failure(0, 0, Some("HTP failed")).unwrap();
        assert!(both.contains("NPU disabled during nputest"), "{both}");
    }
}
