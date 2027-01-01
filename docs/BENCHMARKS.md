# Benchmarks

**No benchmark, speedup or quality number has been measured or published yet.**
This file gives the exact commands to measure on a Poco F6 (12 GB, HyperOS) and an
empty table to record the results. Fill in only numbers you measured, with the
build and the date. Do not put estimates in the table.

## Files on the phone

The app (`ModelInstaller.kt`, `EngineService.kt`) puts the model in its external
files directory:

| File | Path on the phone |
| --- | --- |
| Model | `/sdcard/Android/data/ai.glint.app/files/glimmer-1.5-30b.glint` |
| Tokenizer | `/sdcard/Android/data/ai.glint.app/files/tokenizer.json` |
| Drafter | `/sdcard/Android/data/ai.glint.app/files/assistant/model.safetensors` and `config.json` |
| Tuning file | `/sdcard/Android/data/ai.glint.app/files/glint-tune.json` |

`/sdcard/Android/data/ai.glint.app/files` is the same folder as
`/storage/emulated/0/Android/data/ai.glint.app/files`. The app runs the engine
from `libglint.so` inside the APK; that file cannot be executed from `adb shell`.
To run the CLI on the phone, build the static fallback and copy it to
`/data/local/tmp`:

```sh
rustup target add aarch64-unknown-linux-musl
cargo build --release --target aarch64-unknown-linux-musl
adb push target/aarch64-unknown-linux-musl/release/glint /data/local/tmp/glint
adb shell chmod 755 /data/local/tmp/glint
```

The engine reads `glint-tune.json` next to the model, so a previous speed test
changes the threads, GPU/NPU share and RAM budget that `glint bench` uses. Record in
the table whether a tuning file was present.

On Android 11 and later some phones block shell access to
`/sdcard/Android/data`. If a command below says "Permission denied" or "No such
file", run it from a shell that can read the folder (for example Termux with
storage access) or check the path. Do not copy the model to another folder just
for a test unless the phone forces you to; record the path you used.

Stop the app's engine before running `glint bench` or your own `glint serve`:
two engines in RAM give false numbers and can make Android swap memory.

## 1. Speed test (app)

1. Open Glint, go to **Home**.
2. Find the **Speed test** panel and tap **Run speed test** (the button says
   "Waiting for the engine…" until the engine is ready).
3. Keep Glint open on this screen until the test finishes. The speed test measures flash
   reads (direct and buffered, lanes, chunk sizes), compute thread counts
   (4–8 threads), Adreno GPU shares and Hexagon NPU shares, applies the new threads,
   chosen accelerator and RAM plan live, and times a 48-token reply with thinking off.
4. When the panel shows **Tuned for this phone**, tap **Copy report** and keep
   the text with the results table. The report includes one NPU line; if the APK
   has the QNN HTP runtime (see [NPU.md](NPU.md)), the tuner also runs the
   CPU-vs-NPU check and only stores a positive `npu_share` when the max relative
   error is below `3e-3` and the split passes its speed comparison against the
   CPU and GPU choices. When the NPU is chosen, the report line shows the error
   and synthetic timings; see [NPU.md](NPU.md) for what they mean.

CLI alternative (same tuner as `glint tune`, writes `glint-tune.json` next to
the model, which needs write access there):

```sh
adb shell /data/local/tmp/glint tune /sdcard/Android/data/ai.glint.app/files/glimmer-1.5-30b.glint
```

The static musl binary above cannot load the QNN libraries, so this CLI `tune`
measures CPU and GPU only. To measure the NPU from the CLI, use the bionic
binary and the QNN environment from [NPU.md](NPU.md).

## 2. Bench (`glint bench --json`)

With the app's engine stopped, run the short built-in benchmark (prompt "Write
a haiku about a phone that thinks.", up to 64 new tokens, thinking strength
low) and keep the JSON clean on stdout:

```sh
adb shell '/data/local/tmp/glint bench /sdcard/Android/data/ai.glint.app/files/glimmer-1.5-30b.glint --json > /data/local/tmp/bench.json 2> /data/local/tmp/bench.log'
adb pull /data/local/tmp/bench.json
```

`glint bench` without `--json` prints the generated text and a short text
summary instead. Run each test more than once if you want to show variance,
and add one row per run. For an NPU run, use the bionic binary and the
`--npu <share>` command in [NPU.md](NPU.md); `config.npu_share` in the JSON shows
which share was active. The CPU-only baseline is `--npu off --gpu off`.

The JSON object has these fields:

- `schema` (1), `version` (glint version)
- `config`: `model`, `ctx`, `ring`, `draft_max`, `drafter`, `drafter_gb`,
  `gpu_share`, `npu_share`, `effort`, `max_new`, `prompt`, `sampler` (`temperature`,
  `top_p`, `top_k`, `seed`)
- `thread_counts`: `compute`, `default_big_cores`, `cpu`
- `prefill`: `prompt_tokens`, `reused_tokens`, `seconds`, `tok_s`
- `decode`: `tokens`, `seconds`, `tok_s`, `passes`, `tokens_per_pass`,
  `accepted`, `drafted`
- `timing`: `fwd_s`, `io_wait_s`, `draft_s`
- `streaming`: `bytes`, `gb`, `busy_seconds`, `gb_s` (weights read from flash)
- `plan`: `layers_in_ram`, `layers_total`, `layers_streamed`,
  `streamed_bytes_per_pass`, `streamed_gb_per_pass`, `budget_gb`, `ring`,
  `lm_head_pinned`, `summary`
- `kv_mb` (KV cache size)

Engine log lines go to stderr, not stdout. A clean JSON stdout can be checked
with `python3 -c "import json; d=json.load(open('bench.json')); print(d['decode']['tok_s'])"`.

## 3. 1280-token prompt (prefill)

This measures prefill of a prompt whose user content is exactly 1280 tokens by
`glint tokenize`. Use a fresh engine so the first request reuses no cached
prefix. Run these commands on the phone in Termux (install Python 3 and curl there
with `pkg install python curl`), or in another shell on the phone that has
Python 3 and curl.

Step 1: build the prompt and the request file:

```sh
python3 - <<'PY' > /tmp/glint-prompt-request.json
import json, subprocess, sys
GLINT = "/data/local/tmp/glint"
TOK = "/sdcard/Android/data/ai.glint.app/files/tokenizer.json"
p = subprocess.Popen([GLINT, "tokenize", TOK], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
def count(text):
    p.stdin.write(json.dumps(text) + "\n")
    p.stdin.flush()
    return len(json.loads(p.stdout.readline()))
words = ["the","a","of","to","and","in","is","it","that","for","on","with","as","was","at","by","be","this","from","or","an","are","not","but","have","has","had","they","you","we","he","she","his","her","their","its","one","two","new","old","time","day","way","man","life","world","hand","part","child","eye","place","work","week","case","point","group","fact","number","air","water","line","light","sound","house","home","room","road","city","night","morning","long","great","little","own","other","good","high","small","large","next","early","young","important","few","public","bad","same","able"]
text, n, i = "", 0, 0
while n < 1280:
    w = words[i % len(words)]
    i += 1
    cand = (text + " " + w).strip()
    c = count(cand)
    if c == n + 1:
        text, n = cand, c
    if i > 200000:
        sys.exit("could not build a 1280-token prompt with this word list")
if count(text) != 1280:
    sys.exit("prompt is not 1280 tokens")
p.stdin.close()
p.wait()
print(json.dumps({
    "model": "glimmer_1_5",
    "messages": [{"role": "user", "content": text}],
    "max_tokens": 1,
    "stream": False,
}))
PY
```

Step 2: start a fresh server on the phone and wait until it is ready:

```sh
/data/local/tmp/glint serve /sdcard/Android/data/ai.glint.app/files/glimmer-1.5-30b.glint \
  --port 8377 --sessions /data/local/tmp/glint-sessions \
  > /data/local/tmp/glint-serve.log 2>&1 &
# wait until this prints "state":"ready" (loading can take a while)
curl -s http://127.0.0.1:8377/health
```

Step 3: send the request and print the prefill numbers:

```sh
curl -s http://127.0.0.1:8377/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d @/tmp/glint-prompt-request.json > /tmp/glint-long-reply.json
python3 - <<'PY'
import json
u = json.load(open("/tmp/glint-long-reply.json"))["usage"]
g = u["glint"]
n = u["prompt_tokens"] - g["reused"]
print("prompt_tokens", u["prompt_tokens"], "completion_tokens", u["completion_tokens"],
      "reused", g["reused"], "prefill_s", g["prefill_s"],
      "prefill_tok_s", round(n / g["prefill_s"], 2) if g["prefill_s"] else 0.0)
PY
```

`usage.prompt_tokens` includes the chat template tokens on top of the 1280
prompt tokens, and `prefill_tok_s` is `(prompt_tokens - reused) / prefill_s`.
The request asks for one completion token, so the reply itself is short.

To use the engine the app already runs on `127.0.0.1:8377`, skip Step 2, but
restart the engine in the app first and send this request before any other
chat, so no earlier chat is cached. Stop your own server afterwards with
`kill %1` (or close its shell).

If you start the server with `--token VALUE` (or the environment variable
`GLINT_TOKEN=VALUE`), every `/v1/*` request needs
`-H 'Authorization: Bearer VALUE'`; `/health` stays open. The app's own engine
service starts without a token and listens on `127.0.0.1` only.

## Results

Fill in only measured values. One row per run. State the build (APK version or
git commit), the date, the exact test, the result, and any notes (tuning file
present, ambient temperature, memory state, errors).

| Date | Build | Device / OS | Test | Result | Notes |
| --- | --- | --- | --- | --- | --- |

## Not measured yet

- No tokens/s, prefill speed, drafter acceptance, speedup or GPU-share gain on
  the Poco F6 (or any other phone) is recorded in this repository.
- No NPU result is recorded in this repository: no NPU speed or share gain, no
  `glint nputest` output, and no CPU-vs-NPU max relative error against the `3e-3`
  threshold. The NPU path is in `main` and may be in the rebuilt v0.3.6 APK
  (which is built from `main`), but it has no bundled QNN runtime libraries and
  has not been run on a phone here. [NPU.md](NPU.md) gives the commands.
- No quality or accuracy score of the quantized model is recorded here.
- The commands above were not run on a Poco F6 as part of writing this file;
  only the JSON code path, the CLI flags and the unit tests were checked on a
  PC. Record any command that needs a path change on the phone.
