# A6000 run 2: every problem we hit, and why

**Run:** `results/20261128T204146Z-local`, on bippu (NVIDIA RTX A6000, driver 555.42.02, torch 2.14.1+cu126).
It started 2026-11-28 15:41, and the GPU monitor's last sample was 2026-11-29 00:08. The model was Qwen2.5-0.5B-Instruct on ShareGPT v3. vLLM 0.32.0 ran in its own venv.

**Provenance:** commit `46049bc`, `git_dirty=false`, GPU not shared at start, `NUM_BLOCKS=8192`.

**Short version:** the job itself ran without a hitch. The build and the GPU gate passed (97 + 703 tests), no section crashed, and there were 0 `FAILED` lines and 325 result files. The problems below are all things the numbers revealed, plus one plotting bug. None of them makes the headline v1 → v2 → CUDA-graphs result wrong.

---

## Problems in this run

### 1. Static arms fail every request at 64 concurrent requests

| | |
|---|---|
| **Symptom** | `ps-contiguous-c64` and `ps-paged-c64`: 672 of 672 requests failed in all 3 runs. `run2.log` has 24 `static batch failed` tracebacks. |
| **Error** | `ValueError: batch of 64 exceeds CacheConfig.max_num_seqs (32)` (`pagedserve/engine.py:291`) |
| **Root cause** | A config mismatch in the benchmark job, not an engine bug. `scripts/explorer_job.sbatch` sweeps `CONCURRENCIES="1 2 4 8 16 32 64"` but never passes `--max-num-seqs`, so `bench/loadgen.py` uses its default of 32. A static arm hands the engine the whole batch at once, and `engine.generate()` rightly refuses a batch bigger than its limit. |
| **Impact** | The static-arm lines stop at 32 on the throughput chart. There's no c64 point for paging alone. |
| **Fix** | Pass `--max-num-seqs 64` (or at least the largest concurrency) to every engine arm. The other option is to drop 64 from the static arms' sweep. A rerun of just `arms` plus the kernel arms at c64 takes about an hour. |

### 2. Every PagedServe arm is slower at 64 requests than at 32, and the HF comparison at 64 is unfair

| | |
|---|---|
| **Symptom** | Continuous batching does 2,542 tok/s at c32 but 2,194 at c64. Its median time to first token (TTFT) jumps from 0.127 s to 1.726 s. The same shape shows up in the kernel arms (v2 + graphs: 4,140 → 3,682) and over HTTP (PagedServe 2,725 → 2,445). |
| **Root cause** | The same 32-sequence cap as problem 1. At c64, only 32 sequences run and the other 32 wait in the queue, so the extra TTFT is queueing time, and throughput drops slightly from the added scheduling work. |
| **Unfair point** | The HF static baseline has no cap, so `hf-static-c64` really runs a batch of 64 (2,194 tok/s). PagedServe is capped at 32 at that point, so the c64 comparison is 64 sequences vs 32. Below 64 the comparison is fair. |
| **Fair point** | The vLLM HTTP server was also started with `--max-num-seqs 32` (`HTTP_MAX_NUM_SEQS`), so PagedServe vs vLLM at c64 is like for like. |
| **Fix** | Same as problem 1: raise `--max-num-seqs` to the top concurrency, or report c64 with a note that the engine was capped at 32. |

### 3. Prefix caching shows no speedup, even though the cache works

| | |
|---|---|
| **Symptom** | With the cache on and off, throughput is about 485 tok/s and median TTFT is about 21 ms at every shared fraction (0, 0.25, 0.5, 0.75, 0.9). The TTFT-vs-prefix chart is flat. |
| **The cache is fine** | At fraction 0.9 the cache hit **96.9% of lookups** and skipped **106,256 prompt tokens** in one run. It does its job. |
| **Root cause 1: prefill isn't the bottleneck** | TTFT barely depends on prompt length. At fraction 0.0 (mean prompt 105 tokens) the median TTFT is 21.0 ms; at fraction 0.9 (mean prompt 528 tokens) it's 20.6 ms with the cache off. Prefilling 400 more tokens on a 0.5B model costs almost nothing on an A6000. TTFT is about two engine steps of fixed overhead (each eager step is about 11 ms), so skipping prefill has nothing to save. |
| **Root cause 2: throughput is set by the arrival rate** | This is an open-loop Poisson test at 4 req/s, so output throughput is about 4 × ~120 tokens ≈ 480 tok/s no matter how fast the engine is. Throughput can't show a cache benefit in this setup by design. |
| **Impact** | No "prefix caching cuts TTFT by X%" claim can come from this run. What we can say: hit rate 97%, 106k prompt tokens not recomputed. |
| **Fix** | Make prefill expensive enough to measure. Options: a much longer shared prefix (`PREFIX_WORDS` of about 1,500 or more, close to the 2,048-token limit), a bigger model (e.g. 7–8B), or running with CUDA graphs on, which removes much of the fixed step cost that hides prefill. Also report prefill compute saved (tokens skipped, or prefill time per request), which shows the effect directly. |

### 4. The KV-cache utilization number is wrong when prefix caching is on

| | |
|---|---|
| **Symptom** | Mean KV utilization is 0.985 with the cache off (fraction 0.9), but 0.269 with it on, and **0.080 with it on at fraction 0.0**, where there were 0 cache hits. A cache with no hits can't change memory use that much. |
| **Root cause** | `BlockManager.num_used_blocks` (`pagedserve/memory/block_manager.py:137`) is `num_blocks - len(free_blocks)`. With prefix caching, a released full block stays cached for reuse and isn't put back on `free_blocks`, so it counts as "used" although nothing holds it. Note that `num_free_blocks` (line 133) already counts those reclaimable blocks as free. The utilization sampler in `bench/pagedserve_backend.py:93` divides live tokens by this inflated count. |
| **Impact** | Only the memory statistic and the KV-utilization chart for cache-on runs. Scheduling uses `num_free_blocks`, which is correct, so no run behaved differently. |
| **Fix** | Compute utilization from blocks a sequence actually references, i.e. subtract `prefix_cache.num_reclaimable`, and add a unit test with caching on. |

### 5. A few HTTP requests "fail" with zero tokens and no error

| | |
|---|---|
| **Symptom** | 7 of 5,376 PagedServe-HTTP requests and 14 of 5,376 vLLM-HTTP requests have `output_tokens=0`, `first_token=None`, `error=None`. They count toward `num_failed`. |
| **Root cause** | The model's first token is end-of-sequence, so the stream ends with no text. It's always the same two prompts: one of 108 tokens, which both servers stop on, and one of 1,144 tokens, which only vLLM stops on. The client (`bench/http_backend.py:186`) doesn't send `ignore_eos`, so the servers stop on EOS. `bench/loadgen.py:209` then marks a request with no tokens as not completed. |
| **Impact** | Small. It's under 0.3% of requests, and output lengths stay close (mean 126.7 tokens for PagedServe vs 123.4 for vLLM at c32), so the tokens/s comparison holds. It does make the result files say "failed" for something that isn't a failure. |
| **Fix** | Either count a clean zero-token stream as completed, keeping `error=None` as the real failure signal, or ask both servers to ignore EOS so every request generates exactly `max_tokens`. vLLM accepts `ignore_eos`; PagedServe's server would need to accept it too. |

### 6. Chart labels for "PS paged" and "PS continuous" were swapped (fixed)

| | |
|---|---|
| **Symptom** | On the first set of charts, the line labelled "PS paged" had the continuous-batching numbers and the other way round. |
| **Root cause** | `bench/plot.py:_infer_arm` guessed the arm from step counts, assuming a static batch finishes in one engine step. It doesn't, so the guess was wrong for these files. |
| **Fix (done, not committed)** | `_infer_arm` now reads the recorded `config.engine.scheduler.static_batching` flag first and only falls back to the guess for old files. There's a new parametrized test in `tests/test_plot.py`; the 43 plot tests and ruff pass. The charts in `docs/charts-a6000-run2/` are regenerated with correct labels. |

### 7. GPU clocks weren't pinned

`WARNING: could not pin clocks` at the start; `run_notes.txt` records `clocks_pinned=false`. The SM clock floated (1,875 MHz of a 2,100 MHz max during the microbenchmark). Runs vary a bit more because of it. Across the 106 arms with 3 good repeats, the median min-to-max throughput spread is 4.6% of the median. 20 arms spread more than 10%, the worst being `preemption/swap_p1024` at 22% (one slow repeat, 518 vs about 660 tok/s) and the low-rate Poisson runs at about 16%. Pinning needs admin rights on bippu. This is the same as run 1 and doesn't invalidate anything, but the report should state it.

---

## Not bugs: performance limits the run measured

These are real results, not mistakes, but they're the next bottlenecks.

| Limit | Evidence |
|---|---|
| **Still 2.8× behind vLLM over HTTP** | At c32: vLLM 7,666 tok/s vs PagedServe 2,725 tok/s. Time per token at c1: vLLM 2.2 ms vs PagedServe 4.1 ms. The gap was about 13× in the shakedown, so v2 + CUDA graphs closed most of it. |
| **v2 kernel reaches only 29% of memory bandwidth at batch 32** | Batch 32, 4,096 tokens: 301 µs, 223 GB/s, against a 768 GB/s peak. It doesn't split the work there (32 × 14 heads is already enough blocks to fill the GPU, by its rule), and each KV head is read once per query head. Qwen has 7 query heads per KV head, so the KV is re-read 7 times. Sharing a KV head across its query heads (GQA sharing) is the known next step. |
| **Without CUDA graphs, the fixed per-step cost dominates at low concurrency** | Time per token at c1: 11.0 ms eager vs 3.6 ms with graphs. Graphs make the engine about 3× faster at c1 and 1.6× faster at c32. |
| **Paging alone doesn't add throughput** | Contiguous 1,243 vs paged 1,191 tok/s at c32, with continuous batching at 2,542. That's what the design predicts: paging saves memory, and the scheduler is what turns that into throughput. |

---

## Problems from the first A6000 run (shakedown, now void), for the record

That run (`results/20261127T071504Z-local`, commit `0e67d76`, dirty tree) was thrown out. Everything below was fixed before run 2.

| Problem | Root cause | Fix |
|---|---|---|
| The PagedServe HTTP server crashed: `No module named 'uvicorn'` | The job installed `.[engine,baseline,dev]` without the `server` extra | Install `.[engine,server,baseline,dev]` (commit `32e8c51`), then rerun the HTTP section |
| Static arms lost whole batches; 320 of 672 failed at c32 | One prompt longer than 2,048 tokens made the engine reject the entire static batch | Prompts that can't fit are filtered before the run, `ContextFilter` records what it dropped, and the engine/server check fit (`46049bc`) |
| CUDA-graph arm: 537–576 of 672 requests failed | `sequence has more than 128 blocks`: long sequences overflowed the graph's fixed block table | Falls back to eager mode for oversized steps (`46049bc`) |
| The CUDA v1 kernel was slower than the Python gather path past 256 tokens | v1 walked tokens one at a time per thread block, so time grew in proportion to context (0.8 GB/s at batch 1) | Replaced by the split-K v2 kernel (`46049bc`): 2.6× faster end to end, about 58× in the microbenchmark |
| `git_dirty=true` in run notes | A local `chmod` on `scripts/fetch_dataset.sh` on bippu | Committed as a mode change, and run notes now count only tracked changes |
| Results copied to the wrong machine | `rsync` was run on bippu instead of the Mac | Delete the stray copy and rerun on the Mac |
| Charts re-read as result files | The chart output folder sat inside `results/` and its name ended in `.json` | Charts now go to `docs/charts-a6000*/` |

---

## What to do next, in order

1. **Commit the plot fix** (`bench/plot.py`, `tests/test_plot.py`).
2. **Raise `--max-num-seqs` to 64 in the job**, then rerun `arms` plus the kernel arms. This fixes problems 1 and 2. About an hour on bippu.
3. **Fix the utilization statistic** so it excludes reclaimable cached blocks (problem 4), with a test.
4. **Redesign the prefix experiment** so prefill matters (problem 3): a longer shared prefix, a bigger model, or graphs on. Report tokens skipped next to TTFT.
5. **Decide how zero-token streams count** (problem 5): completed with zero tokens, or force `ignore_eos` on both servers.
6. **Performance work:** GQA sharing in the v2 kernel, then the per-step overhead that still leaves PagedServe behind vLLM.
7. **The open policy question:** AGENTS §4 says README numbers come from the Explorer A100. These A6000 numbers are clean, but they're from different hardware, so either change the rule on purpose or keep them as development numbers.

---

## Fix status (2026-11-30)

Every problem above is root-caused and fixed in the working tree, with CPU tests. **None of the
fixes has run on a GPU.** The diagnosis also turned up four problems the first audit missed. They
are marked *new* below.

| # | Root cause, confirmed against the run-2 files | Fix |
|---|---|---|
| 1, 2 | `scripts/explorer_job.sbatch` never passed `--max-num-seqs`. Every engine file records `max_num_seqs: 32`, and the c32 and c64 continuous runs have the same mean batch | `MAX_NUM_SEQS` (default: largest of `CONCURRENCIES`) reaches every engine arm, `bench/sweep.py` and both HTTP servers. `StaticEngineBackend` refuses a batch wider than the cap, and loadgen warns when a continuous arm's concurrency exceeds it |
| 3 | Throughput under Poisson arrivals is set by the rate; a 471-token prefix's prefill is below an eager step's cost; nothing recorded the prefill the engine actually did | `PREFIX_WORDS=1200` (1413 tokens); `workload.step_stats` in every engine run (prefill tokens computed, prefill-step time); `prefill_work_vs_prefix_fraction.png`; prefix runs tagged `--sweep prefix` |
| 3 (*new*) | `TestPrefixCaching` only ever built `gather` engines, and the prefix arm runs on `cuda` | The class is parametrized over gather, cuda-v2 and cuda-v2-graphs. The cuda cases are GPU-only |
| 4 | `num_used_blocks = num_blocks - len(free_blocks)` counted reclaimable blocks as used, and the numerator counted shared tokens once per sequence (hence a cache-on peak of exactly 1.0, the clamp) | `num_used_blocks = num_blocks - num_free_blocks`; `BlockManager.held_slot_utilization` counts each slot once; the KV chart excludes cache-on runs (15 of the 90 inputs to its paged band were cache-on) |
| 5 | The first token of the 108- and 1144-token prompts is a stop token, which a server does not stream; `_run_one` and `RequestRecord.succeeded` required at least one token | `error` alone signals failure; a clean zero-token stream is a completion |
| 5 (*new*) | The HF baseline stopped on `tokenizer.eos_token_id` (151645 `<|im_end|>`) while the engine and vLLM stop on `generation_config.json`'s `[151645, 151643]`. On CPU, the 108-token prompt's greedy first token is 151643 `<|endoftext|>`. No HF file in run 2 has a request that ended early; every engine arm has some | The baseline uses the checkpoint's set and replaces the model's generation config with a neutral one. `--ignore-eos` on loadgen, sweep, the job (`IGNORE_EOS=1`), the HF baseline, both engine backends and PagedServe's server. `workload.stop_policy` and `environment.transformers` are recorded |
| 5 (*new*) | `bench/http_backend.py` returned normally when a stream ended without `[DONE]`, so a server that died mid-stream scored as a success | That is now an `HTTPError` |
| *new* | The server's `usage.completion_tokens` re-tokenized the decoded text, which drops special tokens; it also ignored `stream_options.include_usage`, so the event-count cross-check only worked against vLLM | Counts generated tokens; streams a usage event when asked |
| 6 | (fixed before this pass) | `_infer_arm` reads `static_batching` |
| 7 | No admin rights on bippu | Stated limit, recorded per file |

**One decision is left open: `IGNORE_EOS`.** The job keeps the default of `IGNORE_EOS=0`.
With `1`, every arm generates exactly `MAX_TOKENS` per request, and a cross-system throughput
number stops depending on where each implementation's numerics happen to sample a stop token.
In run 2, vLLM stopped on the 1144-token prompt and PagedServe didn't, on the same prompt. On CPU
in fp32, two of the four early-stopping prompts stop at different lengths than they did in bf16
on the GPU. It changes the workload, so a run with it is a new result set. Recommendation: use
`IGNORE_EOS=1` for the next full run.

## GPU runbook (RTX A6000, one tmux session)

Commit and push the fixes first, then pull them on bippu. Run 2 shows that the result files
record the commit, so a dirty tree here makes the run unquotable.

```bash
tmux new -s run3
```

```bash
cd ~/Paged_Serve && git pull && git status --short --untracked-files=no
```

**1. Build and kernel tests** (nothing kernel-side changed, but the build must match the commit):

```bash
python setup.py build_ext --inplace
```

```bash
pytest -m gpu tests/test_attention_cuda.py
```

**2. Golden gate on cuda, now including prefix caching on cuda v2 and cuda v2 + graphs.** First
the new cases alone, so a failure is obvious:

```bash
PAGEDSERVE_TEST_DEVICE=cuda PAGEDSERVE_TEST_DTYPE=float16 pytest tests/test_golden.py -k TestPrefixCaching -v
```

Expect 15 passed (5 tests × gather, cuda-v2, cuda-v2-graphs). **Falsified if** any cuda case
differs between cache on and off. That's a bug in the cached-context path on cuda: the prefill
over KV that `reshape_and_cache` wrote, or the decode kernel reading reused blocks. Stop and
diagnose it with `engine.logits_for()` the way `scripts/gpu_diagnose_golden.py` does. Then the
whole gate:

```bash
PAGEDSERVE_TEST_DEVICE=cuda PAGEDSERVE_TEST_DTYPE=float16 pytest
```

**3. c64 smoke test (problems 1–2), a few minutes:**

```bash
SKIP_INSTALL=1 SKIP_GATE=1 SECTIONS=arms CONCURRENCIES=64 NUM_REQUESTS=96 WARMUP_REQUESTS=16 REPEATS=1 RESULT_DIR=/tmp/ps-c64 bash scripts/explorer_job.sbatch 2>&1 | tee /tmp/ps-c64.log
```

```bash
python -c "import json,glob; [print(p, json.load(open(p))['summary']['num_failed'], json.load(open(p))['config']['engine']['scheduler']['max_num_seqs'], json.load(open(p))['workload'].get('batching')) for p in sorted(glob.glob('/tmp/ps-c64/*.json'))]"
```

Expect `num_failed` 0 on all three arms, `max_num_seqs` 64, and the continuous arm's
`max_batch_size` 64. **Falsified if** a static arm still fails, or if the run OOMs. The CUDA-graph
buckets now go up to 64 rows, but this smoke is eager. Graphs at 64 are first exercised in the
kernel ablation below, and capture memory there is unverified.

**4. Server smoke (problem 5 server side).** Start the server:

```bash
python -m pagedserve.server --model Qwen/Qwen2.5-0.5B-Instruct --port 8011 --dtype bfloat16 --max-seq-len 2048 --max-num-seqs 64 --block-size 16 --num-blocks 8192 --enable-cuda-graphs > /tmp/ps-server.log 2>&1 &
```

Once `curl -s 127.0.0.1:8011/health` answers:

```bash
curl -sN 127.0.0.1:8011/v1/completions -H 'Content-Type: application/json' -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","prompt":"Hello","max_tokens":64,"temperature":0,"stream":true,"ignore_eos":true,"stream_options":{"include_usage":true}}' | tail -3
```

Expect a usage event with `"completion_tokens": 64`, then `data: [DONE]`. Then stop the server:

```bash
kill %1
```

**5. The run.** One new result set, every section, because the HF stop-set fix changes the
baseline's work and nothing in it can be compared with run 2. If steps 1–2 passed on this exact
commit, `SKIP_GATE=1` is safe; otherwise leave the gate in.

```bash
SKIP_INSTALL=1 IGNORE_EOS=1 PEAK_GBPS=768 SECTIONS="baselines arms prefix poisson microbench ablations http" VLLM_PYTHON=$PWD/.venv-vllm/bin/python bash scripts/explorer_job.sbatch 2>&1 | tee run3.log
```

(`PEAK_GBPS` is the A6000 spec-sheet figure, drawn as a reference line, not measured. Drop
`IGNORE_EOS=1` if you decide against it, and say so in the run notes.)

**6. Audit before plotting.** Point `D` at the new results directory (the newest one):

```bash
export D=$(ls -d results/*-local | sort | tail -1); echo "$D"
```

```bash
grep -c FAILED run3.log; grep -c "exceeds --max-num-seqs\|static batch failed" run3.log
```

```bash
python - <<'PY'
import glob, json, os, statistics as st
D = os.environ["D"]
files = [json.load(open(p)) for p in glob.glob(f"{D}/**/*.json", recursive=True) if "microbench" not in p]
print(D, len(files), "files")
print("failed requests:", sum(f["summary"]["num_failed"] for f in files))
print("stop policies:", {f["workload"].get("stop_policy") for f in files})
short = [r["output_tokens"] for f in files if f["workload"].get("stop_policy") == "ignore_eos" for r in f["requests"] if r["output_tokens"] != f["workload"]["max_tokens"]]
print("ignore_eos requests not at max_tokens:", len(short))
for frac in ("0.0", "0.9"):
    for cache in ("off", "on"):
        runs = [json.load(open(p)) for p in glob.glob(f"{D}/prefix-f{frac}-{cache}-run*.json")]
        kv = st.median(r["workload"]["kv_stats"]["mean_utilization"] for r in runs)
        pre = st.median(r["workload"]["step_stats"]["prefill_tokens_per_request"] for r in runs)
        print(f"prefix f{frac} {cache}: kv_util {kv:.3f}  prefill_tokens/request {pre:.0f}")
PY
```

Expect 0 failed requests and one stop policy. Expect 0 requests off `max_tokens` (vLLM's SSE
events can still undercount; compare `workload.http.usage_completion_tokens`, which PagedServe
now reports too). Expect KV utilization at f0.0 to match between cache on and off (that was
problem 4), and prefill tokens per request at f0.9 to be well below off, by about what
`prefix_cache.tokens_saved` says. **Falsified if** f0.0 on and off still differ in KV
utilization or prefill tokens: with no hits, the cache must be invisible.

Whether TTFT now shows the saving is an empirical question this run answers. The design only
guarantees that `step_stats` shows it.

**7. Charts**, from the new directory only (never mix result sets):

```bash
bash scripts/make_charts.sh "$D" docs/charts-a6000-run3
```

### Still unverified after this pass

- Every fix above on a GPU (all CPU-tested only).
- Prefix caching on the `cuda` backend, eager or graphs: never golden-tested until step 2.
- CUDA-graph capture with `max_num_seqs=64` (more buckets, larger persistent buffers).
- Whether the 1200-word prefix moves TTFT measurably. `step_stats` measures the saving
  either way.
- Whether vLLM honours `ignore_eos` on `/v1/completions` in 0.32.0. Step 6's
  "not at max_tokens" count checks it.
- The client-disconnect test on a GPU (AGENTS.md §7, known gap). The step-2 suite runs it; if it
  fails, `python scripts/gpu_diagnose_disconnect.py` is the committed diagnostic.
- Not touched in this pass: the performance limits (v2 GQA sharing, per-step host overhead,
  prefill attention on cuda). They are next, and should be measured on the run-3 numbers, not
  run 2's.
