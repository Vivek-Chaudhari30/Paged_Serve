<div align="center">

<img src="docs/img/hero.svg" alt="PagedServe: an LLM inference server rebuilt from scratch" width="100%"/>

[![CI](https://github.com/Vivek-Chaudhari30/Paged_Serve/actions/workflows/ci.yml/badge.svg)](https://github.com/Vivek-Chaudhari30/Paged_Serve/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c)
![CUDA](https://img.shields.io/badge/CUDA-custom%20kernels-76b900)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[![A6000 sweep](https://img.shields.io/badge/RTX%20A6000%20sweep-325%20result%20files-3fb950?style=for-the-badge)](results/20261128T204146Z-local/)
[![Golden](https://img.shields.io/badge/golden%20on%20cuda-703%20passed-3fb950?style=for-the-badge)](#what-has-been-verified)
[![vs vLLM](https://img.shields.io/badge/vs%20vLLM%20over%20HTTP-2.8%C3%97%20behind-d29922?style=for-the-badge)](#pagedserve-vs-vllm-over-http)

**[Results](#gpu-results-rtx-a6000-2026-11-28)** ·
**[How paging works](#how-paging-works)** ·
**[Architecture](#architecture)** ·
**[Run it](#quickstart)** ·
**[Docs](#documentation)**

</div>

---

**A from-scratch LLM inference server built around paged KV-cache memory management.**

PagedServe reimplements the core mechanisms that make vLLM, TensorRT-LLM and SGLang fast, and
imports none of them:

- **Paged KV cache.** Fixed-size blocks and per-sequence block tables replace preallocating
  `max_seq_len` per request, so the most a sequence wastes is `block_size - 1` slots.
- **Continuous batching.** An iteration-level scheduler admits, preempts (recompute or swap)
  and retires requests between decode steps.
- **Prefix caching.** Shared prompt prefixes reuse KV blocks: blocks are hashed as a chain,
  refcounted, copied on write and evicted LRU.
- **Custom CUDA paged attention.** Decode kernels read K/V in place through the block table
  with an online softmax, plus scatter, copy and swap kernels, bound to Python via pybind11.
  v1 is the kept control (one block per head and sequence, one token at a time). v2 is the
  default: split-K over 512-token partitions, vectorized loads, and a merge of the partial
  softmaxes.
- **Chunked prefill and CUDA graphs.** Long prompts are split into chunks so they don't stall
  decodes, and pure-decode batches replay from bucketed CUDA graphs.
- **OpenAI-compatible HTTP API.** `/v1/completions` and `/v1/chat/completions` over FastAPI,
  with SSE streaming, full sampling, `n > 1` through block-table forking, and immediate block
  release when a client disconnects.

The model forward pass (RMSNorm, RoPE, GQA, SwiGLU) is hand-written too. HuggingFace
`transformers` is used only as the reference that output is checked against, never at runtime.

---

## GPU results: RTX A6000, 2026-11-28

One full sweep on a single **NVIDIA RTX A6000** (sm_86, driver 555.42, CUDA 12.6, torch
2.14.1), serving **Qwen2.5-0.5B-Instruct** in bfloat16 on **ShareGPT v3** prompts. 325 result
files, every section ran to the end, nothing crashed. The run was on commit `46049bc` with a
clean tree. Before any benchmark ran, the correctness gate passed on the GPU
(`pytest -m gpu`: 97 passed; the golden gate on `cuda`: 703 passed).

Every number below is the **median of 3 runs** (224 measured requests each, 32 warm-up
requests discarded, `max_tokens=128`, closed loop), computed from the raw JSON committed in
[`results/20261128T204146Z-local/`](results/20261128T204146Z-local/). Every chart is generated
from those files by [`bench/plot.py`](bench/plot.py); the shaded band is the min–max of the 3
runs.

> **Read these as development numbers, with three caveats.** GPU clocks were not pinned
> (median run-to-run spread 4.6%). Every engine arm was capped at 32 sequences, so the
> 64-concurrency points are not like for like. The HF baseline stopped on a smaller EOS set
> than the engine. All three are fixed in the code and listed in
> [the run-2 audit](docs/a6000-run2-problems.md); the pinned A100 re-run comes next.

### What each layer bought

**At 32 concurrent requests:**

| Configuration | Output tok/s | TTFT p50 | Time per token p50 |
|---|---:|---:|---:|
| HuggingFace, one request at a time (c=1) | 84 | 14 ms | 11.6 ms |
| HuggingFace, static batching | 1,735 | 643 ms | 13.7 ms |
| PagedServe, contiguous KV + static batching | 1,243 | 636 ms | 21.6 ms |
| PagedServe, paged KV + static batching | 1,191 | 635 ms | 22.7 ms |
| PagedServe, paged KV + **continuous batching** (v2 kernel) | 2,542 | 127 ms | 11.5 ms |
| PagedServe, + **CUDA graphs** | **4,140** | 127 ms | 6.8 ms |

- **Continuous batching is where paging pays off.** Paging on its own adds no throughput
  (1,243 vs 1,191 tok/s). That matches the design: paging saves memory, and the scheduler turns
  the saved memory into throughput. With continuous batching on top, throughput goes up 2.1×
  and median TTFT drops 5× (635 → 127 ms).
- **CUDA graphs remove the fixed per-step cost.** Graphs make the engine 1.6× faster at 32
  requests and 3.0× faster at 1 request, where time per token drops from 11.0 ms to 3.6 ms.
- **The full stack runs 2.4× faster than HuggingFace static batching** at 32 requests (4,140
  vs 1,735 tok/s).

<div align="center">
<img src="docs/charts-a6000-run2/NVIDIA_RTX_A6000_Qwen_Qwen2.5-0.5B-Instruct_data_sharegpt_v3.json/throughput_vs_concurrency.png" alt="Output throughput vs concurrency for the HF baselines and the three PagedServe arms" width="80%"/>
</div>

The static arms stop at 32 because the run capped every engine at 32 sequences, so a static
batch of 64 was refused. The fix is in the code.

### The attention read path: gather → CUDA v1 → CUDA v2 → graphs

The engine and the scheduler are the same in every arm; only the attention read path changes.

| Read path | tok/s @ c=1 | tok/s @ c=32 | Time per token p50 @ c=32 |
|---|---:|---:|---:|
| `gather` (Python, the correctness oracle) | 74 | 1,394 | 22.2 ms |
| CUDA kernel v1 (the kept control) | 81 | 987 | 32.6 ms |
| CUDA kernel v2 (split-K, the default) | 90 | 2,542 | 11.6 ms |
| CUDA kernel v2 + CUDA graphs | **267** | **4,140** | 6.8 ms |

<div align="center">
<img src="docs/charts-a6000-run2/NVIDIA_RTX_A6000_Qwen_Qwen2.5-0.5B-Instruct_data_sharegpt_v3.json/kernel_throughput_vs_concurrency.png" alt="Throughput vs concurrency for the gather path, CUDA v1, CUDA v2 and CUDA v2 with graphs" width="80%"/>
</div>

At 32 requests, v2 + graphs runs 3.0× faster than `gather` and 4.2× faster than v1. v1 walks
the context one token at a time per thread block, so it loses even to the Python path at
32 requests. That's why v2 replaced it as the default.

**Kernel microbenchmark** (decode attention alone, context 4,096, block size 16). Every
implementation matches the reference output.

| Batch | v1 | v2 | v2 speedup | v2 effective KV bandwidth |
|---:|---:|---:|---:|---:|
| 1 | 2,712 µs | 31.7 µs | 86× | 66 GB/s |
| 8 | 3,346 µs | 57.3 µs | 58× | 293 GB/s |
| 32 | 3,421 µs | 301 µs | 11× | 223 GB/s |

<div align="center">
<img src="docs/charts-a6000-run2/NVIDIA_RTX_A6000_kernel_microbench/kernel_microbench_b32_bs16.png" alt="Decode attention microbenchmark at batch 32: latency and effective bandwidth vs context length" width="90%"/>
</div>

At batch 32, v2 reaches only 223 GB/s of the A6000's 768 GB/s. It reads each KV head once per
query head, and Qwen has 7 query heads per KV head. Sharing the KV read across a GQA group is
the next kernel step.

### PagedServe vs vLLM over HTTP

Both servers ran on the same GPU, behind the same OpenAI-compatible client, with the same
prompts and the same 32-sequence cap. vLLM 0.32.0 ran in its own venv. PagedServe ran with
the v2 kernel and CUDA graphs.

| Concurrency | PagedServe tok/s | vLLM tok/s | PagedServe time/token | vLLM time/token |
|---:|---:|---:|---:|---:|
| 1 | 236 | 434 | 4.05 ms | 2.22 ms |
| 8 | 1,213 | 2,710 | 6.21 ms | 2.74 ms |
| 32 | 2,725 | 7,666 | 10.27 ms | 3.39 ms |

<div align="center">
<img src="docs/charts-a6000-run2/NVIDIA_RTX_A6000_Qwen_Qwen2.5-0.5B-Instruct_data_sharegpt_v3.json/http_throughput_vs_concurrency.png" alt="PagedServe vs vLLM over HTTP, throughput vs concurrency" width="80%"/>
</div>

**PagedServe is still 2.8× behind vLLM at 32 requests** and 1.8× behind at 1. The v2 kernel
and CUDA graphs closed most of the gap the voided 2026-11-27 shakedown showed.
[docs/vllm-gap.md](docs/vllm-gap.md) covers where the rest of the gap comes from.

### More from the same run

<table>
<tr>
<td><img src="docs/charts-a6000-run2/NVIDIA_RTX_A6000_Qwen_Qwen2.5-0.5B-Instruct_data_sharegpt_v3.json/ttft_vs_concurrency.png" alt="TTFT vs concurrency"/></td>
<td><img src="docs/charts-a6000-run2/NVIDIA_RTX_A6000_Qwen_Qwen2.5-0.5B-Instruct_data_sharegpt_v3.json/http_ttft_vs_concurrency.png" alt="TTFT over HTTP vs concurrency"/></td>
</tr>
<tr>
<td><img src="docs/charts-a6000-run2/NVIDIA_RTX_A6000_Qwen_Qwen2.5-0.5B-Instruct_data_sharegpt_v3.json/block_size_sweep.png" alt="Block size sweep"/></td>
<td><img src="docs/charts-a6000-run2/NVIDIA_RTX_A6000_Qwen_Qwen2.5-0.5B-Instruct_data_sharegpt_v3.json/chunked_prefill.png" alt="Chunked prefill ablation"/></td>
</tr>
<tr>
<td><img src="docs/charts-a6000-run2/NVIDIA_RTX_A6000_Qwen_Qwen2.5-0.5B-Instruct_synthetic-1024w/preemption_policies.png" alt="Recompute vs swap preemption"/></td>
<td><img src="docs/charts-a6000-run2/NVIDIA_RTX_A6000_Qwen_Qwen2.5-0.5B-Instruct_data_sharegpt_v3.json/kernel_itl_vs_concurrency.png" alt="Inter-token latency by attention read path"/></td>
</tr>
</table>

### What this run could not show, and what changed because of it

The full audit is in [`docs/a6000-run2-problems.md`](docs/a6000-run2-problems.md). Every item is
root-caused and fixed in code with CPU tests (626 passing). None of the fixes has run on a GPU
yet.

1. **The 64-concurrency points.** The job never passed `--max-num-seqs`, so every engine arm
   ran under a cap of 32. The static arms refused every c=64 batch, and the continuous arms ran
   32 sequences with the rest queued. The HF baseline, which has no cap, really batched 64.
   Now one `MAX_NUM_SEQS`, defaulting to the largest concurrency, reaches every arm and server.
2. **Identical stop rules.** The HF baseline stopped on `<|im_end|>` alone, while the engine
   and vLLM stop on the checkpoint's `generation_config.json` set. No HF request in this run
   ended early. The baseline now uses the checkpoint's set, and `--ignore-eos` can fix every
   request at `max_tokens`.
3. **A prefix-caching speedup.** The cache hit 96.9% of lookups at shared fraction 0.9 and
   skipped 106k prompt tokens. TTFT stayed flat anyway: under 4 req/s Poisson arrivals,
   throughput is set by the arrival rate, and a 471-token prefill costs less than an eager
   step. The experiment now uses a 1,413-token prefix and records the prefill work it saves.
4. **KV utilization with the prefix cache on.** Reclaimable cached blocks counted as used. The
   allocator is fixed, and the KV chart excludes cache-on runs.
5. **21 HTTP requests whose first token was EOS** (7 PagedServe, 14 vLLM, out of 5,376 each)
   were counted as failures. They now count as completions.
6. **Pinned clocks.** The lab machine doesn't allow pinning. Every file records
   `clocks_pinned: false`.

The earlier shakedown (2026-11-27) was audited and voided: the arms did not see the same
prompts, CUDA-graph runs failed mid-run, and every system arm ran on the v1 kernel. Nothing
from it is reported or committed.

---

## How paging works

<div align="center">
<img src="docs/img/paged-kv-demo.svg" alt="Animation: three requests grow block by block, one finishes, and a new request reuses its memory" width="100%"/>
</div>

Each request keeps a **block table** that maps its logical blocks to physical ones. Blocks need
not be contiguous, so memory is never reserved up front, and a finished request hands its
blocks straight back to the pool. Measured on this repo's own KV accounting:

<div align="center">
<img src="docs/img/utilization.svg" alt="Bar chart: allocated KV memory that is actually used, contiguous versus paged" width="100%"/>
</div>

---

## Status

<div align="center">
<img src="docs/img/phases.svg" alt="Phase-by-phase build status" width="100%"/>
</div>

| Phase | What it adds | State |
|---|---|---|
| 0 | Benchmark harness: load generator, metrics, HF baselines | ✅ complete; ran the whole A6000 sweep |
| 1 | Hand-written Llama-family model, contiguous KV cache, golden test | ✅ complete |
| 2 | Paged KV cache, block manager, gather attention backend | ✅ complete |
| 3 | Continuous batching scheduler, recompute and swap preemption | ✅ complete; 2.1× throughput over static batching on the A6000 |
| 4 | Custom CUDA paged attention and cache kernels (`cuda` backend) | ✅ v1 and v2 pass the golden gate on an RTX A6000; v2 is 11–86× faster than v1 in the microbenchmark |
| 5 | Block-aligned prefix caching with LRU eviction | ✅ complete; 97% hit rate on the A6000. 🟡 the TTFT effect needs the redesigned experiment |
| 6 | OpenAI-compatible server, streaming, full sampling | ✅ complete; benchmarked against vLLM 0.32.0 |
| 7 | Chunked prefill, CUDA graphs, async detokenization | ✅ golden-verified on the A6000; graphs give 1.6–3.0× |
| 8 | Ablation flags, sweep driver, chart generation | ✅ full A6000 sweep committed. 🟡 audit fixes await a GPU re-run |
| 9 | Design doc, vLLM gap analysis, design Q&A | 🟡 written; results sections being updated |

**Next:** re-verify the fixes on a GPU, re-run the sections they change (c=64, the HF
baselines, prefix caching), then take the published sweep on a pinned Explorer A100.

---

## Architecture

```mermaid
flowchart TD
    C[Client<br/>OpenAI SDK / curl] -->|HTTP + SSE| API[FastAPI server<br/>pagedserve/server]
    API -->|enqueue / stream| R[EngineRunner<br/>single engine loop + detokenizer thread]
    R --> E[LLMEngine.step]
    E --> S[Scheduler<br/>admit · preempt · retire<br/>chunked prefill]
    S --> BM[BlockManager<br/>free list · block tables · refcounts]
    BM --> PC[PrefixCache<br/>hash chain · LRU]
    E --> M[Llama-family model<br/>RMSNorm · RoPE · GQA · SwiGLU]
    M --> AB{Attention backend}
    AB --> AC[contiguous<br/>no paging, ablation floor]
    AB --> AG[gather<br/>correctness oracle]
    AB --> AK[cuda<br/>paged attention v2<br/>v1 kept as control]
    AG --> KV[(Paged KV cache<br/>layers × 2 × blocks × block_size × heads × dim)]
    AK --> KV
    E --> G[CUDA graphs<br/>bucketed decode replay]
```

```mermaid
sequenceDiagram
    participant R as Request
    participant Q as Scheduler
    participant B as Block manager
    participant G as GPU
    R->>Q: prompt arrives
    Q->>B: allocate blocks (reuse any cached prefix)
    loop every step
        Q->>G: one batched forward over all running requests
        G-->>Q: next token per request
        Q->>B: append a block only when one fills
    end
    Q->>B: finished, return blocks to the pool
    Note over Q,B: out of memory, so preempt a request<br/>(recompute or swap to host) and resume later
```

Each optimization sits behind a flag, and the slower path it replaced is kept as the
experimental control. `gather` stays in the tree permanently as the correctness oracle for
the CUDA kernel. [docs/design.md](docs/design.md) covers the request lifecycle, the scheduler
order, the kernel's thread layout and how CUDA graph padding works.

---

## Quickstart

### Install

```bash
git clone https://github.com/Vivek-Chaudhari30/Paged_Serve.git
cd Paged_Serve
pip install -e ".[all]"
```

The extras are split so the benchmark harness runs on a laptop with no GPU:

| Extra | Pulls in | Needed for |
|---|---|---|
| *(base)* | numpy | `bench/metrics.py`, `bench/loadgen.py` against the mock backend |
| `engine` | torch, safetensors, huggingface-hub | the engine itself |
| `server` | fastapi, uvicorn, pydantic | the HTTP server |
| `baseline` | transformers | the HuggingFace baseline and the golden test's reference |
| `dev` | pytest, ruff, matplotlib, httpx | tests, lint, charts |

### Build the CUDA extension (optional, GPU hosts only)

```bash
python setup.py build_ext --inplace
```

Build it explicitly. `pip install` builds in an isolated environment that has no torch, so the
extension would quietly fail to build. Without it, `import pagedserve` still works and the
engine falls back to the `gather` backend with a single warning. `setup.py` infers the GPU
architecture from the visible device rather than hardcoding `-arch`.

### Run the server

```bash
python -m pagedserve.server --model Qwen/Qwen2.5-0.5B-Instruct --num-blocks 512
```

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen2.5-0.5B-Instruct", "messages": [{"role": "user", "content": "What is a KV cache?"}], "max_tokens": 64, "stream": true}'
```

`GET /health` reports the free-block count, so a KV leak shows up in production and not only
in a test. Pass `--num-blocks` explicitly for any run that must not OOM. Without a profiling
forward pass, automatic capacity sizing ignores activation memory and over-allocates.

The default target model is `Qwen/Qwen2.5-0.5B-Instruct`. It's ungated, so no HF token is
needed. It's Llama-style but uses Q/K/V biases and tied embeddings, and the loader reads both
from the checkpoint instead of branching on the model name.

### Ablation flags

| Flag | Effect |
|---|---|
| `--no-paging` | contiguous `max_seq_len` KV cache (the Phase 1 floor) |
| `--attn-backend {contiguous,gather,cuda}` | choose the attention path; defaults to `cuda` when the extension is built and a GPU is present, else `gather` |
| `--static-batching` | admit only into an empty engine (no continuous batching) |
| `--enable-prefix-caching` | reuse KV blocks across shared prompt prefixes |
| `--enable-chunked-prefill` | split long prompts into budget-sized chunks |
| `--enable-cuda-graphs` | replay pure-decode batches from captured graphs (`cuda` backend only) |
| `--paged-attention-kernel {v1,v2}` | decode kernel for the `cuda` backend. v2 is the default; v1 is the kept control |
| `--preemption-policy {recompute,swap}` | what to do with a victim when blocks run out |
| `--block-size`, `--max-num-seqs`, `--max-num-batched-tokens`, `--swap-space-blocks` | capacity and budget knobs |

---

## Benchmarking

The harness was built before any optimization, so every phase can be measured against the
one before it.

```bash
# One run: closed-loop load against the engine, raw per-request timings to JSON
python bench/loadgen.py --backend pagedserve --model Qwen/Qwen2.5-0.5B-Instruct \
    --mode closed --concurrency 32 --num-requests 256 --max-tokens 128 \
    --output results/<run>.json

# Ablation sweeps: arms | block-size | preemption | prefix | kernel | chunked-prefill | http
# (--dry-run prints the grid)
python -m bench.sweep arms --model Qwen/Qwen2.5-0.5B-Instruct \
    --dataset data/sharegpt.json --out results/arms

# Regenerate every chart from committed raw results
scripts/make_charts.sh results/20261128T204146Z-local docs/charts-a6000-run2
```

| Sweep | Compares |
|---|---|
| `arms` | contiguous+static, paged+static and paged+continuous across concurrency |
| `block-size` | block sizes 1 to 128 on the continuous arm |
| `preemption` | recompute vs swap under a starved cache |
| `prefix` | shared-prefix fraction 0 to 0.9, prefix cache off vs on |
| `kernel` | gather, then cuda v1, cuda v2, and cuda v2 with CUDA graphs |
| `chunked-prefill` | chunked prefill off, then on, across token budgets |
| `http` | this server and `vllm serve`, measured by the same OpenAI client |

The protocol is strict: one machine per result set, with the GPU, driver, CUDA and torch
versions recorded; warm-up runs discarded; at least three runs, with the median and spread
reported; P50/P95/P99 for every latency metric; and every chart regenerated from `results/`,
never drawn by hand. Supporting scripts:
[`scripts/aws_bench.sh`](scripts/aws_bench.sh) (EC2 launch, sweep and teardown; see the
[runbook](docs/aws-runbook.md)), [`scripts/explorer_job.sbatch`](scripts/explorer_job.sbatch)
(SLURM, A100, or plain `bash` on a lab GPU box; see the
[lab runbook](docs/lab-runbook.md)) and [`scripts/kaggle_bootstrap.sh`](scripts/kaggle_bootstrap.sh) (notebook GPUs).

This repository has one rule that comes before all the others: **no number goes in without a
measurement behind it.** Every figure in this README traces back to a raw result JSON
committed under `results/`. No estimates, no figures from the literature, no placeholders. The
rule is written down in [AGENTS.md §2.1](AGENTS.md).

---

## What has been verified

These are correctness results, separate from the timings above.

**On an RTX A6000 (2026-11-28, sm_86, float16):**

- The CUDA extension built with both decode kernels, v1 and v2.
- `pytest -m gpu`: 97 passed. It covers v1 and v2 against the reference, v2's split and
  unsplit paths, its fallbacks, and a CUDA-graph replay.
- The golden gate on the `cuda` backend: 703 passed, 1 skipped. That includes continuous
  batching on cuda v1, cuda v2 and cuda v2 with CUDA graphs, each checked token for token
  against HuggingFace.
- No CUDA-graph run in the sweep failed a request.

**On a Tesla T4 (sm_75, float16 and float32):**

<div align="center">
<img src="docs/img/verification.svg" alt="Checklist of passing GPU verification runs on a Tesla T4" width="100%"/>
</div>

- **Golden gate:** greedy decoding matches a HuggingFace reference token for token on both the
  `contiguous` and `gather` backends, in both dtypes, with prefix caching on and off.
- The paged and contiguous backends produce **bit-identical logits**.
- Forced preemption doesn't change the output under either the recompute or the swap policy.
- Raw logs: [`results/verification/kaggle-t4-2026-10-14/`](results/verification/kaggle-t4-2026-10-14/).
  A shared T4 can't be pinned, so none of it was timed.

---

## Testing

```bash
ruff check . && ruff format --check .
pytest -m "not gpu"        # CPU: everything except tests that cannot run without CUDA
```

CI runs both on every push and pull request. Tests mark what they need:
`@pytest.mark.gpu` for a CUDA device and `@pytest.mark.cuda_ext` for the compiled extension.
On a CPU, the `cuda` backend runs against pure-PyTorch twins of the kernels
(`pagedserve/attention/paged_reference.py`), which have the same signatures and the same
online-softmax structure.

The golden test is the commit gate, and it is never loosened to make it pass. It skips (and
says so loudly) when the reference model isn't cached locally, so fetch it first with
`hf download Qwen/Qwen2.5-0.5B-Instruct`. `pytest -m gpu` is **not** the GPU suite: that marker
selects only the tests that cannot run without CUDA. The GPU suite is:

```bash
PAGEDSERVE_TEST_DEVICE=cuda PAGEDSERVE_TEST_DTYPE=float16 pytest
```

Use float16 on Turing (T4) and Volta (V100). They have no native bf16, and
`torch.cuda.is_bf16_supported()` returns `True` on them anyway because it counts emulation.
`resolve_dtype` picks a dtype by compute capability instead.

---

## Repository layout

```
pagedserve/
├── config.py            EngineConfig / CacheConfig / SchedulerConfig / ModelConfig, device + dtype resolution
├── engine.py            LLMEngine.step(): schedule → batch assembly → forward → sample → retire
├── sequence.py          Sequence, SequenceGroup, SequenceStatus
├── extension.py         optional loader for the compiled CUDA extension
├── memory/              block.py, block_manager.py, prefix_cache.py
├── core/                scheduler.py, policy.py (RECOMPUTE | SWAP)
├── model/               loader.py, llama.py, layers.py, sampler.py
├── attention/           backend.py (ABC), contiguous.py, gather.py, cuda_paged.py, paged_reference.py
├── worker/              cache_engine.py (KV allocation, swap, profiling), cuda_graph.py
└── server/              api.py (FastAPI routes, EngineRunner), protocol.py, __main__.py (CLI)
csrc/                    paged_attention.cu, cache_kernels.cu, trivial.cu (build canary), bindings.cpp
bench/                   loadgen.py, metrics.py, baseline_hf.py, pagedserve_backend.py,
                         http_backend.py, kernel_bench.py, sweep.py, plot.py
results/                 raw benchmark JSON: the evidence for every number above
scripts/                 AWS / SLURM / Kaggle runners, GPU smoke + diagnostics, chart regeneration
tests/                   unit tests per module + test_golden.py (the commit gate)
docs/                    design, explainer, vLLM gap analysis, design Q&A, runbooks, charts
```

---

## Scope

One GPU, one Llama-style architecture family (RoPE, GQA, SwiGLU, RMSNorm) and unquantized
weights. Tensor and pipeline parallelism, weight quantization, a broad model zoo and
speculative decoding are deliberately out of scope. This project is about KV memory
management, and those address different bottlenecks.

## Documentation

| Doc | For |
|---|---|
| [docs/how-it-works.md](docs/how-it-works.md) | A plain-language walkthrough of the whole system; assumes no GPU background |
| [docs/design.md](docs/design.md) | Request lifecycle, block manager, scheduler, kernels, CUDA graphs |
| [docs/vllm-gap.md](docs/vllm-gap.md) | A code-level comparison with vLLM and where the gaps should show up |
| [docs/design-qa.md](docs/design-qa.md) | Short answers to "why paging?", "why block size 16?", "why chunked prefill?" |
| [docs/a6000-run2-problems.md](docs/a6000-run2-problems.md) | The A6000 run-2 audit: every problem found, its root cause and its fix |
| [docs/aws-runbook.md](docs/aws-runbook.md) | Running the sweep on EC2 from zero, including teardown discipline |
| [docs/lab-runbook.md](docs/lab-runbook.md) | Running the sweep on a shared SSH GPU machine with no scheduler |
| [AGENTS.md](AGENTS.md) | Rules for contributors and coding agents: the no-fabricated-numbers rule, the golden gate, hot-loop discipline |

## References

- Kwon et al., *Efficient Memory Management for Large Language Model Serving with
  PagedAttention* (vLLM), SOSP 2023
- Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models*,
  OSDI 2022
- Dao et al., *FlashAttention* and *FlashAttention-2*
- Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*,
  OSDI 2024
- Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs*
  (RadixAttention)

## License

[MIT](LICENSE)
