"""Load generator for the PagedServe benchmark harness.

Two arrival processes, one backend interface, one result file format.

**Open loop (Poisson).** Requests are issued on a schedule computed up front
from an exponential inter-arrival distribution, and the generator does *not*
wait for a response before issuing the next one. This is the headline mode:
real traffic arrives whether or not the server is keeping up, so queueing delay
is a first-class part of what a user experiences.

**Closed loop.** ``concurrency`` workers each issue a request, wait for it to
complete, and issue the next. Useful for isolating batch-scaling behaviour, and
flattering: a saturated server slows the arrival rate down, so the offered load
silently drops to whatever the server can handle. Never report it as a headline.

Coordinated omission
--------------------
In open-loop mode a request's ``arrival`` is its **scheduled** time, not the
moment the generator actually dispatched it. If the server stalls and the
generator falls behind, charging only from dispatch would hide exactly the
latency the stall caused — the classic coordinated-omission error, which makes
an overloaded system look fine. The generator separately tracks its own
dispatch lag and warns when it is large, because at that point the *generator*
has become a bottleneck and the run should be discarded rather than reported.

The backend is an injected async callable, so the same generator drives a mock,
an in-process engine, or a remote HTTP endpoint, and the numbers stay comparable
across all three.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import platform
import random
import socket
import subprocess
import time
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bench.metrics import DEFAULT_PERCENTILES, SLO, RequestRecord, drop_warmup, summarize

logger = logging.getLogger(__name__)

__all__ = [
    "BackendFn",
    "MockBackend",
    "PromptRequest",
    "apply_long_prompts",
    "build_result",
    "collect_environment",
    "poisson_offsets",
    "run_closed_loop",
    "run_open_loop",
    "tokenize_prompts",
    "write_result",
]


@dataclass(frozen=True)
class PromptRequest:
    """One unit of work handed to a backend.

    Attributes:
        prompt: The prompt text.
        max_tokens: Generation cap.
        prompt_tokens: Prompt length in tokens, or ``None`` when no tokenizer
            was available to count it. Left as ``None`` rather than estimated —
            a guessed token count would flow straight into a reported
            prompt-throughput number.
        prompt_token_ids: The tokenized prompt, when a tokenizer was available.
            Filled by ``tokenize_prompts`` before the run rather than inside a
            backend: tokenizing on the measured path would charge the engine for
            work the HuggingFace baseline is not charged for, and AGENTS.md §2.5
            keeps the tokenizer out of the hot loop on both sides.
        request_id: Stable identifier, useful when correlating with server logs.
    """

    prompt: str
    max_tokens: int
    prompt_tokens: int | None = None
    prompt_token_ids: tuple[int, ...] | None = None
    request_id: str = ""


# A backend is anything callable with a PromptRequest that yields output tokens
# as they become available. The generator timestamps each yield, so a backend
# that buffers its output will report a TTFT equal to its E2E -- which is the
# truth about that backend, not a measurement bug.
BackendFn = Callable[[PromptRequest], AsyncIterator[str]]


class MockBackend:
    """A backend with no model behind it, for testing the generator itself.

    Emits ``max_tokens`` tokens with a fixed time to first token and a fixed
    inter-token interval. It also records the peak number of concurrent calls,
    which is what makes closed-loop concurrency assertions possible.
    """

    def __init__(self, ttft: float = 0.01, itl: float = 0.001, fail_every: int = 0) -> None:
        self.ttft = ttft
        self.itl = itl
        self.fail_every = fail_every
        self.in_flight = 0
        self.max_in_flight = 0
        self.num_calls = 0

    async def __call__(self, request: PromptRequest) -> AsyncIterator[str]:
        self.num_calls += 1
        call_index = self.num_calls
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self.fail_every and call_index % self.fail_every == 0:
                raise RuntimeError("mock backend failure")
            await asyncio.sleep(self.ttft)
            for i in range(request.max_tokens):
                if i:
                    await asyncio.sleep(self.itl)
                yield f"t{i}"
        finally:
            self.in_flight -= 1


def tokenize_prompts(prompts: Sequence[PromptRequest], tokenizer: Any) -> list[PromptRequest]:
    """Fill in token ids and prompt lengths ahead of the run.

    The dataset loader leaves both unknown rather than estimating them. This is
    where they become known, which is what makes prompt throughput reportable
    and what lets a backend that speaks token ids be driven at all.

    Duck-typed on ``tokenizer(text).input_ids`` so it works with any tokenizer
    without importing transformers here.
    """
    out: list[PromptRequest] = []
    for prompt in prompts:
        ids = tuple(tokenizer(prompt.prompt).input_ids)
        out.append(
            PromptRequest(
                prompt=prompt.prompt,
                max_tokens=prompt.max_tokens,
                prompt_tokens=len(ids),
                prompt_token_ids=ids,
                request_id=prompt.request_id,
            )
        )
    return out


def poisson_offsets(rate: float, num_requests: int, rng: random.Random) -> list[float]:
    """Arrival offsets in seconds for a Poisson process of the given rate.

    Poisson arrivals have exponentially distributed gaps. The first request goes
    out at offset 0 and each subsequent gap is drawn from ``Exponential(rate)``,
    so the expected offset of request *n* is ``n / rate``.

    Pure and seeded, so a run's arrival schedule is reproducible and testable
    without waiting on a clock.

    Args:
        rate: Requests per second. Must be positive.
        num_requests: How many arrivals to schedule.
        rng: Seeded random source.

    Returns:
        Non-decreasing offsets, starting at 0.0.
    """
    if rate <= 0.0:
        raise ValueError(f"rate must be positive, got {rate}")
    offsets: list[float] = []
    t = 0.0
    for i in range(num_requests):
        if i:
            t += rng.expovariate(rate)
        offsets.append(t)
    return offsets


async def _run_one(
    backend: BackendFn,
    request: PromptRequest,
    arrival: float,
) -> RequestRecord:
    """Drive one request to completion, timestamping every token.

    Never raises on backend failure: a failed request becomes a record with an
    ``error`` set, so it is counted in the result file rather than vanishing and
    quietly improving the percentiles.
    """
    token_times: list[float] = []
    error: str | None = None
    try:
        async for _token in backend(request):
            token_times.append(time.perf_counter())
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - the failure is data, not an event
        error = f"{type(exc).__name__}: {exc}"
    ended = time.perf_counter()

    # A clean end is a completion even with no tokens: a first token that is a
    # stop token streams no text over HTTP. error is the failure signal; see
    # RequestRecord.succeeded.
    completed = error is None
    if completed:
        # The last token's timestamp, so E2E and the token stream agree; for a
        # zero-token completion, the moment the stream closed.
        finish: float | None = token_times[-1] if token_times else ended
    else:
        # A request that died mid-stream has no finish at all.
        finish = None
    return RequestRecord(
        arrival=arrival,
        first_token=token_times[0] if token_times else None,
        tokens=token_times,
        finish=finish,
        prompt_tokens=request.prompt_tokens,
        output_tokens=len(token_times),
        error=error,
    )


@dataclass
class DispatchLag:
    """How far behind its own schedule the generator ran.

    If this is not small relative to the latencies being measured, the
    generator was the bottleneck and the run is not a measurement of the
    server.
    """

    max: float = 0.0
    mean: float = 0.0
    num_late: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"max": self.max, "mean": self.mean, "num_late": self.num_late}


async def run_open_loop(
    backend: BackendFn,
    prompts: Sequence[PromptRequest],
    *,
    rate: float,
    rng: random.Random,
    duration: float | None = None,
    lag_warn_threshold: float = 0.05,
) -> tuple[list[RequestRecord], DispatchLag]:
    """Issue requests on a Poisson schedule without waiting for responses.

    Args:
        backend: The system under test.
        prompts: Work to issue, in order.
        rate: Target requests per second.
        rng: Seeded random source for the arrival process.
        duration: Stop issuing after this many seconds. ``None`` means issue
            every prompt. In-flight requests are always awaited.
        lag_warn_threshold: Warn if mean dispatch lag exceeds this many seconds.

    Returns:
        The per-request records and the generator's own dispatch-lag summary.
    """
    offsets = poisson_offsets(rate, len(prompts), rng)
    start = time.perf_counter()
    tasks: list[asyncio.Task[RequestRecord]] = []
    lags: list[float] = []

    for prompt, offset in zip(prompts, offsets, strict=True):
        scheduled = start + offset
        now = time.perf_counter()
        if scheduled > now:
            await asyncio.sleep(scheduled - now)
        now = time.perf_counter()
        if duration is not None and now - start >= duration:
            break
        lags.append(max(0.0, now - scheduled))
        # arrival is the SCHEDULED time: a request the generator was late to
        # dispatch was still, from the workload's point of view, offered then.
        tasks.append(asyncio.create_task(_run_one(backend, prompt, arrival=scheduled)))

    records = list(await asyncio.gather(*tasks))

    lag = DispatchLag(
        max=max(lags) if lags else 0.0,
        mean=sum(lags) / len(lags) if lags else 0.0,
        num_late=sum(1 for value in lags if value > lag_warn_threshold),
    )
    if lag.mean > lag_warn_threshold:
        logger.warning(
            "Load generator fell behind its own schedule (mean lag %.3fs, max %.3fs over %d "
            "requests). The generator, not the server, may be the bottleneck; treat this run "
            "as suspect.",
            lag.mean,
            lag.max,
            len(lags),
        )
    return records, lag


async def run_closed_loop(
    backend: BackendFn,
    prompts: Sequence[PromptRequest],
    *,
    concurrency: int,
    duration: float | None = None,
) -> list[RequestRecord]:
    """Run ``concurrency`` workers, each issuing one request at a time.

    There is no queueing by construction, so TTFT here excludes the arrival
    queueing that open-loop mode measures. Offered load is whatever the server
    can absorb, which is why this mode isolates batch scaling but must not be
    used for a headline throughput claim.
    """
    if concurrency < 1:
        raise ValueError(f"concurrency must be at least 1, got {concurrency}")

    queue: asyncio.Queue[PromptRequest] = asyncio.Queue()
    for prompt in prompts:
        queue.put_nowait(prompt)

    start = time.perf_counter()
    records: list[RequestRecord] = []

    async def worker() -> None:
        while True:
            if duration is not None and time.perf_counter() - start >= duration:
                return
            try:
                prompt = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            arrival = time.perf_counter()
            records.append(await _run_one(backend, prompt, arrival=arrival))

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return records


def collect_environment() -> dict[str, Any]:
    """Record what the run happened on.

    Every field is either observed or ``None``. torch and CUDA details are
    probed through a lazy import so this module still works on a machine with
    no torch installed.
    """
    env: dict[str, Any] = {
        "host": socket.gethostname(),
        "timestamp": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": None,
        # The HF baseline's behaviour depends on it: generate() merges the
        # checkpoint's generation config into the caller's by a rule that has
        # changed across releases. Run 2 did not record it.
        "transformers": _module_version("transformers"),
        "cuda": None,
        "driver": None,
        "gpu": None,
        "gpu_clocks": None,
        # Set by scripts/explorer_job.sbatch from whether `nvidia-smi -lgc`
        # succeeded; None when the run was launched some other way.
        "clocks_pinned": _env_flag("PAGEDSERVE_CLOCKS_PINNED"),
        **_git_state(),
    }
    try:
        import torch
    except ImportError:
        return env

    env["torch"] = torch.__version__
    env["cuda"] = torch.version.cuda
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
        smi = _nvidia_smi_query()
        if smi is not None:
            env["driver"] = smi.get("driver_version")
            env["gpu_clocks"] = {
                "sm_mhz": smi.get("clocks.sm"),
                "max_sm_mhz": smi.get("clocks.max.sm"),
            }
        env["extension"] = _extension_state()
    return env


def _module_version(name: str) -> str | None:
    """A package's version without importing it, or ``None`` if absent."""
    from importlib import metadata

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _env_flag(name: str) -> bool | None:
    value = os.environ.get(name)
    if value is None or value == "":
        return None
    return value.strip().lower() in ("1", "true", "yes")


def _git_state() -> dict[str, Any]:
    """The commit a run measured, and whether the tree had uncommitted changes.

    A dirty tree means the numbers came from code that exists nowhere else.
    """
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10
        )
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": None, "git_dirty": None}
    if commit.returncode != 0:
        return {"git_commit": None, "git_dirty": None}
    return {
        "git_commit": commit.stdout.strip(),
        "git_dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
    }


def _nvidia_smi_query() -> dict[str, str] | None:
    """Driver version and SM clocks of the card this process sees.

    torch exposes no driver version, so nvidia-smi is asked. The card is the
    first entry of CUDA_VISIBLE_DEVICES, the one torch calls device 0.
    """
    fields = ("driver_version", "clocks.sm", "clocks.max.sm")
    index = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                index,
                f"--query-gpu={','.join(fields)}",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0 or not result.stdout.strip():
        return None
    values = [v.strip() for v in result.stdout.strip().splitlines()[0].split(",")]
    return dict(zip(fields, values, strict=False))


def _extension_state() -> dict[str, Any]:
    """Whether the compiled kernels were importable, and which decode kernels they hold."""
    try:
        from pagedserve import extension
    except ImportError:
        return {"available": False}
    ops = extension.load()
    if ops is None:
        return {"available": False, "reason": extension.unavailable_reason()}
    kernels = [k for k in ("v1", "v2") if hasattr(ops, f"paged_attention_{k}")]
    return {"available": True, "paged_attention_kernels": kernels}


def build_result(
    records: Sequence[RequestRecord],
    *,
    config: dict[str, Any],
    workload: dict[str, Any],
    slo: SLO | None = None,
    warmup_requests: int = 0,
    warmup_seconds: float = 0.0,
    percentiles: Sequence[float] = DEFAULT_PERCENTILES,
    environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the result JSON described in AGENTS.md §6.

    Every record is written out, warmup included, because the file is the raw
    evidence. The ``summary`` block is computed *after* the warmup window is
    dropped, and the warmup parameters are recorded alongside it so a reader can
    recompute the summary differently from the same file.
    """
    measured = drop_warmup(records, num_requests=warmup_requests, seconds=warmup_seconds)
    return {
        "config": config,
        "environment": environment if environment is not None else collect_environment(),
        "workload": {
            **workload,
            "warmup_requests": warmup_requests,
            "warmup_seconds": warmup_seconds,
            "num_requests_measured": len(measured),
        },
        "requests": [r.to_dict() for r in records],
        "summary": summarize(measured, slo=slo, percentiles=percentiles),
    }


def write_result(path: str | Path, result: dict[str, Any]) -> Path:
    """Write a result file, creating parent directories as needed."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    return out


def synthetic_prompts(
    num_requests: int,
    *,
    max_tokens: int,
    words: int = 128,
) -> list[PromptRequest]:
    """Fixed-length placeholder prompts, for driving a mock backend.

    ``prompt_tokens`` is left unset: without a tokenizer this generator does not
    know the token count, and inventing one would put a fabricated number into
    a result file. Real workloads come from the dataset loader.
    """
    text = " ".join(["token"] * words)
    return [
        PromptRequest(prompt=text, max_tokens=max_tokens, request_id=f"synthetic-{i}")
        for i in range(num_requests)
    ]


def apply_long_prompts(
    prompts: list[PromptRequest],
    *,
    words: int,
    fraction: float,
    rng: random.Random,
) -> tuple[list[PromptRequest], int]:
    """Replace ``fraction`` of the prompts with long ones, ``words`` words each.

    Chunked prefill exists for one situation: a long prompt arriving while other
    requests are decoding, whose prefill would otherwise monopolise a step and
    stall every stream in the batch. ShareGPT's first turns are mostly short, so
    that situation has to be put into the workload deliberately, at a known rate,
    for the ITL tail with and without chunking to be comparable.

    Each long prompt opens with its own index, so no two share a first block and
    a run with prefix caching on cannot turn the experiment into a cache test.
    Returns the prompts and how many were replaced, for the result file.
    """
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"long-prompt fraction must be in [0, 1], got {fraction}")
    if words <= 0 or fraction == 0:
        return prompts, 0
    count = round(len(prompts) * fraction)
    # Chosen by index for the same reason as apply_shared_prefix: arrival order
    # is part of the workload and must be identical across the arms compared.
    chosen = set(rng.sample(range(len(prompts)), count)) if count else set()
    filler = " ".join(["token"] * max(0, words - 2))
    out = [
        replace(p, prompt=f"request {i} {filler}") if i in chosen else p
        for i, p in enumerate(prompts)
    ]
    return out, len(chosen)


SHARED_PREFIX_SENTENCE = (
    "You are a helpful assistant. Answer accurately, cite your sources, and say "
    "so plainly when you do not know. Keep responses concise unless asked to "
    "elaborate. Do not speculate about facts you cannot verify. "
)


def shared_prefix_text(words: int) -> str:
    """A deterministic stand-in for a system prompt, ``words`` words long.

    Deterministic because the prefix cache keys on token identity: two requests
    only share blocks if their prompts are byte-identical from position zero, so
    a randomised prefix would measure nothing. The text is realistic enough to
    tokenize like a real system prompt rather than compressing into a handful of
    repeated tokens the way ``"token token token"`` would.
    """
    if words <= 0:
        return ""
    pool = SHARED_PREFIX_SENTENCE.split()
    out = [pool[i % len(pool)] for i in range(words)]
    return " ".join(out) + "\n\n"


def apply_shared_prefix(
    prompts: list[PromptRequest],
    *,
    words: int,
    fraction: float,
    rng: random.Random,
) -> tuple[list[PromptRequest], int]:
    """Prepend one identical prefix to ``fraction`` of the prompts.

    Prefix caching is invisible on a workload where no two prompts share an
    opening, which is exactly what ShareGPT is — every conversation starts
    differently. Measuring the cache therefore needs a workload that *has* a
    shared prefix, and needs the shared fraction to be a knob rather than a
    constant, because the honest way to report a TTFT improvement is as a curve
    against that fraction (roadmap Phase 8).

    Returns the prompts and how many of them actually carry the prefix, so the
    result file records the realised fraction rather than the requested one.
    """
    # Range check first: 0.0 is a legitimate sweep point meaning "no sharing",
    # but a negative or >1 fraction is a typo, and treating it as "disabled"
    # would silently produce the 0% arm under a label claiming otherwise.
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"shared-prefix fraction must be in [0, 1], got {fraction}")
    if words <= 0 or fraction == 0:
        return prompts, 0

    prefix = shared_prefix_text(words)
    count = round(len(prompts) * fraction)
    # Chosen by index rather than by shuffling the list: the arrival order is
    # part of the experiment, and reordering it here would silently change the
    # workload between the caching and non-caching arms.
    chosen = set(rng.sample(range(len(prompts)), count)) if count else set()
    out = [
        replace(p, prompt=prefix + p.prompt) if i in chosen else p for i, p in enumerate(prompts)
    ]
    return out, len(chosen)


class ContextFilter:
    """Keeps every prompt inside the context window, identically for every arm.

    One rule, applied before any backend sees a request: the prompt, plus any
    shared prefix the run will prepend, plus ``max_tokens``, must fit
    ``max_seq_len``. Without it each system decides for itself -- the static
    arm fails a request (and with it the whole batch), the continuous arm
    serves it, vLLM answers 400 -- and the arms quietly measure different
    workloads. ShareGPT has a long tail of multi-thousand-token first turns,
    so this is not hypothetical.

    Counts what it saw and refused, for the result file.
    """

    def __init__(
        self, tokenizer: Any, *, max_seq_len: int, max_tokens: int, reserve_tokens: int = 0
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.max_tokens = max_tokens
        self.reserve_tokens = reserve_tokens
        self.checked = 0
        self.rejected = 0
        self.dropped_after_transforms = 0

    @property
    def budget(self) -> int:
        """Prompt tokens a request may carry before its own text, after the reserve."""
        return self.max_seq_len - self.max_tokens - self.reserve_tokens

    def __call__(self, text: str) -> bool:
        self.checked += 1
        fits = len(self.tokenizer(text).input_ids) <= self.budget
        if not fits:
            self.rejected += 1
        return fits

    def final_check(self, prompts: list[PromptRequest]) -> list[PromptRequest]:
        """Drop anything the transforms pushed over the limit. Expected to drop nothing."""
        kept = [
            p
            for p in prompts
            if p.prompt_tokens is None or p.prompt_tokens + p.max_tokens <= self.max_seq_len
        ]
        self.dropped_after_transforms = len(prompts) - len(kept)
        if self.dropped_after_transforms:
            logger.warning(
                "%d prompts exceeded max_seq_len after the prefix/long-prompt transforms "
                "and were dropped",
                self.dropped_after_transforms,
            )
        return kept

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_seq_len": self.max_seq_len,
            "max_tokens": self.max_tokens,
            "reserve_tokens": self.reserve_tokens,
            "pool_checked": self.checked,
            "pool_rejected": self.rejected,
            "dropped_after_transforms": self.dropped_after_transforms,
        }


def load_sharegpt(
    path: str | Path,
    num_requests: int,
    *,
    rng: random.Random,
    max_tokens: int,
    fits: Callable[[str], bool] | None = None,
) -> list[PromptRequest]:
    """Load prompts from a ShareGPT-format conversation dump.

    Takes the first human turn of each conversation as the prompt. ShareGPT is
    the standard choice because its length distribution is heavy-tailed and
    highly variable, and variance is precisely what a paged allocator exploits;
    a uniform-length synthetic workload would understate the effect.

    ``prompt_tokens`` is left as ``None`` — counting tokens requires the
    server's own tokenizer, and the backend that has one should report it.

    ``fits``, when given, is consulted lazily while walking the shuffled pool:
    prompts it refuses are skipped and the next one taken, so the run still
    gets ``num_requests`` prompts and only about that many are tokenized. The
    shuffle consumes the same randomness either way, so the arrival schedule
    drawn from ``rng`` afterwards is unchanged by filtering.
    """
    entries = json.loads(Path(path).read_text())
    prompts: list[str] = []
    for entry in entries:
        turns = entry.get("conversations") or []
        first_human = next((t for t in turns if t.get("from") == "human"), None)
        if first_human and first_human.get("value"):
            prompts.append(first_human["value"])
    if not prompts:
        raise ValueError(f"no usable human turns found in {path}")
    rng.shuffle(prompts)
    if fits is not None:
        accepted: list[str] = []
        for text in prompts:
            if len(accepted) == num_requests:
                break
            if fits(text):
                accepted.append(text)
        if not accepted:
            raise ValueError(f"no prompt in {path} fits the context window")
        prompts = accepted
    # Cycle if the dataset is smaller than the requested request count, so a
    # long sweep does not silently run short.
    chosen = [prompts[i % len(prompts)] for i in range(num_requests)]
    return [
        PromptRequest(prompt=text, max_tokens=max_tokens, request_id=f"sharegpt-{i}")
        for i, text in enumerate(chosen)
    ]


def _build_backend(name: str, args: argparse.Namespace) -> BackendFn:
    """Resolve a backend by name.

    Every backend is the same async callable, so adding one never changes the
    generator, the timestamps, or the result format -- which is what lets an
    in-process engine, an HTTP server and vLLM be compared at all.
    """
    if name == "mock":
        return MockBackend(ttft=args.mock_ttft, itl=args.mock_itl)
    if name == "hf":
        # Imported lazily: this module must stay importable on a machine with
        # no torch, and the harness is tested there (AGENTS.md section 4).
        from bench.baseline_hf import BaselineConfig, HFBaselineBackend, load_model_and_tokenizer

        if not args.model:
            raise ValueError("--model is required for the hf backend")
        config = BaselineConfig(
            model=args.model,
            device=args.device,
            dtype=args.dtype,
            # Sequential is static batching with a batch of one, so the two
            # modes share a single timing path and stay comparable.
            max_batch_size=1 if args.baseline_mode == "sequential" else args.concurrency,
            batch_timeout=args.batch_timeout,
            ignore_eos=args.ignore_eos,
        )
        model, tokenizer = load_model_and_tokenizer(config)
        return HFBaselineBackend(model, tokenizer, config)
    if name == "pagedserve":
        from bench.pagedserve_backend import PagedServeBackend, StaticEngineBackend
        from pagedserve.config import CacheConfig, SchedulerConfig
        from pagedserve.engine import LLMEngine

        if not args.model:
            raise ValueError("--model is required for the pagedserve backend")
        # --no-paging routes back to the Phase 1 contiguous cache. Keeping that
        # arm alive turns the headline comparison into a controlled experiment
        # with paging as the only variable, instead of a cross-system
        # comparison confounded by a hundred implementation differences.
        from pagedserve.engine import default_attn_backend

        attn = (
            "contiguous"
            if args.no_paging
            else (args.attn_backend or default_attn_backend(args.device))
        )
        engine = LLMEngine.from_pretrained(
            args.model,
            device=args.device,
            dtype=args.dtype,
            cache=CacheConfig(
                max_seq_len=args.max_seq_len,
                max_num_seqs=args.max_num_seqs,
                block_size=args.block_size,
                num_blocks_override=args.num_blocks,
                swap_space_blocks=args.swap_space_blocks,
                # Off by default so the arm that measures the cache's effect has
                # a control to measure against. The Phase 5 claim is a *paired*
                # number -- TTFT with caching over TTFT without, same workload,
                # same seed -- so the flag has to be settable per run.
                enable_prefix_caching=args.enable_prefix_caching,
            ),
            scheduler=SchedulerConfig(
                max_num_batched_tokens=args.max_num_batched_tokens,
                max_num_seqs=args.max_num_seqs,
                preemption_policy=args.preemption_policy,
                enable_chunked_prefill=args.enable_chunked_prefill,
                # Recorded, so the config block says which arm ran. Both static
                # arms run through StaticEngineBackend (engine.generate), which
                # does not consult the scheduler; the flag is the truth either way.
                static_batching=bool(args.static_batching or args.no_paging),
            ),
            attn_backend=attn,
            enable_cuda_graphs=args.enable_cuda_graphs,
            paged_attention_kernel=args.paged_attention_kernel,
        )
        # Static batching is the arm for both the contiguous cache and the
        # paged-without-scheduling comparison; the contiguous backend cannot do
        # continuous batching at all, since its whole layout assumes lockstep.
        if args.no_paging or args.static_batching:
            backend = StaticEngineBackend(
                engine, max_batch_size=args.concurrency or 1, ignore_eos=args.ignore_eos
            )
        else:
            if args.mode == "closed" and args.concurrency > args.max_num_seqs:
                # Not an error: the extra requests queue, which is what an
                # engine does. But the run then measures the cap, not the
                # concurrency on its label -- the A6000 run 2's c64 points.
                logger.warning(
                    "concurrency %d exceeds --max-num-seqs %d: at most %d sequences run "
                    "and the rest queue, so TTFT includes that wait",
                    args.concurrency,
                    args.max_num_seqs,
                    args.max_num_seqs,
                )
            backend = PagedServeBackend(engine, ignore_eos=args.ignore_eos)
        # The engine speaks token ids, so the run needs a tokenizer for the
        # pre-pass. Attached here so _main_async finds it the same way it finds
        # the HuggingFace baseline's.
        from transformers import AutoTokenizer

        from pagedserve.model.loader import resolve_model_path

        backend.tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(args.model))
        return backend
    if name == "openai":
        from bench.http_backend import HTTPBackendConfig, OpenAIHTTPBackend

        if not args.model:
            raise ValueError(
                "--model is required for the openai backend: it is sent as the request's "
                "model field and names the tokenizer used to count prompt tokens"
            )
        backend = OpenAIHTTPBackend(
            HTTPBackendConfig(
                base_url=args.base_url,
                model=args.served_model_name or args.model,
                endpoint=args.http_endpoint,
                ignore_eos=args.ignore_eos,
            )
        )
        # Optional: only for counting prompt tokens. The request carries text,
        # so the server tokenizes on its own clock, exactly as a client's
        # request would be. Without a tokenizer prompt_tokens stays unknown
        # rather than estimated.
        try:
            from transformers import AutoTokenizer

            from pagedserve.model.loader import resolve_model_path

            backend.tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(args.model))
        except Exception as exc:  # noqa: BLE001 - counting is optional, the run is not
            logger.warning("no tokenizer for %s (%s); prompt_tokens will be null", args.model, exc)
        return backend
    raise ValueError(f"unknown backend {name!r} (available: mock, hf, pagedserve, openai)")


def build_parser() -> argparse.ArgumentParser:
    """The loadgen CLI. Public so bench/sweep.py can validate the commands it emits."""
    parser = argparse.ArgumentParser(
        description="PagedServe load generator: Poisson open-loop and closed-loop modes."
    )
    parser.add_argument(
        "--backend",
        default="mock",
        choices=("mock", "hf", "pagedserve", "openai"),
        help="mock | hf (HuggingFace baseline) | pagedserve (in-process engine) | openai "
        "(any OpenAI-compatible server over HTTP: `python -m pagedserve.server` or "
        "`vllm serve`).",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000/v1",
        help="openai backend: the server's API root.",
    )
    parser.add_argument(
        "--http-endpoint",
        default="completions",
        choices=("completions", "chat"),
        help="openai backend: /completions sends the raw prompt; /chat applies the "
        "server's chat template.",
    )
    parser.add_argument(
        "--served-model-name",
        default=None,
        help="openai backend: the model field to send, when the server registered the "
        "model under a different name than --model.",
    )
    parser.add_argument(
        "--mode",
        default="poisson",
        choices=("poisson", "closed"),
        help="poisson = open-loop arrivals at --rate; closed = --concurrency workers.",
    )
    parser.add_argument("--rate", type=float, default=1.0, help="Requests/sec in poisson mode.")
    parser.add_argument("--concurrency", type=int, default=1, help="Workers in closed mode.")
    parser.add_argument("--num-requests", type=int, default=64)
    parser.add_argument("--duration", type=float, default=None, help="Stop issuing after N sec.")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument(
        "--ignore-eos",
        action="store_true",
        help="Generate exactly --max-tokens per request on every backend, never stopping on "
        "a stop token (vLLM's ignore_eos). Equal work across arms whose numerics sample "
        "different tokens. Recorded as workload.stop_policy.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seeds the arrival process.")
    parser.add_argument("--dataset", default=None, help="Path to a ShareGPT-format JSON file.")
    parser.add_argument("--warmup-requests", type=int, default=0)
    parser.add_argument("--warmup-seconds", type=float, default=0.0)
    parser.add_argument("--slo-ttft", type=float, default=None, help="Goodput TTFT bound (sec).")
    parser.add_argument("--slo-tpot", type=float, default=None, help="Goodput TPOT bound (sec).")
    parser.add_argument("--slo-e2e", type=float, default=None, help="Goodput E2E bound (sec).")
    parser.add_argument("--output", default=None, help="Result JSON path.")
    parser.add_argument("--model", default=None, help="Model id or path for the hf backend.")
    parser.add_argument("--device", default=None, help="Override device (cuda/mps/cpu).")
    parser.add_argument("--dtype", default=None, help="Override dtype (bfloat16/float16/float32).")
    parser.add_argument(
        "--baseline-mode",
        default="static",
        choices=("sequential", "static"),
        help="hf backend: sequential runs one request at a time; static batches up to "
        "--concurrency requests together.",
    )
    parser.add_argument(
        "--batch-timeout",
        type=float,
        default=0.05,
        help="hf static batching: seconds to wait for a batch to fill.",
    )
    parser.add_argument(
        "--no-paging",
        action="store_true",
        help="pagedserve backend: use the Phase 1 contiguous KV cache. The "
        "ablation arm -- same code, paging as the only variable.",
    )
    parser.add_argument(
        "--static-batching",
        action="store_true",
        help="pagedserve backend: paged KV but static batching. Isolates the "
        "scheduler from paging when compared against the default.",
    )
    parser.add_argument(
        "--shared-prefix-words",
        type=int,
        default=0,
        help="Prepend an identical synthetic system prompt of this many words. "
        "0 disables it. ShareGPT conversations share no opening, so without "
        "this a prefix-caching run has nothing to hit on.",
    )
    parser.add_argument(
        "--shared-prefix-fraction",
        type=float,
        default=1.0,
        help="Fraction of requests carrying the shared prefix. Sweeping this "
        "from 0 to 0.9 is what turns a TTFT claim into a curve.",
    )
    parser.add_argument(
        "--enable-prefix-caching",
        action="store_true",
        help="pagedserve backend: reuse KV blocks across requests that share a "
        "block-aligned prefix. Reuse needs staggered arrivals -- requests "
        "admitted in the same step have no computed KV to share, so a burst "
        "shows a 0%% hit rate and that is correct.",
    )
    parser.add_argument(
        "--prompt-words",
        type=int,
        default=0,
        help="Use fixed-length synthetic prompts of this many words instead of the "
        "dataset. The preemption sweep needs prompt length as a controlled variable, "
        "which a heavy-tailed dataset cannot give it.",
    )
    parser.add_argument(
        "--long-prompt-words",
        type=int,
        default=0,
        help="Replace --long-prompt-fraction of the prompts with prompts this many "
        "words long. 0 disables it. The chunked-prefill workload.",
    )
    parser.add_argument("--long-prompt-fraction", type=float, default=0.0)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument(
        "--num-blocks",
        type=int,
        default=None,
        help="Skip capacity profiling and size the cache explicitly. Required "
        "off CUDA, where free device memory cannot be measured.",
    )
    parser.add_argument("--swap-space-blocks", type=int, default=512)
    parser.add_argument(
        "--preemption-policy",
        default="recompute",
        choices=("recompute", "swap"),
        help="How evicted sequences are handled under memory pressure.",
    )
    parser.add_argument(
        "--attn-backend",
        default=None,
        choices=("contiguous", "gather", "cuda"),
        help="pagedserve backend: attention backend. Defaults to 'cuda' when the "
        "compiled extension and a CUDA device are present, else 'gather'.",
    )
    parser.add_argument(
        "--paged-attention-kernel",
        default="v2",
        choices=("v1", "v2"),
        help="pagedserve backend, cuda attention: which decode kernel to launch. v1 is the "
        "kept control (one block per head and sequence); v2 is split-K with 16-byte loads.",
    )
    parser.add_argument(
        "--enable-chunked-prefill",
        action="store_true",
        help="pagedserve backend: split long prompts into token-budget chunks.",
    )
    parser.add_argument(
        "--enable-cuda-graphs",
        action="store_true",
        help="pagedserve backend: replay decode steps from CUDA graphs (cuda backend).",
    )
    parser.add_argument(
        "--arm",
        default=None,
        help="Ablation arm label written to workload.arm (set by bench/sweep.py).",
    )
    parser.add_argument(
        "--sweep",
        default=None,
        help="Sweep name written to workload.sweep (set by bench/sweep.py).",
    )
    parser.add_argument("--mock-ttft", type=float, default=0.01)
    parser.add_argument("--mock-itl", type=float, default=0.001)
    return parser


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


async def _main_async(args: argparse.Namespace) -> dict[str, Any]:
    rng = random.Random(args.seed)
    backend = _build_backend(args.backend, args)
    tokenizer = getattr(backend, "tokenizer", None)
    context_filter: ContextFilter | None = None
    if tokenizer is not None:
        reserve = 0
        if args.shared_prefix_words > 0:
            # The prefix is prepended after selection; leave room for it, plus
            # a little for tokens that merge or split at the seam.
            reserve = len(tokenizer(shared_prefix_text(args.shared_prefix_words)).input_ids) + 2
        context_filter = ContextFilter(
            tokenizer,
            max_seq_len=args.max_seq_len,
            max_tokens=args.max_tokens,
            reserve_tokens=reserve,
        )

    if args.prompt_words > 0:
        if args.dataset:
            logger.warning("--prompt-words overrides --dataset %s", args.dataset)
        prompts = synthetic_prompts(
            args.num_requests, max_tokens=args.max_tokens, words=args.prompt_words
        )
        dataset_name = f"synthetic-{args.prompt_words}w"
    elif args.dataset:
        prompts = load_sharegpt(
            args.dataset,
            args.num_requests,
            rng=rng,
            max_tokens=args.max_tokens,
            fits=context_filter,
        )
        dataset_name = str(args.dataset)
    else:
        prompts = synthetic_prompts(args.num_requests, max_tokens=args.max_tokens)
        dataset_name = "synthetic"

    prompts, num_long = apply_long_prompts(
        prompts, words=args.long_prompt_words, fraction=args.long_prompt_fraction, rng=rng
    )

    # Applied before tokenization so the shared span is tokenized as part of the
    # prompt, exactly as a real system prompt would be.
    prompts, num_prefixed = apply_shared_prefix(
        prompts,
        words=args.shared_prefix_words,
        fraction=args.shared_prefix_fraction,
        rng=rng,
    )

    # A backend that owns a tokenizer can fill in the prompt lengths the dataset
    # loader refused to guess, which is what makes prompt throughput reportable.
    if tokenizer is not None:
        from bench.baseline_hf import tokenize_prompts

        prompts = tokenize_prompts(prompts, tokenizer)
    if context_filter is not None:
        prompts = context_filter.final_check(prompts)

    lag: DispatchLag | None = None
    try:
        if args.mode == "poisson":
            records, lag = await run_open_loop(
                backend, prompts, rate=args.rate, rng=rng, duration=args.duration
            )
        else:
            records = await run_closed_loop(
                backend, prompts, concurrency=args.concurrency, duration=args.duration
            )
    finally:
        aclose = getattr(backend, "aclose", None)
        if aclose is not None:
            await aclose()

    server_info: Any = None
    if args.backend == "openai":
        # What the run was against, as the server itself describes it. A vLLM
        # number and a PagedServe number are only comparable if the file says
        # which was which without relying on the arm label.
        from bench.http_backend import fetch_json

        try:
            server_info = await fetch_json(args.base_url, "/models")
        except Exception as exc:  # noqa: BLE001 - provenance, not the measurement
            logger.warning("could not read %s/models: %s", args.base_url, exc)

    slo = SLO(ttft=args.slo_ttft, tpot=args.slo_tpot, e2e=args.slo_e2e)
    workload: dict[str, Any] = {
        "dataset": dataset_name,
        "arrival": "poisson" if args.mode == "poisson" else "closed_loop",
        "rate": args.rate if args.mode == "poisson" else None,
        "concurrency": args.concurrency if args.mode == "closed" else None,
        "num_requests": len(records),
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        # Whether output length was the model's choice or fixed at max_tokens.
        # Two runs that differ here did different amounts of work.
        "stop_policy": "ignore_eos" if args.ignore_eos else "checkpoint_eos",
    }
    if lag is not None:
        workload["dispatch_lag"] = lag.to_dict()
    # Which prompts were eligible at all. Every arm of a comparison must show
    # the same filter, or they did not run the same workload.
    workload["context_filter"] = context_filter.to_dict() if context_filter else None

    # The realised fraction, not the requested one: a TTFT number from a
    # prefix-caching run is uninterpretable without the shared-prefix share of
    # the workload it was measured on.
    if args.shared_prefix_words > 0:
        workload["shared_prefix"] = {
            "words": args.shared_prefix_words,
            "requested_fraction": args.shared_prefix_fraction,
            "num_requests_with_prefix": num_prefixed,
            "realised_fraction": num_prefixed / len(prompts) if prompts else None,
        }

    if args.prompt_words > 0:
        workload["prompt_words"] = args.prompt_words
    if args.long_prompt_words > 0:
        workload["long_prompts"] = {
            "words": args.long_prompt_words,
            "requested_fraction": args.long_prompt_fraction,
            "num_requests_long": num_long,
            "realised_fraction": num_long / len(prompts) if prompts else None,
        }

    if args.arm:
        # An explicit label beats inference in bench/plot.py.
        workload["arm"] = args.arm
    if args.sweep:
        workload["sweep"] = args.sweep

    http_stats = getattr(backend, "stats", None)
    if callable(http_stats):
        # How tokens were counted over HTTP: SSE text events, against the
        # server's own usage count when it reports one.
        workload["http"] = http_stats()

    step_stats = getattr(backend, "step_stats", None)
    if callable(step_stats) and (steps := step_stats()) is not None:
        # The prefix experiment's direct evidence: prefill the engine did.
        workload["step_stats"] = steps

    kv_stats = getattr(backend, "kv_stats", None)
    if callable(kv_stats) and (stats := kv_stats()) is not None:
        workload["kv_stats"] = stats

    # Evidence that a batching backend actually batched. Without this, a static
    # batching run that silently degraded to batches of one would be
    # indistinguishable from a sequential run in the result file.
    if hasattr(backend, "engine") and backend.engine.scheduler is not None:
        # Preemption counts are evidence, not trivia: a run whose throughput
        # came at the cost of constant eviction is not the same result as one
        # that never thrashed.
        workload["scheduler"] = {
            "steps": backend.steps,
            "preemptions": backend.engine.scheduler.num_preemptions,
        }

    if hasattr(backend, "engine"):
        stats = backend.engine.prefix_cache_stats()
        if stats is not None:
            # Hit rate alone is not interpretable, so tokens_saved travels with
            # it: a hit on one block and a hit on a whole system prompt count
            # the same and mean nothing alike.
            workload["prefix_cache"] = stats

    batch_sizes = getattr(backend, "batch_sizes", None)
    if batch_sizes:
        workload["batching"] = {
            "num_batches": len(batch_sizes),
            "mean_batch_size": sum(batch_sizes) / len(batch_sizes),
            "max_batch_size": max(batch_sizes),
        }

    return build_result(
        records,
        config={
            "backend": args.backend,
            "mode": args.mode,
            "backend_config": (backend.config.to_dict() if hasattr(backend, "config") else None),
            # The full EngineConfig dump AGENTS.md section 6 asks for. Without
            # it a run is not reproducible, however good its numbers look.
            "engine": (backend.engine.config_dict() if hasattr(backend, "engine") else None),
            # The model a run measured, at the top level, because an HTTP run
            # has no engine config to read it from.
            "model": args.model,
            "server": server_info,
        },
        workload=workload,
        slo=slo if not slo.is_empty() else None,
        warmup_requests=args.warmup_requests,
        warmup_seconds=args.warmup_seconds,
    )


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)
    result = asyncio.run(_main_async(args))

    if args.output:
        path = write_result(args.output, result)
        print(f"wrote {path}")
    else:
        print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
