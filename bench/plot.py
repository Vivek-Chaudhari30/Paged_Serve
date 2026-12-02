"""Regenerate every README chart from committed result JSON files.

Usage
-----
::

    python -m bench.plot --results results/<dir> --out figures/

Each chart is skipped (with a message) when its required inputs are absent.
A partial sweep — only some arms or concurrency levels present — still plots
whatever it has.

matplotlib is a dev dependency (``pip install -e '.[dev]'``).  Never import
this module from runtime code; it has no place in the serve path.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)

# Canonical arm order for legend stability across runs.
ARM_ORDER: list[str] = [
    "hf-sequential",
    "hf-static",
    "ps-contiguous",
    "ps-paged",
    "ps-continuous",
]

# The kernel sweep: each arm adds one thing to the one before it.
KERNEL_ARMS: list[str] = ["ps-gather", "ps-cuda-v1", "ps-cuda", "ps-cuda-graphs"]
# The same client against two servers (bench/http_backend.py).
HTTP_ARMS: list[str] = ["ps-http", "vllm-http"]

_ARM_COLORS: dict[str, str] = {
    "hf-sequential": "#1f77b4",
    "hf-static": "#ff7f0e",
    "ps-contiguous": "#2ca02c",
    "ps-paged": "#d62728",
    "ps-continuous": "#9467bd",
    "ps-gather": "#7f7f7f",
    "ps-cuda-v1": "#8c564b",
    "ps-cuda": "#e377c2",
    "ps-cuda-graphs": "#bcbd22",
    "ps-http": "#9467bd",
    "vllm-http": "#17becf",
}

_ARM_LABELS: dict[str, str] = {
    "hf-sequential": "HF sequential",
    "hf-static": "HF static-batch",
    "ps-contiguous": "PS contiguous",
    "ps-paged": "PS paged",
    "ps-continuous": "PS continuous",
    "ps-gather": "PS gather (Python read path)",
    "ps-cuda-v1": "PS CUDA kernel v1",
    "ps-cuda": "PS CUDA kernel v2",
    "ps-cuda-graphs": "PS CUDA kernel v2 + graphs",
    "ps-http": "PagedServe over HTTP",
    "vllm-http": "vLLM over HTTP",
}

# Sweeps whose runs hold some other variable fixed at one concurrency (block
# size, a starved cache, a shared prefix, long prompts). Pooling them into a
# concurrency chart would average different experiments into one point.
_NON_CONCURRENCY_SWEEPS = frozenset({"block-size", "preemption", "prefix", "chunked-prefill"})

# Each entry: (summary-key-suffix, legend-label, linestyle).
_PCTILE_STYLES: list[tuple[str, str, str]] = [
    ("p50", "P50", "-"),
    ("p95", "P95", "--"),
    ("p99", "P99", ":"),
]


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class RunRecord:
    """One committed result JSON file, parsed into the scalar fields needed for plotting.

    Only the precomputed summary statistics are stored here; the per-request
    timings in ``requests`` are not re-read, because the summary was already
    computed when the file was written.
    """

    path: Path
    arm: str
    gpu: str
    model: str
    dataset: str
    concurrency: int | None
    max_tokens: int | None
    # workload.prefix_fraction if the sweep set it; None otherwise.
    prefix_fraction: float | None
    # True when workload.prefix_cache is a non-empty dict.
    prefix_cache_on: bool
    # workload.prefix_cache.hit_rate, or None.
    prefix_hit_rate: float | None
    # summary.output_throughput (tokens / s).
    output_throughput: float | None
    ttft_p50: float | None
    ttft_p95: float | None
    ttft_p99: float | None
    itl_p50: float | None
    itl_p95: float | None
    itl_p99: float | None
    # summary.kv_utilization or workload.kv_stats.mean_utilization.
    kv_utilization: float | None
    # config.engine.cache.block_size (pagedserve runs only).
    block_size: int | None = None
    # config.engine.scheduler.preemption_policy (pagedserve runs only).
    preemption_policy: str | None = None
    # workload.scheduler.preemptions.
    preemptions: int | None = None
    # workload.sweep, written by bench/sweep.py; None for runs from elsewhere.
    sweep: str | None = None
    # workload.prompt_words: fixed synthetic prompt length, when the run had one.
    prompt_words: int | None = None
    # config.engine.scheduler: whether prompts were chunked, and the step budget.
    chunked_prefill: bool | None = None
    max_num_batched_tokens: int | None = None
    # workload.step_stats: prefill the engine actually did, per request issued.
    prefill_tokens_per_request: float | None = None
    prefill_step_seconds_per_request: float | None = None


# ---------------------------------------------------------------------------
# Arm inference
# ---------------------------------------------------------------------------


def _infer_arm(result: dict[str, Any]) -> str | None:
    """Return the ablation arm label, or None when it cannot be determined.

    Checks ``workload.arm`` first — an explicit label that sweep.py can write.
    Falls back to inference from ``config`` fields for result files that pre-date
    the field.  Returns None when the arm is genuinely ambiguous; the caller logs
    and skips the file.
    """
    arm: str | None = (result.get("workload") or {}).get("arm")
    if arm:
        return arm

    config = result.get("config") or {}
    backend = config.get("backend")

    if backend == "hf":
        bc = config.get("backend_config") or {}
        return "hf-sequential" if (bc.get("max_batch_size") or 1) <= 1 else "hf-static"

    if backend == "pagedserve":
        engine_cfg = config.get("engine") or {}
        attn = engine_cfg.get("attn_backend") or engine_cfg.get("attention_backend") or ""
        if attn == "contiguous":
            return "ps-contiguous"
        # Distinguish paged-static from paged-continuous. The engine config
        # records the flag the run used; trust it whenever it is present.
        static = (engine_cfg.get("scheduler") or {}).get("static_batching")
        if static is not None:
            return "ps-paged" if static else "ps-continuous"
        # Older files without the flag fall back to a step-count heuristic,
        # which the A6000 runs showed can misfire: it assumes StaticEngineBackend
        # completes one batch per engine.step() (steps close to the number of
        # batches) while PagedServeBackend steps many times per batch.
        workload = result.get("workload") or {}
        sched = workload.get("scheduler") or {}
        batching = workload.get("batching") or {}
        steps: int = sched.get("steps") or 0
        num_batches: int = batching.get("num_batches") or 0
        if num_batches > 0 and 0 < steps <= num_batches * 2:
            return "ps-paged"
        return "ps-continuous"

    return None


# ---------------------------------------------------------------------------
# Result parsing
# ---------------------------------------------------------------------------


def _parse_result(path: Path) -> RunRecord | None:
    """Read one result JSON and return a RunRecord, or None when the file is unusable.

    A file is unusable when it lacks a GPU label (AGENTS.md §6: a chart that
    cannot state its hardware is not allowed to render) or a model name.
    """
    try:
        raw: dict[str, Any] = json.loads(path.read_text())
    except Exception as exc:  # noqa: BLE001
        logger.warning("skipping %s: JSON parse error: %s", path, exc)
        return None

    env = raw.get("environment") or {}
    gpu: str | None = env.get("gpu")
    if not gpu:
        logger.warning(
            "skipping %s: environment.gpu is absent — AGENTS.md §6 requires every "
            "chart to state its hardware",
            path,
        )
        return None

    if raw.get("kind") == "kernel_microbench":
        # Not a load-generator run; plot_kernel_microbench reads these.
        return None

    config = raw.get("config") or {}
    engine_cfg = config.get("engine") or {}
    backend_cfg = config.get("backend_config") or {}
    model = _model_name(config, engine_cfg, backend_cfg)
    if not model:
        logger.warning("skipping %s: model name not found in config", path)
        return None

    arm = _infer_arm(raw)
    if not arm:
        logger.warning(
            "skipping %s: cannot determine arm from config — "
            "add workload.arm explicitly to avoid this",
            path,
        )
        return None

    workload = raw.get("workload") or {}
    summary = raw.get("summary") or {}
    pc = workload.get("prefix_cache") or {}
    kv_stats = workload.get("kv_stats") or {}
    step_stats = workload.get("step_stats") or {}
    sched_cfg = engine_cfg.get("scheduler") or {}

    # loadgen records the *realised* shared fraction under workload.shared_prefix
    # (how many requests actually carried it). A flat prefix_fraction is
    # accepted too, for files written by other tools.
    prefix_fraction = workload.get("prefix_fraction")
    if prefix_fraction is None:
        prefix_fraction = (workload.get("shared_prefix") or {}).get("realised_fraction")

    kv_util: float | None = (
        summary.get("kv_utilization")
        or kv_stats.get("mean_utilization")
        or workload.get("kv_utilization")
    )

    return RunRecord(
        path=path,
        arm=arm,
        gpu=str(gpu),
        model=str(model),
        dataset=str(workload.get("dataset") or "unknown"),
        concurrency=workload.get("concurrency"),
        max_tokens=workload.get("max_tokens"),
        prefix_fraction=prefix_fraction,
        prefix_cache_on=bool(pc),
        prefix_hit_rate=pc.get("hit_rate"),
        output_throughput=summary.get("output_throughput"),
        ttft_p50=summary.get("ttft_p50"),
        ttft_p95=summary.get("ttft_p95"),
        ttft_p99=summary.get("ttft_p99"),
        itl_p50=summary.get("itl_p50"),
        itl_p95=summary.get("itl_p95"),
        itl_p99=summary.get("itl_p99"),
        kv_utilization=kv_util,
        prefill_tokens_per_request=step_stats.get("prefill_tokens_per_request"),
        prefill_step_seconds_per_request=step_stats.get("prefill_step_seconds_per_request"),
        block_size=(engine_cfg.get("cache") or {}).get("block_size"),
        preemption_policy=sched_cfg.get("preemption_policy"),
        preemptions=(workload.get("scheduler") or {}).get("preemptions"),
        sweep=workload.get("sweep"),
        prompt_words=workload.get("prompt_words"),
        chunked_prefill=sched_cfg.get("enable_chunked_prefill"),
        max_num_batched_tokens=sched_cfg.get("max_num_batched_tokens"),
    )


def _model_name(
    config: dict[str, Any], engine_cfg: dict[str, Any], backend_cfg: dict[str, Any]
) -> str | None:
    """The model a run measured, from wherever its writer put it.

    The engine dump nests a whole ModelConfig under ``model``; its ``name`` is
    the label. Charts are grouped by this string, so a dict rendered with
    ``str()`` would both read badly and split one model into two groups.
    """
    for candidate in (config.get("model"), engine_cfg.get("model"), backend_cfg.get("model")):
        if isinstance(candidate, dict):
            candidate = candidate.get("name")
        if candidate:
            return str(candidate)
    return None


# ---------------------------------------------------------------------------
# Plotting primitives
# ---------------------------------------------------------------------------


def _hw_title(gpu: str, model: str, dataset: str) -> str:
    return f"{gpu} · {model} · {dataset}"


def _hw_safe(gpu: str, model: str, dataset: str) -> str:
    """Filesystem-safe directory name for a (gpu, model, dataset) triple."""
    return "_".join(part.replace(" ", "_").replace("/", "_") for part in (gpu, model, dataset))


def _median_band(
    ys_by_x: dict[float, list[float]],
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Reduce ``{x: [y, y, ...]}`` to ``(xs, medians, mins, maxs)`` for plotting.

    AGENTS.md §6 rule 4: report the median, never a bare mean.  Spread is
    min/max across repeats at each x, drawn as a shaded band.  All four return
    lists are always the same length; x values whose value list is empty are
    silently skipped.
    """
    result_xs: list[float] = []
    medians: list[float] = []
    lo: list[float] = []
    hi: list[float] = []
    for x in sorted(ys_by_x):
        vals = [v for v in ys_by_x[x] if v is not None]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        result_xs.append(x)
        medians.append(float(np.median(arr)))
        lo.append(float(arr.min()))
        hi.append(float(arr.max()))
    return result_xs, medians, lo, hi


# ---------------------------------------------------------------------------
# Chart 1 — output-token throughput vs concurrency, one line per arm
# ---------------------------------------------------------------------------


def _concurrency_records(records: list[RunRecord], arms: list[str]) -> list[RunRecord]:
    return [
        r
        for r in records
        if r.concurrency is not None and r.arm in arms and r.sweep not in _NON_CONCURRENCY_SWEEPS
    ]


def plot_throughput_vs_concurrency(
    records: list[RunRecord],
    out_dir: Path,
    hw_label: str,
    *,
    arms: list[str] = ARM_ORDER,
    name: str = "throughput_vs_concurrency",
    title: str = "Output-token throughput vs concurrency",
) -> bool:
    usable = [r for r in _concurrency_records(records, arms) if r.output_throughput is not None]
    if not usable:
        print(
            f"[{name}] skipping '{hw_label}': need workload.concurrency + summary.output_throughput"
        )
        return False

    by_arm: dict[str, dict[float, list[float]]] = {}
    for r in usable:
        by_arm.setdefault(r.arm, {}).setdefault(float(r.concurrency), []).append(
            r.output_throughput  # type: ignore[arg-type]
        )

    fig, ax = plt.subplots(figsize=(8, 5))
    for arm in arms:
        ys_by_x = by_arm.get(arm)
        if not ys_by_x:
            continue
        xs, meds, lo, hi = _median_band(ys_by_x)
        color = _ARM_COLORS.get(arm, "gray")
        ax.plot(xs, meds, marker="o", color=color, label=_ARM_LABELS.get(arm, arm))
        if len(xs) > 1:
            ax.fill_between(xs, lo, hi, color=color, alpha=0.15)

    ax.set_xlabel("Concurrency (in-flight requests)")
    ax.set_ylabel("Output throughput (tokens / s)")
    ax.set_title(f"{title}\n{hw_label}")
    ax.legend()
    ax.grid(visible=True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    dest = out_dir / f"{name}.png"
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    print(f"[{name}] wrote {dest}")
    return True


# ---------------------------------------------------------------------------
# Charts 2 & 3 — TTFT / ITL percentiles vs concurrency
# ---------------------------------------------------------------------------


def _latency_vs_concurrency(
    records: list[RunRecord],
    *,
    prefix: str,
    y_label: str,
    title: str,
    out_path: Path,
    hw_label: str,
    arms: list[str] = ARM_ORDER,
) -> bool:
    """Shared implementation for TTFT and ITL percentile charts."""
    attr_map = {pct_key: f"{prefix}_{pct_key}" for pct_key, _, _ in _PCTILE_STYLES}
    usable = [
        r
        for r in _concurrency_records(records, arms)
        if any(getattr(r, attr_map[pct_key]) is not None for pct_key, _, _ in _PCTILE_STYLES)
    ]
    if not usable:
        print(
            f"[{prefix}-vs-concurrency] skipping '{hw_label}': "
            f"need workload.concurrency + summary.{prefix}_p*"
        )
        return False

    # by_arm[arm][pct_key][concurrency] = [values across repeats]
    by_arm: dict[str, dict[str, dict[float, list[float]]]] = {}
    for r in usable:
        arm_d = by_arm.setdefault(r.arm, {})
        for pct_key, _, _ in _PCTILE_STYLES:
            v: float | None = getattr(r, attr_map[pct_key])
            if v is not None:
                arm_d.setdefault(pct_key, {}).setdefault(float(r.concurrency), []).append(v)

    fig, ax = plt.subplots(figsize=(9, 5))
    for arm in arms:
        arm_d = by_arm.get(arm)
        if not arm_d:
            continue
        color = _ARM_COLORS.get(arm, "gray")
        base_label = _ARM_LABELS.get(arm, arm)
        for pct_key, pct_label, ls in _PCTILE_STYLES:
            ys_by_x = arm_d.get(pct_key)
            if not ys_by_x:
                continue
            xs, meds, lo, hi = _median_band(ys_by_x)
            ax.plot(
                xs,
                meds,
                marker="o",
                color=color,
                linestyle=ls,
                label=f"{base_label} {pct_label}",
            )
            if len(xs) > 1:
                ax.fill_between(xs, lo, hi, color=color, alpha=0.10)

    ax.set_xlabel("Concurrency (in-flight requests)")
    ax.set_ylabel(y_label)
    ax.set_title(f"{title}\n{hw_label}")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(visible=True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[{prefix}-vs-concurrency] wrote {out_path}")
    return True


def plot_ttft_vs_concurrency(
    records: list[RunRecord],
    out_dir: Path,
    hw_label: str,
) -> bool:
    return _latency_vs_concurrency(
        records,
        prefix="ttft",
        y_label="TTFT (s)",
        title="Time-to-first-token P50 / P95 / P99 vs concurrency",
        out_path=out_dir / "ttft_vs_concurrency.png",
        hw_label=hw_label,
    )


def plot_itl_vs_concurrency(
    records: list[RunRecord],
    out_dir: Path,
    hw_label: str,
) -> bool:
    return _latency_vs_concurrency(
        records,
        prefix="itl",
        y_label="ITL (s)",
        title="Inter-token latency P50 / P95 / P99 vs concurrency",
        out_path=out_dir / "itl_vs_concurrency.png",
        hw_label=hw_label,
    )


# ---------------------------------------------------------------------------
# Chart 4 — TTFT vs shared-prefix fraction, cache on vs off
# ---------------------------------------------------------------------------


def plot_ttft_vs_prefix_fraction(
    records: list[RunRecord],
    out_dir: Path,
    hw_label: str,
) -> bool:
    def _x_value(r: RunRecord) -> float | None:
        if r.prefix_fraction is not None:
            return r.prefix_fraction
        # Fall back to the measured hit rate as an imperfect proxy when the
        # sweep did not record the input fraction explicitly.
        if r.prefix_cache_on and r.prefix_hit_rate is not None:
            return r.prefix_hit_rate
        return None

    on_ys: dict[float, list[float]] = {}
    off_ys: dict[float, list[float]] = {}
    for r in records:
        if r.ttft_p50 is None:
            continue
        x = _x_value(r)
        if x is None:
            continue
        target = on_ys if r.prefix_cache_on else off_ys
        target.setdefault(x, []).append(r.ttft_p50)

    if not on_ys and not off_ys:
        print(
            f"[ttft-vs-prefix-fraction] skipping '{hw_label}': "
            "need workload.prefix_fraction (or workload.prefix_cache.hit_rate) "
            "+ summary.ttft_p50"
        )
        return False

    using_explicit_fraction = any(r.prefix_fraction is not None for r in records)
    x_label = (
        "Shared-prefix fraction"
        if using_explicit_fraction
        else "Prefix cache hit rate (proxy for fraction)"
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    if on_ys:
        xs, meds, lo, hi = _median_band(on_ys)
        ax.plot(xs, meds, marker="o", color="#2ca02c", label="Cache ON")
        if len(xs) > 1:
            ax.fill_between(xs, lo, hi, color="#2ca02c", alpha=0.15)
    if off_ys:
        xs, meds, lo, hi = _median_band(off_ys)
        ax.plot(xs, meds, marker="s", color="#d62728", label="Cache OFF")
        if len(xs) > 1:
            ax.fill_between(xs, lo, hi, color="#d62728", alpha=0.15)

    ax.set_xlabel(x_label)
    ax.set_ylabel("TTFT P50 (s)")
    ax.set_title(f"TTFT vs shared-prefix fraction — cache on vs off\n{hw_label}")
    ax.legend()
    ax.grid(visible=True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    dest = out_dir / "ttft_vs_prefix_fraction.png"
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    print(f"[ttft-vs-prefix-fraction] wrote {dest}")
    return True


def plot_prefill_work_vs_prefix_fraction(
    records: list[RunRecord],
    out_dir: Path,
    hw_label: str,
) -> bool:
    """Prefill tokens computed and prefill-step time per request, cache on vs off.

    The direct form of the prefix-caching claim. TTFT shows the saving only when
    prefill is large next to a step's fixed cost (the A6000 run 2 showed none),
    and open-loop throughput is set by the arrival rate. These two panels show
    the work the cache removed and what that work cost, whatever TTFT does.
    """
    panels = (
        ("prefill_tokens_per_request", "Prefill tokens computed / request"),
        ("prefill_step_seconds_per_request", "Time in prefill steps / request (s)"),
    )
    series: dict[str, tuple[dict[float, list[float]], dict[float, list[float]]]] = {}
    for attr, _ in panels:
        on_ys: dict[float, list[float]] = {}
        off_ys: dict[float, list[float]] = {}
        for r in records:
            value = getattr(r, attr)
            if value is None or r.prefix_fraction is None:
                continue
            target = on_ys if r.prefix_cache_on else off_ys
            target.setdefault(r.prefix_fraction, []).append(value)
        series[attr] = (on_ys, off_ys)
    if not any(on or off for on, off in series.values()):
        print(
            f"[prefill-work-vs-prefix-fraction] skipping '{hw_label}': "
            "need workload.shared_prefix + workload.step_stats"
        )
        return False

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (attr, label) in zip(axes, panels, strict=True):
        on_ys, off_ys = series[attr]
        for ys, marker, color, name in (
            (on_ys, "o", "#2ca02c", "Cache ON"),
            (off_ys, "s", "#d62728", "Cache OFF"),
        ):
            if not ys:
                continue
            xs, meds, lo, hi = _median_band(ys)
            ax.plot(xs, meds, marker=marker, color=color, label=name)
            if len(xs) > 1:
                ax.fill_between(xs, lo, hi, color=color, alpha=0.15)
        ax.set_xlabel("Shared-prefix fraction")
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
        ax.legend()
        ax.grid(visible=True, linestyle="--", alpha=0.4)
    fig.suptitle(f"Prefill work vs shared-prefix fraction — cache on vs off\n{hw_label}")
    fig.tight_layout()
    dest = out_dir / "prefill_work_vs_prefix_fraction.png"
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    print(f"[prefill-work-vs-prefix-fraction] wrote {dest}")
    return True


# ---------------------------------------------------------------------------
# Chart 5 — KV cache utilization, paged vs contiguous
# ---------------------------------------------------------------------------


def plot_kv_utilization(
    records: list[RunRecord],
    out_dir: Path,
    hw_label: str,
) -> bool:
    # Cache-on runs are excluded. This chart is about fragmentation, and with
    # sharing the ratio measures something else; and every cache-on file
    # written before held_slot_utilization is wrong outright (reclaimable blocks
    # counted as held). The job's prefix section is not always tagged with
    # workload.sweep, so the sweep filter alone let those runs into the band.
    kv_recs = [
        r
        for r in records
        if r.kv_utilization is not None
        and r.sweep not in _NON_CONCURRENCY_SWEEPS
        and not r.prefix_cache_on
    ]
    if not kv_recs:
        print(
            f"[kv-utilization] skipping '{hw_label}': "
            "need summary.kv_utilization or workload.kv_stats.mean_utilization"
        )
        return False

    paged_recs = [r for r in kv_recs if r.arm in ("ps-paged", "ps-continuous")]
    cont_recs = [r for r in kv_recs if r.arm == "ps-contiguous"]

    if not paged_recs and not cont_recs:
        print(
            f"[kv-utilization] skipping '{hw_label}': "
            "no ps-paged / ps-continuous or ps-contiguous records with kv_utilization"
        )
        return False

    def _series(recs: list[RunRecord]) -> dict[float, list[float]]:
        d: dict[float, list[float]] = {}
        for r in recs:
            x = float(r.max_tokens or 0)
            if x > 0 and r.kv_utilization is not None:
                d.setdefault(x, []).append(r.kv_utilization)
        return d

    fig, ax = plt.subplots(figsize=(8, 5))
    if cont_recs:
        series = _series(cont_recs)
        if series:
            xs, meds, lo, hi = _median_band(series)
            ax.plot(xs, meds, marker="o", color="#1f77b4", label="Contiguous")
            if len(xs) > 1:
                ax.fill_between(xs, lo, hi, color="#1f77b4", alpha=0.15)
    if paged_recs:
        series = _series(paged_recs)
        if series:
            xs, meds, lo, hi = _median_band(series)
            ax.plot(xs, meds, marker="s", color="#9467bd", label="Paged")
            if len(xs) > 1:
                ax.fill_between(xs, lo, hi, color="#9467bd", alpha=0.15)

    ax.set_xlabel("max_tokens per request")
    ax.set_ylabel("KV cache utilization")
    ax.set_ylim(0.0, 1.05)
    ax.set_title(f"KV cache utilization — paged vs contiguous\n{hw_label}")
    ax.legend()
    ax.grid(visible=True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    dest = out_dir / "kv_utilization.png"
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    print(f"[kv-utilization] wrote {dest}")
    return True


# ---------------------------------------------------------------------------
# Chart 6 — block-size sweep (Phase 8 B2)
# ---------------------------------------------------------------------------


def plot_vs_block_size(
    records: list[RunRecord],
    out_dir: Path,
    hw_label: str,
) -> bool:
    """Throughput and KV utilization against block size, for paged arms.

    Needs at least two distinct block sizes; a single point is not a sweep.
    """
    usable = [
        r for r in records if r.block_size is not None and r.arm in ("ps-paged", "ps-continuous")
    ]
    if len({r.block_size for r in usable}) < 2:
        print(f"[block-size] skipping '{hw_label}': need >= 2 block sizes on a paged arm")
        return False

    fig, (ax_tp, ax_kv) = plt.subplots(1, 2, figsize=(12, 5))
    for arm in ("ps-paged", "ps-continuous"):
        tp: dict[float, list[float]] = {}
        kv: dict[float, list[float]] = {}
        for r in usable:
            if r.arm != arm:
                continue
            if r.output_throughput is not None:
                tp.setdefault(float(r.block_size), []).append(r.output_throughput)
            if r.kv_utilization is not None:
                kv.setdefault(float(r.block_size), []).append(r.kv_utilization)
        color = _ARM_COLORS.get(arm, "gray")
        label = _ARM_LABELS.get(arm, arm)
        for ax, data in ((ax_tp, tp), (ax_kv, kv)):
            xs, meds, lo, hi = _median_band(data)
            if not xs:
                continue
            ax.plot(xs, meds, marker="o", color=color, label=label)
            if len(xs) > 1:
                ax.fill_between(xs, lo, hi, color=color, alpha=0.15)
    for ax, ylabel in (
        (ax_tp, "Output throughput (tokens / s)"),
        (ax_kv, "KV utilization (live / allocated)"),
    ):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Block size (tokens)")
        ax.set_ylabel(ylabel)
        ax.grid(visible=True, linestyle="--", alpha=0.4)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    fig.suptitle(f"Block-size sweep\n{hw_label}")
    fig.tight_layout()
    dest = out_dir / "block_size_sweep.png"
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    print(f"[block-size] wrote {dest}")
    return True


# ---------------------------------------------------------------------------
# Chart 7 — preemption policy comparison (Phase 8 B3)
# ---------------------------------------------------------------------------


def plot_preemption_policies(
    records: list[RunRecord],
    out_dir: Path,
    hw_label: str,
) -> bool:
    """Throughput against prompt length, one line per preemption policy.

    Prompt length is the axis because it is the variable the two costs scale
    with differently: recompute redoes the prefill, swap copies the KV across
    PCIe twice. Files without a fixed prompt length (older sweeps) fall back to
    concurrency on the x axis.

    Only runs that actually preempted are informative; the chart needs both
    policies present with a nonzero preemption count somewhere.
    """
    usable = [
        r
        for r in records
        if r.preemption_policy is not None
        and r.output_throughput is not None
        and r.arm == "ps-continuous"
        and (r.prompt_words is not None or r.concurrency is not None)
    ]
    by_prompt = any(r.prompt_words is not None for r in usable)
    if by_prompt:
        usable = [r for r in usable if r.prompt_words is not None]
    policies = {r.preemption_policy for r in usable}
    if not {"recompute", "swap"} <= policies or not any((r.preemptions or 0) > 0 for r in usable):
        print(
            f"[preemption] skipping '{hw_label}': need recompute and swap runs "
            "with at least one preemption"
        )
        return False

    fig, ax = plt.subplots(figsize=(8, 5))
    for policy, color in (("recompute", "#8c564b"), ("swap", "#17becf")):
        data: dict[float, list[float]] = {}
        for r in usable:
            if r.preemption_policy == policy:
                x = r.prompt_words if by_prompt else r.concurrency
                data.setdefault(float(x), []).append(r.output_throughput)  # type: ignore[arg-type]
        xs, meds, lo, hi = _median_band(data)
        ax.plot(xs, meds, marker="o", color=color, label=policy)
        if len(xs) > 1:
            ax.fill_between(xs, lo, hi, color=color, alpha=0.15)
    if by_prompt:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Prompt length (words; synthetic, about one token each)")
    else:
        ax.set_xlabel("Concurrency (in-flight requests)")
    ax.set_ylabel("Output throughput (tokens / s)")
    ax.set_title(f"Preemption policy: recompute vs swap\n{hw_label}")
    ax.legend()
    ax.grid(visible=True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    dest = out_dir / "preemption_policies.png"
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    print(f"[preemption] wrote {dest}")
    return True


# ---------------------------------------------------------------------------
# Charts 8 & 9 — kernel arms and the HTTP comparison, vs concurrency
# ---------------------------------------------------------------------------


def plot_kernel_arms(records: list[RunRecord], out_dir: Path, hw_label: str) -> bool:
    """Throughput and ITL for gather -> CUDA kernel -> kernel + graphs."""
    wrote = plot_throughput_vs_concurrency(
        records,
        out_dir,
        hw_label,
        arms=KERNEL_ARMS,
        name="kernel_throughput_vs_concurrency",
        title="Attention read path: throughput vs concurrency",
    )
    if wrote:
        _latency_vs_concurrency(
            records,
            prefix="itl",
            y_label="ITL (s)",
            title="Attention read path: ITL P50 / P95 / P99 vs concurrency",
            out_path=out_dir / "kernel_itl_vs_concurrency.png",
            hw_label=hw_label,
            arms=KERNEL_ARMS,
        )
    return wrote


def plot_http_comparison(records: list[RunRecord], out_dir: Path, hw_label: str) -> bool:
    """PagedServe and vLLM through the same HTTP client, same workload."""
    wrote = plot_throughput_vs_concurrency(
        records,
        out_dir,
        hw_label,
        arms=HTTP_ARMS,
        name="http_throughput_vs_concurrency",
        title="Over HTTP: PagedServe vs vLLM, throughput vs concurrency",
    )
    if wrote:
        _latency_vs_concurrency(
            records,
            prefix="ttft",
            y_label="TTFT (s)",
            title="Over HTTP: PagedServe vs vLLM, TTFT P50 / P95 / P99",
            out_path=out_dir / "http_ttft_vs_concurrency.png",
            hw_label=hw_label,
            arms=HTTP_ARMS,
        )
    return wrote


# ---------------------------------------------------------------------------
# Chart 10 — chunked prefill: the ITL tail it buys, the TTFT it costs
# ---------------------------------------------------------------------------


def plot_chunked_prefill(records: list[RunRecord], out_dir: Path, hw_label: str) -> bool:
    """ITL P99 and TTFT P99, chunking off and at each token budget.

    Both panels, because the tradeoff is the result: chunking caps per-step
    work, which bounds the ITL tail, and pays for it with prefill spread over
    more steps. Showing only the ITL side would report the benefit without the
    cost.
    """
    usable = [r for r in records if r.sweep == "chunked-prefill" and r.chunked_prefill is not None]
    on = [r for r in usable if r.chunked_prefill and r.max_num_batched_tokens is not None]
    off = [r for r in usable if not r.chunked_prefill]
    if not on or not off:
        print(f"[chunked-prefill] skipping '{hw_label}': need chunking-off and chunking-on runs")
        return False

    budgets = sorted({int(r.max_num_batched_tokens) for r in on})  # type: ignore[arg-type]
    labels = ["off", *[str(b) for b in budgets]]
    groups = [off, *[[r for r in on if r.max_num_batched_tokens == b] for b in budgets]]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, attr, ylabel in (
        (axes[0], "itl_p99", "ITL P99 (s)"),
        (axes[1], "ttft_p99", "TTFT P99 (s)"),
    ):
        meds, los, his = [], [], []
        for grp in groups:
            vals = np.asarray([getattr(r, attr) for r in grp if getattr(r, attr) is not None])
            if vals.size == 0:
                meds.append(np.nan)
                los.append(0.0)
                his.append(0.0)
                continue
            med = float(np.median(vals))
            meds.append(med)
            los.append(med - float(vals.min()))
            his.append(float(vals.max()) - med)
        xs = np.arange(len(labels))
        colors = ["#d62728", *["#2ca02c"] * len(budgets)]
        ax.bar(xs, meds, color=colors, yerr=[los, his], capsize=4)
        ax.set_xticks(xs, labels)
        ax.set_xlabel("Chunked prefill: per-step token budget")
        ax.set_ylabel(ylabel)
        ax.grid(visible=True, axis="y", linestyle="--", alpha=0.4)
    fig.suptitle(f"Chunked prefill, long prompts mixed in (median, min-max bars)\n{hw_label}")
    fig.tight_layout()
    dest = out_dir / "chunked_prefill.png"
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    print(f"[chunked-prefill] wrote {dest}")
    return True


# ---------------------------------------------------------------------------
# Chart 11 — decode-kernel microbenchmark (bench/kernel_bench.py)
# ---------------------------------------------------------------------------


def _load_microbench(results_dir: Path) -> list[dict[str, Any]]:
    out = []
    for path in sorted(results_dir.rglob("*.json")):
        try:
            raw = json.loads(path.read_text())
        except Exception:  # noqa: BLE001 - _load_records already warned about it
            continue
        if raw.get("kind") != "kernel_microbench":
            continue
        if not (raw.get("environment") or {}).get("gpu"):
            logger.warning("skipping %s: environment.gpu is absent", path)
            continue
        out.append(raw)
    return out


def plot_kernel_microbench(results_dir: Path, out_dir: Path) -> bool:
    """Microseconds per decode call and achieved bandwidth, against sequence length.

    One figure per (GPU, batch size, block size), one line per implementation.
    Every file must name its GPU, the same rule as every other chart.
    """
    files = _load_microbench(results_dir)
    if not files:
        print("[kernel-microbench] skipping: no kernel_microbench result files")
        return False
    wrote = False
    for raw in files:
        gpu = raw["environment"]["gpu"]
        rows = raw.get("rows") or []
        keys = sorted({(r["batch_size"], r["block_size"]) for r in rows})
        for batch, block in keys:
            sel = [r for r in rows if r["batch_size"] == batch and r["block_size"] == block]
            impls = sorted({r["impl"] for r in sel})
            fig, (ax_t, ax_b) = plt.subplots(1, 2, figsize=(11, 4.5))
            for impl in impls:
                pts = sorted((r["seq_len"], r) for r in sel if r["impl"] == impl)
                xs = [x for x, _ in pts]
                ax_t.plot(xs, [r["us_p50"] for _, r in pts], marker="o", label=impl)
                ax_b.plot(xs, [r["effective_gbps"] for _, r in pts], marker="o", label=impl)
            peak = raw.get("config", {}).get("peak_gbps")
            if peak:
                ax_b.axhline(peak, color="black", linestyle="--", label="stated peak")
            for ax in (ax_t, ax_b):
                ax.set_xscale("log", base=2)
                ax.set_xlabel("Context length (tokens)")
                ax.grid(visible=True, linestyle="--", alpha=0.4)
                ax.legend(fontsize=8)
            ax_t.set_ylabel("µs per decode call (P50)")
            ax_b.set_ylabel("Effective KV read bandwidth (GB/s)")
            fig.suptitle(f"Decode attention microbenchmark\n{gpu} · batch {batch} · block {block}")
            fig.tight_layout()
            sub = out_dir / _hw_safe(gpu, "kernel", "microbench")
            sub.mkdir(parents=True, exist_ok=True)
            dest = sub / f"kernel_microbench_b{batch}_bs{block}.png"
            fig.savefig(dest, dpi=150)
            plt.close(fig)
            print(f"[kernel-microbench] wrote {dest}")
            wrote = True
    return wrote


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _load_records(results_dir: Path) -> list[RunRecord]:
    # rglob, so a sweep's per-arm subdirectories are picked up too.
    paths = sorted(results_dir.rglob("*.json"))
    if not paths:
        logger.warning("no *.json files found in %s", results_dir)
    records = []
    for p in paths:
        rec = _parse_result(p)
        if rec is not None:
            records.append(rec)
    return records


def run(results_dir: Path, out_dir: Path) -> None:
    """Generate all charts from every ``*.json`` file under ``results_dir``.

    Charts are grouped by (gpu, model, dataset) so that different hardware
    contexts produce separate sets of figures.  Any chart whose required inputs
    are absent is skipped with a printed message; the others still render.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    records = _load_records(results_dir)
    if not records:
        print(f"No usable load-generator result files in {results_dir} — nothing to plot.")
        plot_kernel_microbench(results_dir, out_dir)
        return

    groups: dict[tuple[str, str, str], list[RunRecord]] = defaultdict(list)
    for r in records:
        groups[(r.gpu, r.model, r.dataset)].append(r)

    for (gpu, model, dataset), grp in groups.items():
        hw_label = _hw_title(gpu, model, dataset)
        grp_out = out_dir / _hw_safe(gpu, model, dataset)
        grp_out.mkdir(parents=True, exist_ok=True)
        print(f"\n── {hw_label} ──")
        plot_throughput_vs_concurrency(grp, grp_out, hw_label)
        plot_ttft_vs_concurrency(grp, grp_out, hw_label)
        plot_itl_vs_concurrency(grp, grp_out, hw_label)
        plot_ttft_vs_prefix_fraction(grp, grp_out, hw_label)
        plot_prefill_work_vs_prefix_fraction(grp, grp_out, hw_label)
        plot_kv_utilization(grp, grp_out, hw_label)
        plot_vs_block_size(grp, grp_out, hw_label)
        plot_preemption_policies(grp, grp_out, hw_label)
        plot_kernel_arms(grp, grp_out, hw_label)
        plot_http_comparison(grp, grp_out, hw_label)
        plot_chunked_prefill(grp, grp_out, hw_label)

    plot_kernel_microbench(results_dir, out_dir)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(
        description=(
            "Regenerate all README charts from committed result JSON files. "
            "Each chart is skipped (with a message) when its inputs are absent — "
            "a partial sweep still plots what is available."
        )
    )
    parser.add_argument(
        "--results",
        required=True,
        type=Path,
        help="Directory containing *.json result files.",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output directory for figures (created if absent).",
    )
    args = parser.parse_args(argv)

    if not args.results.is_dir():
        print(f"error: {args.results} is not a directory", file=sys.stderr)
        return 1

    run(args.results, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
