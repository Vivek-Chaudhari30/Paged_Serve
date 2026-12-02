"""Drive the PagedServe engine through the load generator's backend interface.

Phase 0 built the harness around an injected async callable specifically so the
engine could be measured by exactly the same code as the HuggingFace baseline.
This is the piece that connects them, and without it none of the three stalled
sweeps can run.

The engine is synchronous and step-based: ``step()`` schedules, runs one forward
pass, and appends one token to every sequence in the batch. The load generator
is asynchronous and per-request. Bridging them means a background loop that
calls ``step()`` and fans the new tokens out to per-request queues.

Two things this must get right, both about not corrupting the measurement:

**Tokens are delivered as they are produced.** Each ``step()`` pushes that
step's token to each live request immediately. Buffering a request's output
until it finishes would report a TTFT equal to its E2E and erase the metric.

**The engine runs on a worker thread.** ``step()`` is a blocking call that holds
the GIL through a full forward pass. Running it on the event loop would stall
the load generator's arrival schedule, and the generator would then be measuring
itself rather than the server — the dispatch-lag warning exists to catch exactly
that, and this is the way to avoid triggering it.

This is also a rehearsal for Phase 6: the server's engine loop has the same
shape, minus the HTTP.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import statistics
import time
from collections.abc import AsyncIterator
from typing import Any

from bench.loadgen import PromptRequest

logger = logging.getLogger(__name__)

__all__ = ["PagedServeBackend", "StaticEngineBackend"]

_DONE = object()


def _step_summary(
    seconds: list[float], prefill_tokens: list[int], num_requests: int
) -> dict[str, Any] | None:
    """What the engine spent on prefill, measured per step rather than inferred.

    A prefix cache's saving is prefill work not done. TTFT shows it only when
    that work is large next to the fixed cost of a step, and throughput under
    open-loop arrivals not at all (it is set by the arrival rate). These are the
    direct quantities: tokens the engine actually prefilled, and the wall time
    of the steps that carried them, cache on against cache off.
    """
    if not seconds:
        return None
    with_prefill = [t for t, n in zip(seconds, prefill_tokens, strict=True) if n > 0]
    decode_only = [t for t, n in zip(seconds, prefill_tokens, strict=True) if n == 0]
    total_prefill = sum(prefill_tokens)
    return {
        "steps": len(seconds),
        "prefill_steps": len(with_prefill),
        "prefill_tokens_computed": total_prefill,
        "prefill_step_seconds": sum(with_prefill),
        "prefill_step_p50": statistics.median(with_prefill) if with_prefill else None,
        "decode_only_step_p50": statistics.median(decode_only) if decode_only else None,
        # Per request issued, warmup included: the step log covers every request
        # the engine served, not just the ones the latency summary keeps.
        "prefill_tokens_per_request": total_prefill / num_requests if num_requests else None,
        "prefill_step_seconds_per_request": (
            sum(with_prefill) / num_requests if num_requests else None
        ),
        "method": (
            "wall time around engine.step() on the driver; a step that samples ends "
            "in the sampled-token host sync, so its time includes its GPU work"
        ),
    }


def _kv_summary(samples: list[float], method: str) -> dict[str, Any] | None:
    """Reduce per-step utilization samples to what a result file records."""
    if not samples:
        return None
    return {
        "mean_utilization": sum(samples) / len(samples),
        "peak_utilization": max(samples),
        "samples": len(samples),
        "method": method,
    }


class PagedServeBackend:
    """An async ``BackendFn`` over ``LLMEngine``."""

    def __init__(
        self, engine: Any, *, idle_sleep: float = 0.0005, ignore_eos: bool = False
    ) -> None:
        """
        Args:
            engine: A started or unstarted ``LLMEngine``.
            idle_sleep: How long the loop naps when the engine has no work.
                Without it an idle loop spins a core and starves the event loop
                of the very arrivals it is waiting for.
            ignore_eos: Generate exactly ``max_tokens`` per request, never
                stopping on a stop token. Equal work on every arm, whatever
                each implementation's numerics make it sample.
        """
        self.engine = engine
        self.ignore_eos = ignore_eos
        self.idle_sleep = idle_sleep
        self._queues: dict[int, asyncio.Queue] = {}
        self._delivered: dict[int, int] = {}
        self._loop_task: asyncio.Task | None = None
        self._started = False
        self.steps = 0
        self.batch_sizes: list[int] = []
        self._kv_samples: list[float] = []
        self._step_seconds: list[float] = []
        self._step_prefill_tokens: list[int] = []
        self._num_requests = 0

    def step_stats(self) -> dict[str, Any] | None:
        """Prefill tokens computed and prefill-step time; see ``_step_summary``."""
        return _step_summary(self._step_seconds, self._step_prefill_tokens, self._num_requests)

    def kv_stats(self) -> dict[str, Any] | None:
        """Live KV slots over the slots of the blocks held, per step.

        This is the bookkeeping ratio the paged allocator exists to raise, taken
        from the block manager after each step rather than estimated. Each
        physical slot counts once, so a prefix shared by many requests is live
        once, and a cached block nobody references is neither held nor live.

        The method string changed with that fix. Files carrying the old one,
        ``live_tokens / (used_blocks * block_size)``, are wrong whenever the
        prefix cache was on: reclaimable blocks inflated the denominator and
        shared tokens the numerator.
        """
        return _kv_summary(self._kv_samples, "held_slot_utilization (each slot once)")

    def _sample_kv(self) -> None:
        # O(running sequences) of integer adds after a step that already cost a
        # full forward pass; it runs on the event loop, not inside step().
        # scheduler.running still holds sequences that finished this step: they
        # keep their blocks until the next schedule() retires them, so they are
        # holders and must be counted.
        manager = self.engine.block_manager
        if manager is None:
            return
        util = manager.held_slot_utilization(
            {s.seq_id: s.num_computed_tokens for s in self.engine.scheduler.running}
        )
        if util is not None:
            self._kv_samples.append(util)

    async def __call__(self, request: PromptRequest) -> AsyncIterator[str]:
        if request.prompt_token_ids is None:
            raise ValueError(
                "the pagedserve backend needs pre-tokenized prompts; call "
                "bench.loadgen.tokenize_prompts before the run so tokenization "
                "stays off the measured path"
            )
        self._ensure_started()
        queue: asyncio.Queue = asyncio.Queue()
        sequence = self.engine.add_request(
            list(request.prompt_token_ids),
            request.max_tokens,
            # None is the checkpoint's EOS set; () is no stop token at all.
            stop_token_ids=() if self.ignore_eos else None,
        )
        self._queues[sequence.seq_id] = queue
        self._delivered[sequence.seq_id] = 0
        self._num_requests += 1

        try:
            while True:
                item = await queue.get()
                if item is _DONE:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            self._queues.pop(sequence.seq_id, None)
            self._delivered.pop(sequence.seq_id, None)

    def _ensure_started(self) -> None:
        if not self._started:
            self.engine.start()
            self._started = True
        if self._loop_task is None or self._loop_task.done():
            self._loop_task = asyncio.create_task(self._run())

    async def aclose(self) -> None:
        if self._loop_task is not None and not self._loop_task.done():
            self._loop_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._loop_task
        self._loop_task = None

    async def _run(self) -> None:
        """Step the engine forever, fanning tokens out as they appear."""
        while True:
            if not self.engine.scheduler.has_work:
                await asyncio.sleep(self.idle_sleep)
                continue
            try:
                started = time.perf_counter()
                output = await asyncio.to_thread(self.engine.step)
                elapsed = time.perf_counter() - started
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - delivered to callers as data
                logger.exception("engine step failed")
                self._fail_all(exc)
                return

            self.steps += 1
            self.batch_sizes.append(output.batch_size)
            # Two clock reads and two appends per step, on the driver rather
            # than inside step(). A decode row is one batched token, so the rest
            # is prefill -- and for a cache hit only the uncached suffix, since
            # allocation marks the reused tokens computed.
            self._step_seconds.append(elapsed)
            self._step_prefill_tokens.append(output.num_batched_tokens - len(output.decodes))
            self._sample_kv()
            self._deliver(output.scheduled)
            self._close_finished(output.scheduled)

    def _deliver(self, scheduled) -> None:
        """Push each sequence's newly generated tokens to its consumer."""
        for sequence in scheduled:
            queue = self._queues.get(sequence.seq_id)
            if queue is None:
                continue
            already = self._delivered.get(sequence.seq_id, 0)
            for token in sequence.output_token_ids[already:]:
                queue.put_nowait(str(token))
            self._delivered[sequence.seq_id] = len(sequence.output_token_ids)

    def _close_finished(self, scheduled) -> None:
        from pagedserve.sequence import SequenceStatus

        for sequence in scheduled:
            if sequence.status is SequenceStatus.FINISHED:
                queue = self._queues.get(sequence.seq_id)
                if queue is not None:
                    queue.put_nowait(_DONE)

    def _fail_all(self, exc: BaseException) -> None:
        for queue in self._queues.values():
            queue.put_nowait(exc)


class StaticEngineBackend:
    """The static-batching arm, over the same engine.

    Three arms have to be measurable through one harness for the ablations in
    Phase 8 to isolate anything:

    ==========================  ====================  =========================
    Arm                         Backend               What it isolates
    ==========================  ====================  =========================
    contiguous + static         ``--no-paging``       the naive floor
    paged + static              ``--static-batching`` paging alone
    paged + continuous          (default)             iteration-level scheduling
    ==========================  ====================  =========================

    Comparing the first two isolates paging with batching held fixed; comparing
    the last two isolates scheduling with paging held fixed. A single flag that
    changed both at once would produce a number nobody could attribute.

    Batching here means a request waits for the batch to fill, then for the
    batch's *longest* member to finish. That queueing is head-of-line blocking,
    it is exactly what continuous batching removes, and it belongs in the TTFT
    this backend reports.
    """

    def __init__(
        self,
        engine: Any,
        *,
        max_batch_size: int,
        batch_timeout: float = 0.05,
        ignore_eos: bool = False,
    ):
        max_num_seqs = getattr(getattr(engine, "config", None), "cache", None)
        max_num_seqs = getattr(max_num_seqs, "max_num_seqs", None)
        if isinstance(max_num_seqs, int) and max_batch_size > max_num_seqs:
            # generate() refuses a batch over the engine's cap, so every batch
            # of this run would fail and the result file would record nothing
            # but failures: what the A6000 run 2 did at concurrency 64. A
            # misconfigured arm should stop here, before it writes a file.
            raise ValueError(
                f"static batches of {max_batch_size} exceed the engine's "
                f"max_num_seqs ({max_num_seqs}); raise --max-num-seqs"
            )
        self.engine = engine
        self.ignore_eos = ignore_eos
        self.max_batch_size = max_batch_size
        self.batch_timeout = batch_timeout
        self._incoming: asyncio.Queue = asyncio.Queue()
        self._task: asyncio.Task | None = None
        self.steps = 0
        self.batch_sizes: list[int] = []
        self._kv_samples: list[float] = []

    def kv_stats(self) -> dict[str, Any] | None:
        """Per-step allocated-versus-live ratio, from the engine's own accounting.

        The contiguous backend's denominator is the whole lockstep reservation
        and the paged backend's is the blocks held; that difference is the
        Phase 2 result, not an inconsistency.
        """
        return _kv_summary(self._kv_samples, "attention backend memory_stats() per step")

    async def __call__(self, request: PromptRequest) -> AsyncIterator[str]:
        if request.prompt_token_ids is None:
            raise ValueError("the static engine backend needs pre-tokenized prompts")
        # Refused here, alone. Inside the batch, generate() would reject the
        # whole batch for one oversized member and fail every request in it.
        self.engine.check_fits(len(request.prompt_token_ids), request.max_tokens)
        self._ensure_started()
        queue: asyncio.Queue = asyncio.Queue()
        await self._incoming.put((request, queue))
        while True:
            item = await queue.get()
            if item is _DONE:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    def _ensure_started(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run())

    async def aclose(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        self._task = None

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            first = await self._incoming.get()
            batch = [first]
            deadline = loop.time() + self.batch_timeout
            while len(batch) < self.max_batch_size:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self._incoming.get(), remaining))
                except TimeoutError:
                    break
            await self._run_batch(batch, loop)

    async def _run_batch(self, batch, loop: asyncio.AbstractEventLoop) -> None:
        self.batch_sizes.append(len(batch))
        requests = [r for r, _ in batch]
        queues = [q for _, q in batch]

        def on_step(tokens: list[int | None]) -> None:
            # Runs on the worker thread; hand each token to the event loop as it
            # is produced rather than after the batch completes.
            for queue, token in zip(queues, tokens, strict=True):
                if token is not None:
                    loop.call_soon_threadsafe(queue.put_nowait, str(token))

        try:
            result = await asyncio.to_thread(
                self.engine.generate,
                [list(r.prompt_token_ids) for r in requests],
                max(r.max_tokens for r in requests),
                eos_token_ids=() if self.ignore_eos else None,
                on_step=on_step,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - delivered as data
            logger.exception("static batch failed")
            for queue in queues:
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            return
        finally:
            self.steps += 1
        stats = getattr(result, "step_stats", None) or []
        self._kv_samples.extend(u for u in (st.utilization for st in stats) if u is not None)
        for queue in queues:
            loop.call_soon_threadsafe(queue.put_nowait, _DONE)
