"""Tests for driving the engine through the load generator's backend interface.

Uses a tiny random-init Llama on CPU. The weights are nonsense, so nothing here
says anything about output quality — what is being tested is that the engine can
be measured at all, and measured honestly.
"""

from __future__ import annotations

import asyncio
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from bench.loadgen import (  # noqa: E402
    PromptRequest,
    run_closed_loop,
    run_open_loop,
    tokenize_prompts,
)
from bench.pagedserve_backend import PagedServeBackend, StaticEngineBackend  # noqa: E402
from pagedserve.config import CacheConfig, SchedulerConfig  # noqa: E402
from pagedserve.engine import LLMEngine  # noqa: E402


class FakeTokenizer:
    """Whitespace tokenizer, so the suite needs no network and no vocab file."""

    def __call__(self, text: str):
        ids = [4 + (abs(hash(word)) % 8) for word in text.split()]
        return type("Encoded", (), {"input_ids": ids})()


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    from transformers import LlamaConfig, LlamaForCausalLM

    path = tmp_path_factory.mktemp("tiny-llama")
    config = LlamaConfig(
        vocab_size=16,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        eos_token_id=2,
        pad_token_id=0,
    )
    torch.manual_seed(0)
    LlamaForCausalLM(config).eval().save_pretrained(path)
    return str(path)


def build_engine(model_path: str, backend: str = "gather", **kwargs) -> LLMEngine:
    return LLMEngine.from_pretrained(
        model_path,
        device="cpu",
        dtype="float32",
        cache=CacheConfig(max_seq_len=128, max_num_seqs=8, block_size=8, num_blocks_override=64),
        scheduler=SchedulerConfig(max_num_batched_tokens=512, max_num_seqs=8, **kwargs),
        attn_backend=backend,
        debug_invariants=True,
    )


def prompts(n: int, max_tokens: int = 4) -> list[PromptRequest]:
    raw = [
        PromptRequest(prompt=f"alpha beta gamma {i}", max_tokens=max_tokens, request_id=f"r{i}")
        for i in range(n)
    ]
    return tokenize_prompts(raw, FakeTokenizer())


class TestTokenizePrompts:
    def test_fills_ids_and_count_together(self):
        [request] = tokenize_prompts(
            [PromptRequest(prompt="alpha beta gamma", max_tokens=4)], FakeTokenizer()
        )
        assert request.prompt_token_ids is not None
        assert request.prompt_tokens == len(request.prompt_token_ids) == 3

    def test_leaves_the_original_untouched(self):
        original = PromptRequest(prompt="alpha", max_tokens=4)
        tokenize_prompts([original], FakeTokenizer())
        assert original.prompt_token_ids is None


class TestPagedServeBackend:
    def test_drives_requests_to_completion(self, tiny_model):
        backend = PagedServeBackend(build_engine(tiny_model))
        records = asyncio.run(run_closed_loop(backend, prompts(4), concurrency=4))
        asyncio.run(backend.aclose())
        assert len(records) == 4
        assert all(r.succeeded for r in records)
        assert all(0 < r.output_tokens <= 4 for r in records)

    def test_refuses_untokenized_prompts(self, tiny_model):
        """Tokenizing inside the backend would charge the engine for work the
        HuggingFace baseline is not charged for."""
        backend = PagedServeBackend(build_engine(tiny_model))
        raw = [PromptRequest(prompt="alpha beta", max_tokens=4)]
        records = asyncio.run(run_closed_loop(backend, raw, concurrency=1))
        asyncio.run(backend.aclose())
        assert records[0].error is not None
        assert "pre-tokenized" in records[0].error

    def test_streams_tokens_rather_than_buffering(self, tiny_model):
        """Buffering until completion would report TTFT equal to E2E."""
        backend = PagedServeBackend(build_engine(tiny_model))
        records = asyncio.run(run_closed_loop(backend, prompts(1, max_tokens=6), concurrency=1))
        asyncio.run(backend.aclose())
        record = records[0]
        if record.output_tokens < 2:
            pytest.skip("random weights stopped immediately")
        assert len(set(record.tokens)) == len(record.tokens)
        assert record.ttft < record.e2e

    def test_matches_the_engine_driven_directly(self, tiny_model):
        """The harness must not change what the engine produces."""
        requests = prompts(3, max_tokens=5)
        expected = [
            s.output_token_ids
            for s in build_engine(tiny_model).generate_continuous(
                [list(r.prompt_token_ids) for r in requests], max_tokens=5
            )
        ]
        backend = PagedServeBackend(build_engine(tiny_model))

        async def drive():
            out = []
            for request in requests:
                out.append([int(t) async for t in backend(request)])
            return out

        got = asyncio.run(drive())
        asyncio.run(backend.aclose())
        assert got == expected

    def test_open_loop_arrivals_work_through_the_engine(self, tiny_model):
        backend = PagedServeBackend(build_engine(tiny_model))
        records, lag = asyncio.run(
            run_open_loop(backend, prompts(6), rate=50.0, rng=random.Random(0))
        )
        asyncio.run(backend.aclose())
        assert len(records) == 6
        assert all(r.succeeded for r in records)
        assert lag.mean >= 0.0

    def test_reports_scheduler_activity(self, tiny_model):
        backend = PagedServeBackend(build_engine(tiny_model))
        asyncio.run(run_closed_loop(backend, prompts(4), concurrency=4))
        asyncio.run(backend.aclose())
        assert backend.steps > 0
        assert backend.batch_sizes

    def test_reports_kv_utilization_from_the_block_manager(self, tiny_model):
        """The KV-utilization chart needs a measured ratio in every result file."""
        backend = PagedServeBackend(build_engine(tiny_model))
        asyncio.run(run_closed_loop(backend, prompts(4), concurrency=4))
        asyncio.run(backend.aclose())
        stats = backend.kv_stats()
        assert stats is not None
        assert stats["samples"] > 0
        assert 0.0 < stats["mean_utilization"] <= stats["peak_utilization"] <= 1.0

    def test_a_cache_with_no_hits_does_not_change_kv_utilization(self, tiny_model):
        """The A6000 run 2 symptom, end to end.

        Prompts that share no first block cannot hit, so turning the cache on
        changes nothing the engine does -- only which list a released block
        lands on. Run 2 read a fraction of the cache-off utilization here,
        because reclaimable blocks were counted as held.
        """
        # 20 tokens fill two 8-token blocks, so each request seals blocks that
        # are then released into the LRU pool rather than the free list.
        requests = [
            PromptRequest(
                prompt=f"p{i}",
                max_tokens=4,
                prompt_tokens=20,
                prompt_token_ids=tuple([4 + i] + [4 + (j % 12) for j in range(19)]),
            )
            for i in range(4)
        ]

        def measure(enable_prefix_caching: bool) -> dict:
            engine = LLMEngine.from_pretrained(
                tiny_model,
                device="cpu",
                dtype="float32",
                cache=CacheConfig(
                    max_seq_len=128,
                    max_num_seqs=8,
                    block_size=8,
                    num_blocks_override=64,
                    enable_prefix_caching=enable_prefix_caching,
                ),
                scheduler=SchedulerConfig(max_num_batched_tokens=512, max_num_seqs=8),
                attn_backend="gather",
                debug_invariants=True,
            )
            backend = PagedServeBackend(engine)
            # One at a time: each request's blocks are released before the next.
            asyncio.run(run_closed_loop(backend, requests, concurrency=1))
            asyncio.run(backend.aclose())
            if enable_prefix_caching:
                cache = engine.prefix_cache_stats()
                assert cache is not None and cache["hits"] == 0
                assert engine.block_manager.prefix_cache.num_reclaimable > 0
            stats = backend.kv_stats()
            assert stats is not None
            return stats

        off, on = measure(False), measure(True)
        assert on["samples"] == off["samples"]
        assert on["mean_utilization"] == pytest.approx(off["mean_utilization"])
        assert on["peak_utilization"] == pytest.approx(off["peak_utilization"])


class TestStaticEngineBackend:
    def test_batches_and_completes(self, tiny_model):
        backend = StaticEngineBackend(build_engine(tiny_model), max_batch_size=4)
        records = asyncio.run(run_closed_loop(backend, prompts(4), concurrency=4))
        asyncio.run(backend.aclose())
        assert len(records) == 4
        assert all(r.succeeded for r in records)
        assert max(backend.batch_sizes) > 1

    def test_works_with_the_contiguous_ablation_arm(self, tiny_model):
        """--no-paging must be measurable, not just configurable.

        The contiguous backend cannot do continuous batching at all -- its
        layout assumes lockstep -- so the static arm is what makes the Phase 1
        cache benchmarkable through the same harness.
        """
        engine = build_engine(tiny_model, backend="contiguous")
        assert not engine.is_paged
        backend = StaticEngineBackend(engine, max_batch_size=4)
        records = asyncio.run(run_closed_loop(backend, prompts(4), concurrency=4))
        asyncio.run(backend.aclose())
        assert all(r.succeeded for r in records)

    @pytest.mark.parametrize("attn", ["gather", "contiguous"])
    def test_reports_kv_utilization(self, tiny_model, attn):
        backend = StaticEngineBackend(build_engine(tiny_model, backend=attn), max_batch_size=4)
        asyncio.run(run_closed_loop(backend, prompts(4), concurrency=4))
        asyncio.run(backend.aclose())
        stats = backend.kv_stats()
        assert stats is not None
        assert 0.0 < stats["mean_utilization"] <= 1.0

    def test_streams_per_step(self, tiny_model):
        backend = StaticEngineBackend(build_engine(tiny_model), max_batch_size=2)
        records = asyncio.run(run_closed_loop(backend, prompts(2, max_tokens=6), concurrency=2))
        asyncio.run(backend.aclose())
        for record in records:
            if record.output_tokens >= 2:
                assert record.ttft < record.e2e

    def test_paged_and_contiguous_agree_under_static_batching(self, tiny_model):
        """Paging is a memory change, not a semantic one."""
        requests = prompts(3, max_tokens=5)
        ids = [list(r.prompt_token_ids) for r in requests]
        paged = build_engine(tiny_model, backend="gather").generate(ids, max_tokens=5)
        dense = build_engine(tiny_model, backend="contiguous").generate(ids, max_tokens=5)
        assert paged.token_ids == dense.token_ids


class TestOnStepCallback:
    def test_reports_one_token_per_sequence_per_step(self, tiny_model):
        engine = build_engine(tiny_model)
        seen: list[list[int | None]] = []
        engine.generate([[4, 5, 6], [4, 5]], max_tokens=4, on_step=seen.append)
        assert seen
        assert all(len(step) == 2 for step in seen)

    def test_finished_sequences_report_none(self, tiny_model):
        """A sequence that stopped must not appear to keep producing tokens."""
        engine = build_engine(tiny_model)
        seen: list[list[int | None]] = []
        out = engine.generate(
            [[4, 5, 6], [4, 5]], max_tokens=6, eos_token_ids=(), on_step=seen.append
        )
        for index, tokens in enumerate(out.token_ids):
            emitted = sum(1 for step in seen if step[index] is not None)
            # Every emitted token is accounted for; the callback never invents
            # tokens for a sequence that has already retired.
            assert emitted <= len(tokens)


def _oversized(max_tokens: int = 4) -> PromptRequest:
    """A request that cannot fit the test engines' max_seq_len of 128."""
    [request] = tokenize_prompts(
        [PromptRequest(prompt=" ".join(["w"] * 130), max_tokens=max_tokens, request_id="big")],
        FakeTokenizer(),
    )
    return request


class TestOversizedRequestsFailAlone:
    """One request that cannot fit must fail by itself, on every arm.

    The A6000 shakedown lost 4 x concurrency requests per static run (one long
    prompt took its whole batch down) and every request of the CUDA-graph runs
    (an admitted long prompt crashed a shared step).
    """

    @pytest.mark.parametrize("attn", ["gather", "contiguous"])
    def test_static_batch_survives_one_oversized_member(self, tiny_model, attn):
        backend = StaticEngineBackend(build_engine(tiny_model, backend=attn), max_batch_size=4)
        workload = [*prompts(3), _oversized()]
        records = asyncio.run(run_closed_loop(backend, workload, concurrency=4))
        asyncio.run(backend.aclose())
        failed = [r for r in records if not r.succeeded]
        assert len(failed) == 1 and "exceeds" in (failed[0].error or "")
        assert sum(r.succeeded for r in records) == 3

    def test_continuous_run_survives_one_oversized_request(self, tiny_model):
        backend = PagedServeBackend(build_engine(tiny_model))
        workload = [*prompts(3), _oversized(), *prompts(2)]
        records = asyncio.run(run_closed_loop(backend, workload, concurrency=3))
        asyncio.run(backend.aclose())
        assert sum(not r.succeeded for r in records) == 1
        assert sum(r.succeeded for r in records) == 5

    def test_add_request_refuses_before_touching_the_scheduler(self, tiny_model):
        engine = build_engine(tiny_model)
        engine.start()
        with pytest.raises(ValueError, match="exceeds"):
            engine.add_request(list(range(4, 4 + 126)), max_tokens=4)
        with pytest.raises(ValueError, match="at least one token"):
            engine.add_request([], max_tokens=4)
        assert engine.scheduler.num_unfinished == 0


class TestRunConfiguration:
    """What the A6000 run 2 got wrong about its own configuration."""

    def test_a_static_arm_wider_than_the_engine_cap_refuses_to_start(self, tiny_model):
        """Run 2's c64 static arms failed every request in every batch.

        generate() refuses a batch over max_num_seqs, so a static arm with a
        wider batch can produce nothing but failures; it must stop before it
        writes a result file.
        """
        engine = build_engine(tiny_model)  # max_num_seqs=8
        with pytest.raises(ValueError, match="max-num-seqs"):
            StaticEngineBackend(engine, max_batch_size=16)
        StaticEngineBackend(engine, max_batch_size=8)

    @pytest.mark.parametrize("static", [False, True])
    def test_ignore_eos_generates_exactly_max_tokens(self, tiny_model, static):
        engine = build_engine(tiny_model)
        backend = (
            StaticEngineBackend(engine, max_batch_size=4, ignore_eos=True)
            if static
            else PagedServeBackend(engine, ignore_eos=True)
        )
        records = asyncio.run(run_closed_loop(backend, prompts(4, max_tokens=7), concurrency=4))
        asyncio.run(backend.aclose())
        assert [r.output_tokens for r in records] == [7, 7, 7, 7]


class TestStepStats:
    """The prefix experiment's direct evidence: prefill the engine actually did."""

    def run(self, tiny_model, *, enable_prefix_caching: bool):
        # Two full 8-token blocks of shared prefix, then a private suffix, so a
        # hit saves exactly the prefix and never hits the allocator's hold-back.
        shared = [4 + (j % 12) for j in range(16)]
        requests = [
            PromptRequest(
                prompt=f"p{i}",
                max_tokens=3,
                prompt_tokens=21,
                prompt_token_ids=tuple(shared + [4 + i, 5, 6, 7, 8]),
            )
            for i in range(4)
        ]
        engine = LLMEngine.from_pretrained(
            tiny_model,
            device="cpu",
            dtype="float32",
            cache=CacheConfig(
                max_seq_len=128,
                max_num_seqs=8,
                block_size=8,
                num_blocks_override=64,
                enable_prefix_caching=enable_prefix_caching,
            ),
            scheduler=SchedulerConfig(max_num_batched_tokens=512, max_num_seqs=8),
            attn_backend="gather",
            debug_invariants=True,
        )
        backend = PagedServeBackend(engine)
        # Staggered: reuse is only ever from an earlier request's sealed blocks.
        asyncio.run(run_closed_loop(backend, requests, concurrency=1))
        asyncio.run(backend.aclose())
        return backend.step_stats(), engine.prefix_cache_stats()

    def test_prefill_saved_equals_what_the_cache_says_it_saved(self, tiny_model):
        off, _ = self.run(tiny_model, enable_prefix_caching=False)
        on, cache = self.run(tiny_model, enable_prefix_caching=True)
        assert off["prefill_tokens_computed"] == 4 * 21
        assert cache["tokens_saved"] == 3 * 16  # every request after the first
        assert (
            off["prefill_tokens_computed"] - on["prefill_tokens_computed"] == cache["tokens_saved"]
        )
        assert on["prefill_tokens_per_request"] == pytest.approx(on["prefill_tokens_computed"] / 4)
        assert on["prefill_steps"] == off["prefill_steps"] == 4
        assert on["prefill_step_seconds"] > 0 and on["decode_only_step_p50"] is not None
