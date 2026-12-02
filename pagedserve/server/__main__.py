"""Run the server: ``python -m pagedserve.server --model <id>``.

Kept separate from ``api.py`` so the app can be constructed in a test without
starting a process, and so the CLI's argument surface is visible in one place.
"""

from __future__ import annotations

import argparse
import logging

__all__ = ["main"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve a model over an OpenAI-compatible API.")
    parser.add_argument("--model", required=True, help="Model id or local path.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument(
        "--num-blocks",
        type=int,
        default=None,
        help="Size the KV cache explicitly. Required off CUDA, and worth setting "
        "on CUDA too until the profiler accounts for activation memory.",
    )
    parser.add_argument("--enable-prefix-caching", action="store_true")
    parser.add_argument(
        "--no-paging",
        action="store_true",
        help="Use the Phase 1 contiguous cache. The ablation arm; it cannot do "
        "continuous batching, so it serves one request at a time.",
    )
    parser.add_argument(
        "--attn-backend",
        default=None,
        choices=("contiguous", "gather", "cuda"),
        help="Attention backend. Defaults to 'cuda' when the compiled extension "
        "and a CUDA device are present, else 'gather'. 'cuda' falls back to "
        "'gather' with a warning when unavailable.",
    )
    parser.add_argument(
        "--static-batching",
        action="store_true",
        help="Admit a new batch only once the previous one drains (ablation arm).",
    )
    parser.add_argument(
        "--enable-chunked-prefill",
        action="store_true",
        help="Split long prompts into --max-num-batched-tokens chunks, decodes first.",
    )
    parser.add_argument(
        "--enable-cuda-graphs",
        action="store_true",
        help="Replay pure-decode steps from captured CUDA graphs (cuda backend only).",
    )
    parser.add_argument(
        "--paged-attention-kernel",
        default="v2",
        choices=("v1", "v2"),
        help="Decode kernel for the cuda backend. v1 is the kept control.",
    )
    parser.add_argument("--preemption-policy", default="recompute", choices=("recompute", "swap"))
    parser.add_argument("--swap-space-blocks", type=int, default=512)
    args = parser.parse_args(argv)
    if args.no_paging and args.attn_backend not in (None, "contiguous"):
        parser.error("--no-paging conflicts with --attn-backend " + args.attn_backend)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    import uvicorn
    from transformers import AutoTokenizer

    from pagedserve.config import CacheConfig, SchedulerConfig
    from pagedserve.engine import LLMEngine, default_attn_backend
    from pagedserve.model.loader import resolve_model_path
    from pagedserve.server.api import create_app

    path = resolve_model_path(args.model)
    tokenizer = AutoTokenizer.from_pretrained(str(path))
    engine = LLMEngine.from_pretrained(
        args.model,
        device=args.device,
        dtype=args.dtype,
        cache=CacheConfig(
            max_seq_len=args.max_seq_len,
            max_num_seqs=args.max_num_seqs,
            block_size=args.block_size,
            num_blocks_override=args.num_blocks,
            enable_prefix_caching=args.enable_prefix_caching,
            swap_space_blocks=args.swap_space_blocks,
        ),
        scheduler=SchedulerConfig(
            max_num_batched_tokens=args.max_num_batched_tokens,
            max_num_seqs=args.max_num_seqs,
            preemption_policy=args.preemption_policy,
            enable_chunked_prefill=args.enable_chunked_prefill,
            static_batching=args.static_batching,
        ),
        attn_backend="contiguous"
        if args.no_paging
        else (args.attn_backend or default_attn_backend(args.device)),
        enable_cuda_graphs=args.enable_cuda_graphs,
        paged_attention_kernel=args.paged_attention_kernel,
    )
    # What actually runs, after any fallback, in the log the http section keeps
    # next to its results.
    logging.getLogger(__name__).info("engine config: %s", engine.config_dict())
    app = create_app(engine, tokenizer, model_name=args.model)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
