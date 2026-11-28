"""CUDA graph decode runner: bucket selection and padded inputs on CPU, replay on GPU."""

from __future__ import annotations

import pytest
import torch

from pagedserve.memory.block_manager import BlockManager
from pagedserve.sequence import Sequence
from pagedserve.worker.cuda_graph import build_decode_inputs, default_batch_sizes


def test_default_buckets():
    assert default_batch_sizes(1) == [1]
    assert default_batch_sizes(6) == [1, 2, 4, 6]
    assert default_batch_sizes(32) == [1, 2, 4, 8, 16, 24, 32]
    assert default_batch_sizes(20) == [1, 2, 4, 8, 16, 20]


def _decoding(manager: BlockManager, seq_id: int, prompt_len: int) -> Sequence:
    sequence = Sequence(seq_id=seq_id, prompt_token_ids=list(range(prompt_len)), max_tokens=8)
    manager.allocate(seq_id, prompt_len + 1)
    sequence.num_computed_tokens = prompt_len
    sequence.append_token(100 + seq_id)
    return sequence


def test_build_decode_inputs_pads_into_the_trash_block():
    manager = BlockManager(16, 4, watermark=0.0)
    a = _decoding(manager, 0, 5)
    b = _decoding(manager, 1, 2)
    host = build_decode_inputs([a, b], manager, bucket=4, max_blocks=3)
    trash = manager.trash_block_id
    assert host["input_ids"].tolist() == [[a.all_token_ids[5], b.all_token_ids[2], 0, 0]]
    assert host["positions"].tolist() == [[5, 2, 0, 0]]
    assert host["seq_lens"].tolist() == [6, 3, 1, 1]
    assert host["seq_lens"].dtype == torch.int32
    assert host["slot_mapping"].tolist()[:2] == [
        manager.slots(0, 5, 1)[0],
        manager.slots(1, 2, 1)[0],
    ]
    assert host["slot_mapping"].tolist()[2:] == [trash * 4] * 2
    table_a = list(manager.block_table(0))
    assert host["block_tables"][0, : len(table_a)].tolist() == table_a
    assert host["block_tables"][2:].eq(trash).all()


def test_build_decode_inputs_rejects_overflow():
    manager = BlockManager(16, 4, watermark=0.0)
    seqs = [_decoding(manager, i, 3) for i in range(3)]
    with pytest.raises(ValueError):
        build_decode_inputs(seqs, manager, bucket=2, max_blocks=4)


def _runner_with_fake_graphs(max_seq_len: int, block_size: int):
    from pagedserve.worker.cuda_graph import DecodeGraphRunner

    runner = DecodeGraphRunner(
        model=None,
        backend=None,
        max_batch_size=4,
        max_seq_len=max_seq_len,
        block_size=block_size,
        device=torch.device("cpu"),
    )
    # Stand-ins for captured graphs: can_run only asks whether any exist.
    runner._graphs = {b: (None, None) for b in runner.batch_sizes}
    return runner


def test_can_run_sends_a_too_wide_table_to_the_eager_path():
    """An unexpected shape costs one eager step, never an exception for the whole batch.

    The A6000 shakedown: a sequence past max_seq_len reached build_decode_inputs,
    which raised, and every request in flight failed with it.
    """
    manager = BlockManager(64, 4, watermark=0.0)
    runner = _runner_with_fake_graphs(max_seq_len=12, block_size=4)  # 3 blocks
    fits = _decoding(manager, 0, 5)  # 6 tokens -> 2 blocks
    assert runner.can_run([fits], manager)
    too_wide = _decoding(manager, 1, 14)  # 15 tokens -> 4 blocks
    assert not runner.can_run([fits, too_wide], manager)


def test_can_run_rejects_prefills_and_oversized_batches():
    manager = BlockManager(64, 4, watermark=0.0)
    runner = _runner_with_fake_graphs(max_seq_len=64, block_size=4)
    decodes = [_decoding(manager, i, 3) for i in range(5)]
    assert runner.can_run(decodes[:4], manager)
    assert not runner.can_run(decodes, manager)  # 5 > largest bucket
    prefill = Sequence(seq_id=99, prompt_token_ids=[1, 2, 3], max_tokens=4)
    manager.allocate(99, 3)
    assert not runner.can_run([prefill], manager)
