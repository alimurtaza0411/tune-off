"""WikiText-2 dataset checks (marker ``data``): token counts, vocabulary, chunks, floor."""

from __future__ import annotations

import math

import pytest

from mvt.core.config import load_task_config
from mvt.tasks import get_task
from mvt.tasks.wikitext2 import make_chunks, to_stream

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def built():
    task = get_task("wikitext2", load_task_config("wikitext2"))
    return task, task.build(1.0), task.build(0.25)


def test_token_counts_match_the_published_ones(built):
    """Merity et al. (2017): 2,088,628 / 217,646 / 245,569 tokens with one <eos> per line."""
    _, full, _ = built
    assert full.stats["n_tokens_train"] == 2_088_628
    assert full.stats["n_tokens_val"] == 217_646
    assert full.stats["n_tokens_test"] == 245_569


def test_vocab_and_floor(built):
    _, full, _ = built
    assert full.spec.vocab_size == 33_279  # 33,278 word types (incl. <unk>, <eos>) + <pad>
    assert full.spec.floor == pytest.approx(-math.log(33_279))
    assert full.spec.head == "lm" and full.spec.causal and full.spec.max_len == 256


def test_chunk_counts(built):
    _, full, quarter = built
    assert full.stats["n_train_pool"] == len(full.train) == 8_126  # 2,088,628 // 257
    assert len(full.val) == 846 and len(full.test) == 955
    assert len(quarter.train) == 2_032  # round(0.25 * 8,126)
    # Only the last incomplete 257-token window of each split is dropped.
    for split in ("train", "val", "test"):
        assert 0 <= full.stats[f"n_dropped_tail_{split}"] < 257


def test_chunks_are_shifted_windows(built):
    _, full, _ = built
    for split in (full.train, full.val, full.test):
        for e in split:
            assert len(e.input_ids) == len(e.targets) == 256
            assert e.input_ids[1:] == e.targets[:-1]
    assert full.train[0].input_ids[0] == 2  # the file opens with a blank line -> <eos> (id 2)


def test_stream_and_chunking_toy_example():
    assert to_stream(["", " a b \n", "c\n"]) == ["<eos>", "a", "b", "<eos>", "c", "<eos>"]
    chunks, dropped = make_chunks(list(range(10)), seq_len=3)  # windows of 4: [0-3], [4-7]
    assert [(c.input_ids, c.targets) for c in chunks] == [
        ([0, 1, 2], [1, 2, 3]),
        ([4, 5, 6], [5, 6, 7]),
    ]
    assert dropped == 2
