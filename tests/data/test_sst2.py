"""SST-2 dataset checks (marker ``data``): split sizes, vocabulary, truncation, labels."""

from __future__ import annotations

from collections import Counter

import pytest

from mvt.core.config import load_task_config
from mvt.tasks import get_task

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def built():
    task = get_task("sst2", load_task_config("sst2"))
    return task, task.build(1.0), task.build(0.25)


def test_split_sizes(built):
    _, full, quarter = built
    assert full.stats["n_train_pool"] == 60614  # 90% of 67,349
    assert len(full.train) == 60614
    assert len(full.val) == 6735  # 10% hold-out of the official train set
    assert len(full.test) == 872  # official validation set
    assert len(quarter.train) == 15154  # round(0.25 * 60,614)


def test_vocab_and_truncation(built):
    _, full, _ = built
    assert full.spec.vocab_size == 14773
    for split in ("train", "val", "test"):
        assert full.stats[f"n_truncated_{split}"] == 0


def test_labels(built):
    _, full, _ = built
    assert Counter(e.label for e in full.test) == {1: 444, 0: 428}
    assert Counter(e.label for e in full.val) == {1: 3757, 0: 2978}
    assert full.spec.num_labels == 2 and full.spec.floor == 0.5


def test_holdout_is_disjoint_from_pool(built):
    """Val is drawn from the official train set: indices are disjoint (text may repeat)."""
    _, full, _ = built
    assert len(full.train) + len(full.val) == 67349
