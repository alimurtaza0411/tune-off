"""CoNLL-2003 dataset checks (marker ``data``): splits, vocabulary, truncation, tags, metric."""

from __future__ import annotations

from collections import Counter

import pytest

from mvt.core.config import load_task_config
from mvt.tasks import get_task
from mvt.tasks.conll2003 import TAG_NAMES

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def built():
    task = get_task("conll2003", load_task_config("conll2003"))
    return task, task.build(1.0), task.build(0.25)


def entity_counts(examples) -> dict[str, int]:
    return dict(
        Counter(TAG_NAMES[t][2:] for e in examples for t in e.labels if TAG_NAMES[t][0] == "B")
    )


def test_split_sizes(built):
    _, full, quarter = built
    assert full.stats["n_train_pool"] == 14041  # official train
    assert len(full.train) == 14041
    assert len(full.val) == 3250  # official validation
    assert len(full.test) == 3453  # official test
    assert len(quarter.train) == 3510  # round(0.25 * 14,041)


def test_vocab_and_truncation(built):
    _, full, _ = built
    assert full.spec.vocab_size == 23625
    for split in ("train", "val", "test"):
        assert full.stats[f"n_truncated_{split}"] == 0
    assert full.stats["n_train_tokens"] == 203621


def test_entity_counts_match_the_shared_task_paper(built):
    """Tjong Kim Sang & De Meulder (2003), Table 2: entities per type and split."""
    _, full, _ = built
    assert entity_counts(full.train) == {"LOC": 7140, "MISC": 3438, "ORG": 6321, "PER": 6600}
    assert entity_counts(full.val) == {"LOC": 1837, "MISC": 922, "ORG": 1341, "PER": 1842}
    assert entity_counts(full.test) == {"LOC": 1668, "MISC": 702, "ORG": 1661, "PER": 1617}


def test_tags_are_valid_iob2(built):
    """An I-X tag only ever continues a B-X or I-X of the same type."""
    _, full, _ = built
    for split in (full.train, full.val, full.test):
        for e in split:
            assert len(e.labels) == len(e.input_ids)
            prev = "O"
            for t in e.labels:
                tag = TAG_NAMES[t]
                if tag.startswith("I-"):
                    assert prev != "O" and prev[2:] == tag[2:]
                prev = tag
    assert full.spec.num_labels == len(TAG_NAMES) == 9
    assert full.spec.label_names == TAG_NAMES and full.spec.floor == 0.0


def test_metric_is_entity_level(built):
    task, full, _ = built
    refs = [e.labels for e in full.val]
    assert task.compute_metric(refs, refs) == (1.0, 1.0)
    assert task.compute_metric([[0] * len(r) for r in refs], refs) == (0.0, 0.0)  # all "O"


def test_metric_toy_example():
    """One sentence, two gold entities; one found exactly, one with the wrong span."""
    task = get_task("conll2003", load_task_config("conll2003"))
    o, b_per, i_per, b_loc = (TAG_NAMES.index(t) for t in ("O", "B-PER", "I-PER", "B-LOC"))
    gold = [[b_per, i_per, o, b_loc]]
    pred = [[b_per, o, o, b_loc]]  # PER span cut short -> wrong; LOC right
    score, raw = task.compute_metric(pred, gold)
    assert score == raw == pytest.approx(0.5)  # precision 1/2, recall 1/2
