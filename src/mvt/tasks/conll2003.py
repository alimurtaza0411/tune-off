"""CoNLL-2003 English named-entity recognition (README: "Data").

Splits: the official train (14,041 sentences), validation (3,250) and test (3,453) sets.

Source: ``eriktks/conll2003`` on the Hugging Face Hub, pinned to the commit of its
auto-converted Parquet branch (``refs/convert/parquet``). The repository's main branch holds
only a loading script, which ``datasets`` >= 4 no longer runs.

Text is already tokenised. Tokens are kept exactly as given (case matters for names). Tags are
the 9 IOB2 NER tags in ``TAG_NAMES``; POS and chunk tags are ignored. The longest sentence
has 124 tokens, below ``max_len`` (128): no truncation.

Metric: entity-level micro F1 from ``seqeval`` in its default (conlleval-compatible) mode.
"""

from __future__ import annotations

import logging

from mvt.core.registry import register_task
from mvt.core.types import TagExample, TaskData
from mvt.data.vocab import Vocab
from mvt.tasks.base import BaseTask

log = logging.getLogger(__name__)

#: Tag id -> IOB2 tag, in the dataset's ClassLabel order. ``build`` checks the dataset matches.
#: ``compute_metric`` uses this constant, never state set in ``build``: on a data-cache hit,
#: ``build`` is not called.
TAG_NAMES = ("O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC")

Rows = list[tuple[list[str], list[int]]]


@register_task("conll2003")
class CoNLL2003(BaseTask):
    PROCESSING_VERSION = 1

    def _load_raw(self) -> tuple[Rows, Rows, Rows]:
        """Return (train, validation, test) as (tokens, tag ids) rows."""
        from datasets import load_dataset  # optional dependency: import inside

        d = self.config.dataset
        if d is None or d.revision is None:
            raise ValueError(
                "conll2003: dataset.revision must be pinned in configs/tasks/conll2003.yaml"
            )
        ds = load_dataset(d.id, d.config, revision=d.revision)

        names = tuple(ds["train"].features["ner_tags"].feature.names)
        if names != TAG_NAMES:
            raise ValueError(f"conll2003: unexpected NER tag set {names}, expected {TAG_NAMES}")

        def rows(split: str) -> Rows:
            out = [
                (list(toks), [int(t) for t in tags])
                for toks, tags in zip(ds[split]["tokens"], ds[split]["ner_tags"])
            ]
            for toks, tags in out:
                if len(toks) != len(tags):
                    raise ValueError(f"conll2003: token/tag length mismatch in '{split}'")
                if not toks:
                    raise ValueError(f"conll2003: empty sentence in '{split}'")
            return out

        return rows("train"), rows("validation"), rows("test")

    def build(self, fraction: float) -> TaskData:
        c = self.config
        if c.num_labels != len(TAG_NAMES):
            raise ValueError(f"conll2003: num_labels must be {len(TAG_NAMES)}")
        raw_pool, raw_val, raw_test = self._load_raw()

        # Vocabulary from the FULL training pool (never from the subset, never from val/test).
        vocab = Vocab.build((toks for toks, _ in raw_pool), min_freq=c.min_freq)

        n_truncated = {"train": 0, "val": 0, "test": 0}
        n_unk = {"val": 0, "test": 0}
        n_tok = {"val": 0, "test": 0}

        def encode(split: str, rows: Rows) -> list[TagExample]:
            out = []
            for toks, tags in rows:
                ids, cut = self.truncate(vocab.encode(toks), c.max_len)
                n_truncated[split] += cut
                if split in n_unk:
                    n_unk[split] += sum(i == 1 for i in ids)
                    n_tok[split] += len(ids)
                out.append(TagExample(input_ids=ids, labels=tags[: len(ids)]))
            return out

        train_pool = encode("train", raw_pool)
        val, test = encode("val", raw_val), encode("test", raw_test)
        if n_truncated["val"] or n_truncated["test"]:
            raise ValueError(f"conll2003: val/test sentences were truncated: {n_truncated}")
        if n_truncated["train"]:
            log.warning("conll2003: %d training sentences truncated", n_truncated["train"])

        spec = self.make_spec(vocab_size=len(vocab), label_names=TAG_NAMES)
        stats: dict[str, int | float] = {f"n_truncated_{k}": v for k, v in n_truncated.items()}
        stats.update({f"unk_rate_{k}": n_unk[k] / max(n_tok[k], 1) for k in n_unk})
        return self.finalize(spec, train_pool, val, test, fraction, stats)

    def compute_metric(
        self, predictions: list[list[int]], references: list[list[int]]
    ) -> tuple[float, float]:
        """Entity-level micro F1 (``seqeval``, conlleval-compatible). Returns ``(f1, f1)``.

        Inputs are tag ids per real (unpadded) token, as produced by the trainer.
        """
        from seqeval.metrics import f1_score  # optional dependency: import inside

        y_true = [[TAG_NAMES[t] for t in sent] for sent in references]
        y_pred = [[TAG_NAMES[t] for t in sent] for sent in predictions]
        # zero_division=0: early in training a model may predict no entities at all.
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        return f1, f1
