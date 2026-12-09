"""SST-2 binary sentiment classification (README: "Data").

Splits:
  * train pool = 90% of the official GLUE train set (67,349 phrases -> 60,614);
  * validation = the other 10% (6,735), drawn once with ``holdout_seed``;
  * test       = the official validation set (872 sentences). The official test set has no
                 labels, so it is never used.

Text is already lower-cased and tokenised in the GLUE release, so a whitespace split gives the
word-level tokens. The longest sentence has 52 tokens, below ``max_len`` (64): no truncation.
"""

from __future__ import annotations

import logging

from mvt.core.registry import register_task
from mvt.core.types import ClsExample, TaskData
from mvt.data.subsample import holdout_split
from mvt.data.vocab import Vocab
from mvt.tasks.base import BaseTask

log = logging.getLogger(__name__)

LABEL_NAMES = ("negative", "positive")


def tokenize(sentence: str) -> list[str]:
    """GLUE SST-2 is pre-tokenised and lower-cased: split on whitespace."""
    return sentence.split()


@register_task("sst2")
class SST2(BaseTask):
    PROCESSING_VERSION = 1

    def _load_raw(self) -> tuple[list[tuple[list[str], int]], list[tuple[list[str], int]]]:
        """Return (official train, official validation) as (tokens, label) rows."""
        from datasets import load_dataset  # optional dependency: import inside

        d = self.config.dataset
        if d is None or d.revision is None:
            raise ValueError("sst2: dataset.revision must be pinned in configs/tasks/sst2.yaml")
        ds = load_dataset(d.id, d.config, revision=d.revision)

        def rows(split: str) -> list[tuple[list[str], int]]:
            out = [(tokenize(s), int(y)) for s, y in zip(ds[split]["sentence"], ds[split]["label"])]
            if any(y not in (0, 1) for _, y in out):
                raise ValueError(f"sst2: unexpected label in split '{split}'")
            return out

        return rows("train"), rows("validation")

    def build(self, fraction: float) -> TaskData:
        c = self.config
        if c.holdout_fraction is None or c.holdout_seed is None:
            raise ValueError("sst2: holdout_fraction and holdout_seed must be set")
        official_train, official_val = self._load_raw()

        # Train pool / validation: a fixed 90/10 split of the official train set.
        raw_pool, raw_val = holdout_split(official_train, c.holdout_fraction, c.holdout_seed)
        raw_test = official_val

        # Vocabulary from the FULL training pool (never from the subset, never from val/test).
        vocab = Vocab.build((toks for toks, _ in raw_pool), min_freq=c.min_freq)

        n_truncated = {"train": 0, "val": 0, "test": 0}
        n_unk = {"val": 0, "test": 0}
        n_tok = {"val": 0, "test": 0}

        def encode(split: str, rows: list[tuple[list[str], int]]) -> list[ClsExample]:
            out = []
            for toks, label in rows:
                ids, cut = self.truncate(vocab.encode(toks), c.max_len)
                n_truncated[split] += cut
                if split in n_unk:
                    n_unk[split] += sum(i == 1 for i in ids)
                    n_tok[split] += len(ids)
                out.append(ClsExample(input_ids=ids, label=label))
            return out

        train_pool = encode("train", raw_pool)
        val, test = encode("val", raw_val), encode("test", raw_test)
        if n_truncated["val"] or n_truncated["test"]:
            raise ValueError(f"sst2: val/test examples were truncated: {n_truncated}")
        if n_truncated["train"]:
            log.warning("sst2: %d training examples truncated", n_truncated["train"])
        # Empty phrases would give an all-padding row; GLUE has none, so fail loudly if seen.
        if any(not e.input_ids for e in (*train_pool, *val, *test)):
            raise ValueError("sst2: empty example found")

        spec = self.make_spec(vocab_size=len(vocab), label_names=LABEL_NAMES)
        stats: dict[str, int | float] = {f"n_truncated_{k}": v for k, v in n_truncated.items()}
        stats.update({f"unk_rate_{k}": n_unk[k] / max(n_tok[k], 1) for k in n_unk})
        return self.finalize(spec, train_pool, val, test, fraction, stats)
