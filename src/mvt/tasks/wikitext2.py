"""WikiText-2 word-level language modelling (README: "Data").

Source: ``Salesforce/wikitext``, config ``wikitext-2-v1`` (word level; rare words are already
replaced by ``<unk>``), pinned to a commit of its main branch, which holds Parquet files.

Processing (the standard one, as in PyTorch's ``word_language_model`` example): every line,
blank lines included, becomes its whitespace tokens followed by ``<eos>``, and the lines of a
split are concatenated into one token stream. This gives exactly 2,088,628 (train),
217,646 (validation) and 245,569 (test) tokens, as published.

Vocabulary: the 33,278 training word types (including the dataset's own ``<unk>`` and
``<eos>``) plus ``<pad>``, so 33,279 ids. ``<unk>`` is id 1 and ``<eos>`` is id 2. Validation
and test contain no word outside the training vocabulary.

Chunks: contiguous, non-overlapping windows of ``max_len + 1`` = 257 tokens, giving 256 inputs
and their 256 next-token targets. Each split's last, incomplete window is dropped (fewer than
257 tokens; counted in ``stats``). Fractions select whole chunks.

Metric: the ``lm`` default. Score = −mean NLL (nats per token); raw metric = perplexity.
"""

from __future__ import annotations

from mvt.core.registry import register_task
from mvt.core.types import LMChunk, TaskData
from mvt.data.vocab import UNK_ID, Vocab
from mvt.tasks.base import BaseTask

EOS = "<eos>"
SPLITS = ("train", "val", "test")


def to_stream(lines: list[str]) -> list[str]:
    """One token stream: each line's tokens, then ``<eos>`` (blank lines give just ``<eos>``)."""
    return [tok for line in lines for tok in (*line.split(), EOS)]


def make_chunks(ids: list[int], seq_len: int) -> tuple[list[LMChunk], int]:
    """Cut a stream into non-overlapping windows of ``seq_len + 1`` tokens.

    Returns ``(chunks, n_dropped)``: ``n_dropped`` tokens at the end don't fill a window.
    """
    width = seq_len + 1
    n = len(ids) // width
    chunks = [
        LMChunk(
            input_ids=ids[i * width : (i + 1) * width - 1],
            targets=ids[i * width + 1 : (i + 1) * width],
        )
        for i in range(n)
    ]
    return chunks, len(ids) - n * width


@register_task("wikitext2")
class WikiText2(BaseTask):
    PROCESSING_VERSION = 1

    def _load_raw(self) -> dict[str, list[str]]:
        """Return the token stream of each split."""
        from datasets import load_dataset  # optional dependency: import inside

        d = self.config.dataset
        if d is None or d.revision is None:
            raise ValueError(
                "wikitext2: dataset.revision must be pinned in configs/tasks/wikitext2.yaml"
            )
        ds = load_dataset(d.id, d.config, revision=d.revision)
        hf_split = {"train": "train", "val": "validation", "test": "test"}
        return {s: to_stream(ds[hf_split[s]]["text"]) for s in SPLITS}

    def build(self, fraction: float) -> TaskData:
        c = self.config
        streams = self._load_raw()

        # Vocabulary from the FULL training stream (never from the subset, never from val/test).
        vocab = Vocab.build([streams["train"]], min_freq=c.min_freq, extra_specials=(EOS,))

        chunks: dict[str, list[LMChunk]] = {}
        stats: dict[str, int | float] = {}
        for split in SPLITS:
            ids = vocab.encode(streams[split])
            chunks[split], n_dropped = make_chunks(ids, c.max_len)
            stats[f"n_tokens_{split}"] = len(ids)
            stats[f"n_dropped_tail_{split}"] = n_dropped
            stats[f"unk_rate_{split}"] = sum(i == UNK_ID for i in ids) / max(len(ids), 1)

        spec = self.make_spec(vocab_size=len(vocab))
        return self.finalize(spec, chunks["train"], chunks["val"], chunks["test"], fraction, stats)
