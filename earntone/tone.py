"""Sentence-level sentiment with the RoBERTa model fine-tuned in finsent-lora, aggregated per release.

The model was trained on Financial PhraseBank news sentences (88 macro-F1 in domain); export it
from https://github.com/Alexden28/finsent-lora with `python -m finsent export <dir>`.
Tone of a release = mean over its narrative sentences of P(positive) - P(negative), in [-1, 1].
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from .text import exhibit_flags, narrative_sentences

LEAD = 5  # sentences: the headline and opening paragraph, where companies put their message
REPEATS = 3  # earlier exhibits of the same company in which a sentence must already appear to be dropped


class SentenceScorer:
    def __init__(self, model_dir: str, batch_size: int = 128):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        labels = self.model.config.id2label
        self.neg = next(i for i, l in labels.items() if l.lower().startswith("neg"))
        self.pos = next(i for i, l in labels.items() if l.lower().startswith("pos"))
        self.bs = batch_size

    def __call__(self, sentences: list[str]) -> np.ndarray:
        """P(positive) - P(negative) for each sentence."""
        out = []
        with self.torch.no_grad():
            for i in range(0, len(sentences), self.bs):
                enc = self.tok(sentences[i:i + self.bs], padding=True, truncation=True, max_length=128,
                               return_tensors="pt").to(self.device)
                with self.torch.autocast(self.device, dtype=self.torch.bfloat16, enabled=self.device == "cuda"):
                    p = self.torch.softmax(self.model(**enc).logits.float(), -1)
                out.append((p[:, self.pos] - p[:, self.neg]).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)


def release_tone(scores: np.ndarray) -> dict:
    """Aggregate sentence scores (in document order) into release-level measures."""
    if len(scores) == 0:
        return {"n_sentences": 0, "tone": np.nan, "tone_lead": np.nan, "share_negative": np.nan}
    return {"n_sentences": len(scores), "tone": float(scores.mean()),
            "tone_lead": float(scores[:LEAD].mean()), "share_negative": float((scores < -0.5).mean())}


def score_releases(releases: pd.DataFrame, read_text, scorer) -> pd.DataFrame:
    """`releases` has accession, ticker and accepted columns; `read_text(accession)` returns the text.

    A sentence that already appeared word for word in REPEATS of the company's earlier exhibits is
    boilerplate ("About Apple", standard segment descriptions) and is not scored. Only earlier exhibits
    count, so a release's tone never depends on what the company wrote later.
    """
    sents, flags, seen = {}, {}, {}
    for r in releases.sort_values(["ticker", "accepted"]).itertuples():
        text = read_text(r.accession) or ""
        counts = seen.setdefault(r.ticker, Counter())
        kept = narrative_sentences(text)
        sents[r.accession] = [x for x in kept if counts[x] < REPEATS]
        counts.update(set(kept))
        flags[r.accession] = exhibit_flags(text)
    order = list(releases["accession"])
    scores = scorer([x for a in order for x in sents[a]])
    rows, k = [], 0
    for a in order:
        n = len(sents[a])
        rows.append({"accession": a, **release_tone(scores[k:k + n]), **flags[a]})
        k += n
    return pd.DataFrame(rows)
