"""
preprocessing/stopwords.py

Responsibility: remove stopword tokens from a token list.
Input:  list[str]  (from Tokenizer)
Output: list[str]  (filtered, passed to Normalizer)

Design:
- StopwordRemover is a simple, focused class — pure SRP
- Stopword list is injected, not hardcoded — Dependency Inversion Principle
- Filter logic is a pure function — no state mutation
- Extends easily: custom stopwords addable without touching core logic
"""

import logging
from pathlib import Path

from config import default_config, StopWordConfig
from abc import ABC, abstractmethod
from src.utils.io import load_stopwords, Corpus

logger = logging.getLogger(__name__)


# ── Interface ───────────────────────────────────────────────────────────────────

class StopWordRemoverBase(ABC):
    """An interface for all the StopWordRemover classes which is going to be used in pipeline."""

    @abstractmethod
    def remove_stopword(self, tokens: list['str']) -> list['str']:
        """
        Filter stopwords from a single token list.

        Args:
            tokens: list of tokens from Tokenizer

        Returns:
            filtered list with stopwords removed
        """
        ...

    def remove_corpus_stopword(self, corpus: dict[int, list[str]]) -> dict[int, list[str]]:
        """
        Convenience method — applies remove_stopword() across a corpus directly.

        Use for:
        - Unit testing this step in isolation
        - Quick experiments in a notebook
        - Using the tokenizer standalone without a full pipeline

        In production, prefer PreprocessingPipeline.run() which handles
        all steps, short-circuiting, logging, and PipelineResult.

        BAD — using this in main.py as primary processing:
            cleaned_text = cleaner.clean_corpus(corpus)   ← bypasses pipeline
            tokens = tokenizer.tokenize_corpus(corpus)   ← bypasses pipeline
            tokens = remover.remove_corpus(tokens)       ← manual chaining
            tokens = normalizer.normalize_corpus(tokens) ← error-prone

        GOOD:
            result = pipeline.run(corpus)                ← single call
        """
        total_before = sum(len(t) for t in corpus.values())
        corpus = {doc_id: self.remove_stopword(tokens_list) for doc_id, tokens_list in corpus.items()}
        total_after  = sum(len(t) for t in corpus.values())

        logger.info(
            f"Stopword removal complete | "
            f"total tokens: {total_before} → {total_after} "
            f"({total_before - total_after} removed)"
        )
        return corpus



class ManualStopwordRemover(StopWordRemoverBase):
    """
    Filters stopword tokens from a token list.

    Dependency Inversion in action:
        StopwordRemover doesn't know WHERE stopwords come from.
        It receives a frozenset — could be from a file, a database,
        hardcoded in a test. The class doesn't care.

    GOOD:
        remover = StopwordRemover(stopwords)   # inject the dependency
    BAD:
        class StopwordRemover:
            def __init__(self):
                self._stopwords = load_stopwords("stopwords.txt")  # hardcoded source
                # untestable, unswappable, violates DIP
    """

    def __init__(
        self,
        stopwords: frozenset[str],
        cfg: StopWordConfig = default_config.preprocessing.stopword_cfg,
    ):
        self._stopwords = stopwords
        self._cfg = cfg
        logger.info(f"StopwordRemover ready | {len(self._stopwords)} stopwords loaded")

    # ── public interface ─────────────────────────────────────────────

    def remove_stopword(self, tokens: list[str]) -> list[str]:
        """
        Filter stopwords from a single token list.

        Args:
            tokens: list of tokens from Tokenizer

        Returns:
            filtered list with stopwords removed
        """
        if not self._cfg.remove_stopwords:
            logger.debug("Stopword removal disabled in config — skipping")
            return tokens

        before = len(tokens)
        filtered = [t for t in tokens if t.lower() not in self._stopwords]
        removed = before - len(filtered)

        logger.debug(f"Removed {removed} stopwords | {before} → {len(filtered)} tokens")
        return filtered


# ── Factory ───────────────────────────────────────────────────────────────────

# Registry maps config string → class
_STOPWORD_REMOVER_REGISTRY: dict[str, type[StopWordRemoverBase]] = {
    "manual": ManualStopwordRemover,
}

def get_stopword_remover(
    strategy: str = "manual",
    stopword_path: Path = default_config.paths.stopwords_file,
    cfg: StopWordConfig = default_config.preprocessing.stopword_cfg,
) -> StopWordRemoverBase:
    """
    Factory function — returns the right stopword remover for the given strategy name.

    Usage:
        stopword_remover = get_stopword_remover("manual")
        filtered_list = stopword_remover.remove_stopword(tokens_list)
        OR
        stopword_remover.remove_corpus_stopword(corpus)
    """
    if strategy not in _STOPWORD_REMOVER_REGISTRY:
        available = list(_STOPWORD_REMOVER_REGISTRY.keys())
        raise ValueError(
            f"Unknown cleaner strategy: '{strategy}'. "
            f"Available: {available}"
        )
    remover_class = _STOPWORD_REMOVER_REGISTRY[strategy]
    logger.info(f"Stopword remover selected: {remover_class.__name__}")

    stopwords = load_stopwords(stopword_path)

    return remover_class(stopwords=stopwords, cfg=cfg)