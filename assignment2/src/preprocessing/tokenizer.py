import logging
from abc import ABC, abstractmethod

import nltk
from nltk.tokenize import word_tokenize, TweetTokenizer

from config import default_config, TokenizerConfig
from src.utils.io import Corpus

logger = logging.getLogger(__name__)


# ── NLTK resource bootstrap ──────────────────────────────────────────────────
# Called once at module import time.
# quiet=True suppresses NLTK's noisy download banner.
# BAD: putting this inside __init__ or tokenize() — runs on every instantiation
# GOOD: module level — runs once when the module is first imported

def _ensure_nltk_resources() -> None:
    """
    Download required NLTK data if not already present.
    Silent if already downloaded — safe to call every run.
    """
    resources = [
        ("tokenizers/punkt","punkt"),
        ("tokenizers/punkt_tab","punkt_tab"),
    ]
    for resource_path, resource_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            logger.info(f"Downloading NLTK resource: {resource_name}")
            nltk.download(resource_name, quiet=True)

_ensure_nltk_resources()


# ── Abstract base ────────────────────────────────────────────────────────────

class TokenizerBase(ABC):
    """
    Contract that every tokenizer must fulfill.
    """

    @abstractmethod
    def tokenize(self, text: str) -> list[str]:
        """
        Split a clean string into tokens.

        Args:
            text: cleaned string from TextCleaner

        Returns:
            list of token strings
        """
        ...

    def tokenize_corpus(self, corpus: dict[int, str]) -> dict[int, list[str]]:
        """
        Convenience method — applies tokenize() across a corpus directly.

        Use for:
        - Unit testing this step in isolation
        - Quick experiments in a notebook
        - Using the tokenizer standalone without a full pipeline

        In production, prefer PreprocessingPipeline.run() which handles
        all steps, short-circuiting, logging, and PipelineResult.

        BAD — using this in main.py as primary processing:
            tokens = tokenizer.tokenize_corpus(corpus)   ← bypasses pipeline
            tokens = remover.remove_corpus(tokens)       ← manual chaining
            tokens = normalizer.normalize_corpus(tokens) ← error-prone

        GOOD:
            result = pipeline.run(corpus)                ← single call
        """
        corpus = {doc_id: self.tokenize(doc_text) for doc_id, doc_text in corpus.items()}

        total_tokens = sum(len(t) for t in corpus.values())
        logger.info(
            f"Tokenized {len(corpus)} documents | "
            f"total tokens: {total_tokens} | "
            f"avg per doc: {total_tokens // max(len(corpus), 1)}"
        )
        return corpus


# ── Concrete strategies ──────────────────────────────────────────────────────

class NLTKTokenizer(TokenizerBase):
    """
    Uses NLTK's word_tokenize — the standard for academic IR.

    word_tokenize uses the Punkt sentence tokenizer under the hood,
    then splits tokens within sentences. Handles:
    - Contractions:  "isn't" → ["is", "n't"]
    - Punctuation:   separated as own tokens (your cleaner removed them already)
    - Abbreviations: "U.S." kept as one token

    min_length: drops tokens shorter than N characters AFTER tokenization.
    Your config has min_token_length=2 — drops single chars like "a", "s"
    that slip through contraction splitting.
    """

    def __init__(self, cfg: TokenizerConfig = default_config.preprocessing.tokenizer_cfg):
        self._min_length = cfg.min_token_length

    def tokenize(self, text: str) -> list[str]:
        if not text.strip():
            return []

        tokens = word_tokenize(text)
        tokens = [t for t in tokens if len(t) >= self._min_length]
        return tokens


class WhitespaceTokenizer(TokenizerBase):
    """
    Naive whitespace split.
    Useful as a baseline to compare against NLTKTokenizer.
    Also useful for already-tokenized datasets (one token per space).

    BAD to use in production — only here for comparison/testing.
    """

    def __init__(self, cfg: TokenizerConfig = default_config.preprocessing.tokenizer_cfg):
        self._min_length = cfg.min_token_length

    def tokenize(self, text: str) -> list[str]:
        if not text.strip():
            return []

        tokens = text.split()
        tokens = [t for t in tokens if len(t) >= self._min_length]
        return tokens


class TweetNLTKTokenizer(TokenizerBase):
    """
    NLTK's TweetTokenizer — handles informal text, social media style.
    Preserves hashtags, handles elongated words ("cooool" → "cool").
    Include this if your dataset has informal/social text.

    strip_handles: removes @mentions
    reduce_len:    "cooool" → "cool" (max 3 repeated chars)
    """

    def __init__(self, cfg: TokenizerConfig = default_config.preprocessing.tokenizer_cfg):
        self._min_length = cfg.min_token_length
        self._tokenizer = TweetTokenizer(
            strip_handles=True,
            reduce_len=True,
        )

    def tokenize(self, text: str) -> list[str]:
        if not text.strip():
            return []

        tokens = self._tokenizer.tokenize(text)
        tokens = [t for t in tokens if len(t) >= self._min_length]
        return tokens


# ── Factory ───────────────────────────────────────────────────────────────────

# Registry maps config string → class
_TOKENIZER_REGISTRY: dict[str, type[TokenizerBase]] = {
    "nltk":       NLTKTokenizer,
    "whitespace": WhitespaceTokenizer,
    "tweet":      TweetNLTKTokenizer,
}


def get_tokenizer(strategy: str = "nltk", cfg: TokenizerConfig = default_config.preprocessing.tokenizer_cfg) -> TokenizerBase:
    """
    Factory function — returns the right tokenizer for the given strategy name.

    Usage:
        tokenizer = get_tokenizer("nltk")
        tokens = tokenizer.tokenize(clean_text)
    """
    if strategy not in _TOKENIZER_REGISTRY:
        available = list(_TOKENIZER_REGISTRY.keys())
        raise ValueError(
            f"Unknown tokenizer strategy: '{strategy}'. "
            f"Available: {available}"
        )

    tokenizer_class = _TOKENIZER_REGISTRY[strategy]
    logger.info(f"Tokenizer selected: {tokenizer_class.__name__}")
    return tokenizer_class(cfg)