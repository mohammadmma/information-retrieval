"""
preprocessing/normalizer.py

Responsibility: reduce tokens to their base/root form.
Input:  list[str]  (from StopwordRemover)
Output: list[str]  (normalized tokens, passed to pipeline output)

Design:
- NormalizerBase: abstract contract          (LSP, ISP)
- StemmingNormalizer: Porter stemmer         (concrete strategy)
- LemmatizationNormalizer: WordNet lemmatizer (concrete strategy)
- get_normalizer(): factory with registry    (OCP, DIP)
- Strategy Pattern: pipeline never references concrete classes
"""

import logging
from abc import ABC, abstractmethod

import nltk
from nltk.stem import PorterStemmer, SnowballStemmer
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

from config import default_config, NormalizerConfig

logger = logging.getLogger(__name__)


# ── NLTK bootstrap ────────────────────────────────────────────────────────────

def _ensure_nltk_resources() -> None:
    resources = [
        ("corpora/wordnet",        "wordnet"),
        ("corpora/omw-1.4",        "omw-1.4"),
        ("taggers/averaged_perceptron_tagger",     "averaged_perceptron_tagger"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ]
    for resource_path, resource_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            logger.info(f"Downloading NLTK resource: {resource_name}")
            nltk.download(resource_name, quiet=True)

_ensure_nltk_resources()


# ── Abstract base ─────────────────────────────────────────────────────────────

class NormalizerBase(ABC):
    """
    Contract every normalizer must fulfill.

    Only ONE abstract method: normalize_token().
    normalize() and normalize_corpus() are inherited for free —
    subclasses only define HOW to normalize one token.

    This is the Template Method pattern again:
    - Base class owns the algorithm structure (loop, logging, filtering)
    - Subclass owns the single step (stem or lemmatize)
    """

    @abstractmethod
    def normalize_token(self, token: str) -> str:
        """
        Normalize a single token to its base form.

        Args:
            token: a single clean, lowercased token

        Returns:
            normalized token string
        """
        ...

    def normalize(self, tokens: list[str]) -> list[str]:
        """
        Normalize a list of tokens.
        Filters empty strings that can result from normalization.
        """
        normalized = [self.normalize_token(t) for t in tokens]
        normalized = [t for t in normalized if t]  # drop empty results
        return normalized

    def normalize_corpus(self, corpus: dict[int, list[str]]) -> dict[int, list[str]]:
        """
        Convenience method — applies normalize() across a corpus directly.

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
        result = {doc_id: self.normalize(tokens) for doc_id, tokens in corpus.items()}

        logger.info(
            f"{self.__class__.__name__} normalization complete | "
            f"{len(result)} documents processed"
        )
        return result


# ── Concrete strategy 1: Stemming ─────────────────────────────────────────────

class StemmingNormalizer(NormalizerBase):
    """
    Reduces tokens by mechanically stripping suffixes.
    Uses NLTK's PorterStemmer (default) or SnowballStemmer.

    Porter  → original, widely used in IR research, English only
    Snowball → improved Porter, supports multiple languages

    When to choose stemming:
    - Speed is critical (large corpus, tight deadline)
    - You're doing baseline experiments and want fast iteration
    - Your downstream model is bag-of-words (doesn't care about real words)

    BAD practice:
        self._stemmer = PorterStemmer()   # inside normalize_token()
        # re-instantiates the stemmer on EVERY token call
    GOOD:
        instantiate once in __init__, reuse forever
    """

    _SUPPORTED = {"porter": PorterStemmer, "snowball": lambda: SnowballStemmer('english')}

    def __init__(
        self,
        stemmer_type: str = "porter",
        cfg: NormalizerConfig = default_config.preprocessing,
    ):
        if stemmer_type not in self._SUPPORTED:
            raise ValueError(
                f"Unknown stemmer: '{stemmer_type}'. "
                f"Choose from: {list(self._SUPPORTED.keys())}"
            )

        self._stemmer = self._build_stemmer(stemmer_type)

        self._cfg = cfg
        logger.info(f"StemmingNormalizer ready | stemmer: {stemmer_type}")

    def normalize_token(self, token: str) -> str:
        return self._stemmer.stem(token)
    
    def _build_stemmer(self, stemmer_type):
        stemmer = self._SUPPORTED[stemmer_type]
        return stemmer()


# ── Concrete strategy 2: Lemmatization ───────────────────────────────────────

class LemmatizationNormalizer(NormalizerBase):
    """
    Reduces tokens to their dictionary base form using WordNet.

    The critical insight about lemmatization:
    WordNet lemmatizer NEEDS a POS (Part of Speech) tag to work correctly.

    Without POS:
        lemmatize("better")  → "better"    ✗ wrong (adjective, should be "good")
        lemmatize("ran")     → "ran"        ✗ wrong (verb, should be "run")

    With POS:
        lemmatize("better", pos="a")  → "good"   ✓
        lemmatize("ran",    pos="v")  → "run"     ✓

    So we POS-tag the whole token list first, then lemmatize with correct tags.
    This is slower but linguistically correct — the right trade-off for IR.
    """

    # WordNet uses different POS codes than NLTK tagger.
    # This map translates between them.
    # N=noun, V=verb, R=adverb, J=adjective (NLTK) → wordnet constants
    _POS_MAP = {
        "N": wordnet.NOUN,
        "V": wordnet.VERB,
        "R": wordnet.ADV,
        "J": wordnet.ADJ,
    }
    _DEFAULT_POS = wordnet.NOUN   # fallback when tag is unrecognized

    def __init__(self, cfg: NormalizerConfig = default_config.preprocessing.normalizer_cfg):
        self._lemmatizer = WordNetLemmatizer()
        self._cfg = cfg
        logger.info("LemmatizationNormalizer ready | POS-aware mode enabled")

    def normalize_token(self, token: str) -> str:
        """
        Single-token lemmatization WITHOUT POS context.
        Falls back to NOUN as default POS.
        Used when token list context is unavailable.
        """
        return self._lemmatizer.lemmatize(token, pos=self._DEFAULT_POS)

    def normalize(self, tokens: list[str]) -> list[str]:
        """
        Override normalize() to POS-tag the full list before lemmatizing.

        Why override here and not in normalize_token()?
        POS tagging works on a LIST — it needs surrounding words for context.
        "He runs fast" → "runs" tagged as VBZ (verb)
        "The runs scored" → "runs" tagged as NNS (noun)
        Single-token context gets this wrong. Full-list context gets it right.

        BAD:
            [self._lemmatizer.lemmatize(t) for t in tokens]
            # no POS → defaults to NOUN for everything → wrong for verbs/adjectives

        GOOD (what we do):
            pos_tag full list → lemmatize each token with its correct POS
        """
        if not tokens:
            return []

        # Step 1: POS tag the entire token list at once
        tagged = nltk.pos_tag(tokens)
        # returns: [("running", "VBG"), ("dogs", "NNS"), ...]

        # Step 2: lemmatize each token with its POS-derived tag
        normalized = []
        for token, tag in tagged:
            wordnet_pos = self._get_wordnet_pos(tag)
            lemma = self._lemmatizer.lemmatize(token, pos=wordnet_pos)
            normalized.append(lemma)

        normalized = [t for t in normalized if t]
        return normalized

    def _get_wordnet_pos(self, treebank_tag: str) -> str:
        """
        Convert NLTK POS tag → WordNet POS constant.

        NLTK tags start with N, V, R, J — we only need the first character.
        Anything unrecognized defaults to NOUN (most common in IR text).

        Example:
            "VBG" → "V" → wordnet.VERB
            "NNS" → "N" → wordnet.NOUN
            "JJR" → "J" → wordnet.ADJ
        """
        first_char = treebank_tag[0] if treebank_tag else ""
        return self._POS_MAP.get(first_char, self._DEFAULT_POS)


# ── Factory with registry ─────────────────────────────────────────────────────

_NORMALIZER_REGISTRY: dict[str, type[NormalizerBase]] = {
    "stemming":      StemmingNormalizer,
    "lemmatization": LemmatizationNormalizer,
}


def get_normalizer(
        strategy: str | None = None,
        cfg: NormalizerConfig = default_config.preprocessing.normalizer_cfg,
        stemmer_type: str | None = None
        ) -> NormalizerBase | None:
    """
    Factory — returns the right normalizer based on config or explicit strategy.

    Priority:
        1. Explicit strategy argument (used in experiments/testing)
        2. Config flags (normal pipeline usage)
        3. None — if both config flags are off, normalization is skipped

    Usage:
        # Let config decide (normal usage)
        normalizer = get_normalizer()

        # Force a specific strategy (experiments)
        normalizer = get_normalizer("stemming")
        normalizer = get_normalizer("lemmatization")
    """

    # explicit argument takes priority
    if strategy is not None:
        if strategy not in _NORMALIZER_REGISTRY:
            raise ValueError(
                f"Unknown normalizer: '{strategy}'. "
                f"Available: {list(_NORMALIZER_REGISTRY.keys())}"
            )
        cls = _NORMALIZER_REGISTRY[strategy]
        logger.info(f"Normalizer selected (explicit): {cls.__name__}")
        if strategy == "stemming" and stemmer_type:
            return cls(stemmer_type=stemmer_type, cfg=cfg)
        return cls(cfg=cfg)

    # fall back to config flags
    if cfg.apply_lemmatization:
        logger.info("Normalizer selected (config): LemmatizationNormalizer")
        return LemmatizationNormalizer()

    if cfg.apply_stemming:
        logger.info("Normalizer selected (config): StemmingNormalizer")
        return StemmingNormalizer()

    logger.info("Normalization disabled in config — skipping")
    return None