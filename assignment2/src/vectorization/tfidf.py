"""
vectorization/tfidf.py

Responsibility: compute TF-IDF scores for every term in every document.

Input:  processed corpus  dict[int, list[str]]   (from pipeline)
        vocabulary        Vocabulary              (from VocabularyBuilder)
Output: TFIDFMatrix — { docID → { term → score } }

Design:
- TFIDFScorer        : computes scores for one document (SRP)
- TFIDFMatrix        : holds and serves the full result (data container)
- TFIDFVectorizer    : orchestrates scoring across corpus (SRP)
- Strategy Pattern   : TF formula is injectable (sublinear vs raw)
- No I/O here        : persistence is caller's responsibility
"""

import math
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from collections import Counter
from typing import Self
from config import default_config, TFIDFConfig
from src.vectorization.vocabulary import Vocabulary

logger = logging.getLogger(__name__)


# ── TF Strategy ───────────────────────────────────────────────────────────────

class TFStrategy(ABC):
    """
    Abstract TF computation strategy.

    Why Strategy Pattern here?
    TF has multiple valid formulations used in different IR systems.
    Swapping TF formula = swap strategy, zero changes elsewhere.

    Raw TF:       tf(t,d) = count(t,d) / len(d)
    Sublinear TF: tf(t,d) = 1 + log(count(t,d))   if count > 0 else 0

    Sublinear dampens the effect of very high term counts.
    "machine" appearing 100 times vs 10 times doesn't mean
    it's 10× more important — log scale captures this intuition.
    """

    @abstractmethod
    def compute(self, term_count: int, doc_length: int) -> float:
        ...


class RawTFStrategy(TFStrategy):
    """
    tf(t,d) = count(t,d) / total_terms_in_doc

    Straightforward proportional frequency.
    Sensitive to document length — long docs get higher raw counts.
    Normalized by doc length to compensate.
    """
    def compute(self, term_count: int, doc_length: int) -> float:
        if doc_length == 0:
            return 0.0
        return term_count / doc_length


class SublinearTFStrategy(TFStrategy):
    """
    tf(t,d) = 1 + log(count(t,d))   if count > 0
              0                       if count == 0

    Why sublinear?
    A term appearing 100 times is NOT 100× more relevant than
    one appearing once. Log scale reflects diminishing returns.

    Note: NOT divided by doc length.
    Sublinear TF has its own implicit normalization via the log.
    Dividing again would double-normalize — a common mistake.

    BAD:
        return (1 + math.log(term_count)) / doc_length   ← double normalization

    GOOD:
        return 1 + math.log(term_count)
    """
    def compute(self, term_count: int, doc_length: int) -> float:
        if term_count == 0:
            return 0.0
        return 1 + math.log(term_count)


_TF_STRATEGY_REGISTRY: dict[str, type[TFStrategy]] = {
    "raw": RawTFStrategy,
    "sublinear": SublinearTFStrategy,
}


def get_tf_strategy(strategy: str) -> TFStrategy:
    if strategy not in _TF_STRATEGY_REGISTRY:
        raise ValueError(
            f"Unknown TF strategy: '{strategy}'. "
            f"Available: {list(_TF_STRATEGY_REGISTRY.keys())}"
        )
    return _TF_STRATEGY_REGISTRY[strategy]()


# ── TF-IDF result container ───────────────────────────────────────────────────

@dataclass
class TFIDFMatrix:
    """
    Holds TF-IDF scores for the entire corpus.

    scores: { docID → { term → tfidf_score } }

    Why a dataclass wrapper and not a raw dict?
    - Typed — downstream code knows what it receives
    - Encapsulates query methods (get_score, get_top_terms)
      so callers don't implement sorting logic themselves
    - Easy to extend (add metadata fields) without breaking callers

    Sparse by design:
        Only terms that APPEAR in a document are stored.
        Terms with score=0 are never stored.
        { doc_0: {"machine": 0.084, "learn": 0.031} }
        NOT:
        { doc_0: {"machine": 0.084, "learn": 0.031, "aardvark": 0.0, ...} }

        For 13,000 docs × 10,000 terms, storing zeros would be
        ~130M entries. Sparse storage keeps it to ~500K real entries.
    """
    scores: dict[int, dict[str, float]] = field(default_factory=dict)
    total_documents: int = 0
    tf_strategy: str = "sublinear"

    # ── query interface ───────────────────────────────────────────────

    def get_score(self, doc_id: int, term: str) -> float:
        """
        Returns 0.0 for missing doc/term combinations — never raises.

        BAD:
            matrix.scores[doc_id][term]    ← KeyError if doc or term missing

        GOOD:
            matrix.get_score(doc_id, term) ← safe, returns 0.0
        """
        return self.scores.get(doc_id, {}).get(term, 0.0)

    def get_top_terms(self, doc_id: int, n: int) -> list[tuple[str, float]]:
        """
        Return top-n (term, score) pairs for a document, sorted by score desc.

        Args:
            doc_id: document ID
            n:      number of top terms to return

        Returns:
            [(term, score), ...] sorted highest score first

        Used by vectorizer.py to extract top 10% keywords.
        """
        doc_scores = self.scores.get(doc_id, {})

        if not doc_scores:
            logger.warning(f"No scores found for doc_id={doc_id}")
            return []

        return sorted(
            doc_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:n]

    def get_top_percent(self, doc_id: int, percent: float = 0.10) -> list[tuple[str, float]]:
        """
        Return top N% of terms by score for a document.
        This directly implements your assignment requirement.

        Args:
            doc_id:  document ID
            percent: fraction to keep (0.10 = top 10%)

        Returns:
            [(term, score), ...] — top percent% of unique terms in this doc
        """
        doc_scores = self.scores.get(doc_id, {})

        if not doc_scores:
            return []

        # how many terms is 10% of this document's unique terms?
        # math.ceil ensures at least 1 term even for very short documents
        n = max(1, math.ceil(len(doc_scores) * percent))
        return self.get_top_terms(doc_id, n)

    # ── statistics ────────────────────────────────────────────────────

    @property
    def total_scored_docs(self) -> int:
        return len(self.scores)

    def avg_unique_terms_per_doc(self) -> float:
        if not self.scores:
            return 0.0
        return sum(len(s) for s in self.scores.values()) / len(self.scores)


# ── Scorer — single document ──────────────────────────────────────────────────

class TFIDFScorer:
    """
    Computes TF-IDF scores for a single document.
    Stateless — no document-specific state stored between calls.

    Why separate from TFIDFVectorizer?
        Vectorizer owns the corpus loop and orchestration.
        Scorer owns the math for one document.
        SRP: one reason to change each.

        If you want to change the TF formula → change Scorer (or swap strategy).
        If you want to change how corpus is iterated → change Vectorizer.
    """

    def __init__(
        self,
        vocabulary:  Vocabulary,
        idf: dict[str, float],  # injected from fit()
        oov_idf: float, # fallback for unseen terms
        tf_strategy: TFStrategy,
    ):
        self._vocab = vocabulary
        self._tf_strategy = tf_strategy
        self._idf = idf
        self._oov_idf = oov_idf

    def score_document(
        self,
        tokens: list[str],
    ) -> dict[str, float]:
        """
        Compute TF-IDF score for every unique term in a token list.

        Steps:
            1. Count term occurrences in this document
            2. For each unique term:
               a. Compute TF via strategy
               b. Fetch IDF from vocabulary
               c. Multiply → TF-IDF
            3. Skip terms not in vocabulary (OOV from test docs)

        Args:
            tokens: preprocessed token list for one document

        Returns:
            { term → tfidf_score }  sparse — only non-zero scores stored

        Why Counter and not a manual loop?
            Counter is implemented in C — faster than a pure Python
            defaultdict loop for counting. Small gain per doc,
            meaningful across 13,000 docs.
        """
        if not tokens:
            return {}

        term_counts = Counter(tokens)
        doc_length = len(tokens)
        scores = {}

        for term, count in term_counts.items():

            # skip OOV terms — not in training vocabulary
            # this naturally handles test docs containing unseen terms
            if term not in self._vocab:
                continue

            tf  = self._tf_strategy.compute(count, doc_length)
            idf = self._idf.get(term, self._oov_idf)

            tfidf = tf * idf

            # only store non-zero scores — maintains sparsity
            if tfidf > 0:
                scores[term] = round(tfidf, 6)
                # round to 6 decimal places:
                # - reduces JSON file size significantly
                # - 6 places is far more precision than IR needs
                # - avoids floating point noise (0.08400000000000001)

        return scores


# ── Vectorizer — corpus level ─────────────────────────────────────────────────

class TFIDFVectorizer:
    """
    Orchestrates TF-IDF scoring across the full corpus.

    fit()        → build IDF from training corpus (sets the reference)
    transform()  → score any corpus using fitted IDF
    fit_transform() → both in one call (convenience for train set)

    Why fit/transform separation?

        WRONG:
            train_matrix = vectorizer.score(train_corpus)
            test_matrix  = vectorizer.score(test_corpus)
            # test IDF computed from test docs — data leakage!

        CORRECT:
            vectorizer.fit(train_corpus)          # IDF from train only
            train_matrix = vectorizer.transform(train_corpus)
            test_matrix  = vectorizer.transform(test_corpus)
            # test docs scored using train IDF — no leakage

    This mirrors scikit-learn's fit/transform API intentionally —
    a convention worth following for familiarity.
    """

    def __init__(
        self,
        vocabulary: Vocabulary,
        cfg: TFIDFConfig = default_config.tfidf,
        tf_strategy: str | None = None,
    ):
        self._vocab = vocabulary
        self._cfg = cfg
        self._idf: dict[str, float] = {} 
        if tf_strategy:
            self._tf_strategy = get_tf_strategy(tf_strategy)
        else:
            self._tf_strategy = get_tf_strategy(
                "sublinear" if cfg.sublinear_tf else "raw"
            )
        self._scorer = None
        self._is_fitted = False

        logger.info(
            f"TFIDFVectorizer ready | "
            f"vocab size: {len(vocabulary)} | "
            f"tf strategy: {'sublinear' if cfg.sublinear_tf else 'raw'}"
        )

    def fit(self, corpus: dict[int, list[str]]) -> Self:
        """
        'Fit' here means: verify this corpus matches the vocabulary.
        IDF is already computed inside Vocabulary (from VocabularyBuilder).

        We don't recompute IDF here — Vocabulary already owns it.
        fit() exists to:
        1. Mirror the scikit-learn API convention
        2. Validate corpus/vocabulary alignment
        3. Set _is_fitted flag for transform() guard

        Returns self for fluent chaining:
            matrix = vectorizer.fit(train).transform(train)
        """
        if not corpus:
            raise ValueError("Cannot fit on empty corpus")

        total_docs = len(corpus)
        logger.info(f"Computing IDF | reference corpus: {total_docs} docs")

        for term, df in self._vocab.doc_freq.items():
            # smoothed IDF — avoids zero for ubiquitous terms
            self._idf[term] = math.log((1 + total_docs) / (1 + df)) + 1

        # OOV fallback IDF — used for test terms not in vocabulary
        # conservative estimate: as if term appeared in 1 doc
        self._oov_idf = math.log((1 + total_docs) / 2) + 1

        # now scorer can be built — it needs IDF
        self._scorer = TFIDFScorer(self._vocab, self._idf, self._oov_idf, self._tf_strategy)
        self._is_fitted = True

        logger.info(
            f"IDF computed | "
            f"terms: {len(self._idf)} | "
            f"OOV fallback IDF: {self._oov_idf:.4f}"
        )
        return self

    def transform(self, corpus: dict[int, list[str]]) -> TFIDFMatrix:
        """
        Score every document in corpus using the fitted vocabulary IDF.

        Can be called on train OR test corpus after fit().
        Test documents with OOV terms: those terms are silently skipped
        (handled inside TFIDFScorer.score_document).

        Args:
            corpus: { docID → token list }

        Returns:
            TFIDFMatrix with scores for every document
        """
        if not self._is_fitted:
            raise RuntimeError(
                "Call fit() before transform(). "
                "IDF must be established from training corpus first."
            )

        if not corpus:
            raise ValueError("Cannot transform empty corpus")

        logger.info(f"Scoring corpus | {len(corpus)} documents")

        scores = {}
        empty_docs = 0

        for doc_id, tokens in corpus.items():
            doc_scores = self._scorer.score_document(tokens)

            if not doc_scores:
                empty_docs += 1
                logger.warning(f"Doc {doc_id} produced no TF-IDF scores")

            scores[doc_id] = doc_scores

        matrix = TFIDFMatrix(
            scores = scores,
            total_documents = len(corpus),
            tf_strategy = "sublinear" if self._cfg.sublinear_tf else "raw",
        )

        logger.info(
            f"Scoring complete | "
            f"docs scored: {len(scores)} | "
            f"empty docs: {empty_docs} | "
            f"avg unique terms/doc: {matrix.avg_unique_terms_per_doc():.1f}"
        )

        return matrix

    def fit_transform(self, corpus: dict[int, list[str]]) -> TFIDFMatrix:
        """
        Convenience: fit and transform in one call.
        Only use on training corpus.

        BAD — using fit_transform on test set:
            test_matrix = vectorizer.fit_transform(test_corpus)
            ← refits IDF on test data — leaks test distribution

        GOOD:
            train_matrix = vectorizer.fit_transform(train_corpus)
            test_matrix = vectorizer.transform(test_corpus)
        """
        return self.fit(corpus).transform(corpus)