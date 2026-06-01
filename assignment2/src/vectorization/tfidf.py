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
    """
    scores: dict[int, dict[str, float]] = field(default_factory=dict)
    total_documents: int = 0
    tf_strategy: str = "sublinear"

    # ── query interface ───────────────────────────────────────────────

    def get_score(self, doc_id: int, term: str) -> float:
        """
        Returns 0.0 for missing doc/term combinations — never raises.
        """
        return self.scores.get(doc_id, {}).get(term, 0.0)

    def get_top_terms(self, doc_id: int, n: int) -> list[tuple[str, float]]:
        """
        Return top-n (term, score) pairs for a document, sorted by score desc.

        Args:
            doc_id: document ID
            n: number of top terms to return

        Returns:
            [(term, score), ...] sorted highest score first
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

        Args:
            doc_id:  document ID
            percent: fraction to keep (0.10 = top 10%)

        Returns:
            [(term, score), ...] — top percent% of unique terms in this doc
        """
        doc_scores = self.scores.get(doc_id, {})

        if not doc_scores:
            return []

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
               b. Fetch IDF from self_idf which is passed through by fit()
               c. Multiply → TF-IDF
            3. Skip terms not in vocabulary (OOV from test docs)

        Args:
            tokens: preprocessed token list for one document

        Returns:
            { term → tfidf_score }  sparse — only non-zero scores stored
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
            idf = self._idf.get(term)

            tfidf = tf * idf

            # only store non-zero scores — maintains sparsity
            if tfidf > 0:
                scores[term] = round(tfidf, 6)

        return scores


# ── Vectorizer — corpus level ─────────────────────────────────────────────────

class TFIDFVectorizer:
    """
    Orchestrates TF-IDF scoring across the full corpus.

    fit()        → build IDF from training corpus (sets the reference)
    transform()  → score any corpus using fitted IDF
    fit_transform() → both in one call (convenience for train set)

    Why fit/transform separation?

        # WRONG:
            train_matrix = vectorizer.score(train_corpus)
            test_matrix  = vectorizer.score(test_corpus)
            # test IDF computed from test docs — data leakage!

        # CORRECT:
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
        Compute IDF for every vocabulary term from the TRAINING corpus.
        This is where IDF is born — not in Vocabulary.

        After fit():
            self._idf = { "machine": 4.36, "learn": 3.12, ... }

        Returns self for **fluent chaining**:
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
        self._oov_idf = math.log((1 + total_docs) / 1 + 1) + 1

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