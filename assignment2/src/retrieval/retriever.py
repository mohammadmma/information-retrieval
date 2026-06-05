"""
retrieval/retriever.py

Responsibility: given query terms, return ranked relevant documents.

Implements the Cosine Similarity scoring algorithm:

    CosineScore(q):
        Scores[d] = 0 for all d
        for each query term t:
            W(t,q) = TF-IDF weight of t in query
            for each (doc_id, tf) in postings(t):
                Scores[d] += W(t,d) * W(t,q)
        for each d:
            Scores[d] /= Length[d]
        return top-k Scores

Design:
- QueryProcessor      : builds W(t,q) from raw query terms  (SRP)
- DocumentLengthIndex : precomputes Length[d] for all docs   (SRP)
- CosineScorer        : implements the scoring algorithm     (SRP)
- Retriever           : orchestrates all three               (Facade)
- ScoringStrategy ABC : open for extension (BM25, etc.)      (OCP)
"""

import math
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from collections import Counter

from src.indexing.indexer import InvertedIndex

logger = logging.getLogger(__name__)


# ── Result container ──────────────────────────────────────────────────────────

@dataclass
class RetrievalResult:
    """
    Ranked results for one query.

    query_id:   ID of the test document used as query
    ranking:    [(doc_id, score), ...] sorted by score descending
    query_terms: terms actually used for retrieval
                 (may differ from input if OOV terms dropped)
    """
    query_id:    int
    ranking:     list[tuple[int, float]]   # (doc_id, score) sorted desc
    query_terms: list[str]                 # terms that hit the index

    def top_k(self, k: int) -> list[tuple[int, float]]:
        return self.ranking[:k]

    def top_k_doc_ids(self, k: int) -> list[int]:
        return [doc_id for doc_id, _ in self.ranking[:k]]

    @property
    def total_retrieved(self) -> int:
        return len(self.ranking)


# ── IDF helper — self-contained from index ────────────────────────────────────

def _compute_idf(df: int, total_documents: int) -> float:
    """
    Smoothed IDF — same formula used in tfidf.py for consistency.
    Derived from index data only — no dependency on Vocabulary or TFIDFVectorizer.

    Using the same formula everywhere matters:
        keyword extraction used this IDF → query terms selected by it
        retrieval scoring uses same IDF  → scores are on the same scale
        mixing formulas → scores incomparable between steps
    """
    return math.log((1 + total_documents) / (1 + df)) + 1


# ── Query processor ───────────────────────────────────────────────────────────

class QueryProcessor:
    """
    Converts raw query term list into W(t,q) weights.

    W(t,q) = TF-IDF weight of term t in the query itself.

    Why weight query terms?
        If query = ["machine", "machine", "learning"]
        "machine" appears twice → it should have higher weight
        than "learning" → weighted query is more expressive

    Query TF:
        treat the query as a mini-document
        TF(t,q) = count(t in query) / len(query)
        sublinear: 1 + log(count) if count > 0

    Query IDF:
        same IDF from the index — term's rarity in the corpus
        a rare query term should pull harder toward rare docs

    BAD — treating all query terms equally:
        query_weights = {t: 1.0 for t in query_terms}
        ignores term frequency in query AND corpus rarity

    GOOD — proper TF-IDF weighting:
        query_weights = {t: tf_idf(t, query, index)}
    """

    def __init__(self, index: InvertedIndex, sublinear_tf: bool = True):
        self._index       = index
        self._sublinear   = sublinear_tf

    def build_query_weights(self, query_terms_scores: list[tuple[str, float]]) -> dict[str, float]:
        """
        Build W(t,q) for each query term.

        Args:
            query_terms: keyword list from KeywordResult (test doc keywords)

        Returns:
            { term → W(t,q) }
            only terms that exist in the index — OOV terms silently dropped
        """
        if not query_terms_scores:
            return {}

        weights      = {}
        for term, score in query_terms_scores:
            if term not in self._index:
                logger.debug(f"Query term '{term}' not in index — skipped")
                continue
            weights[term] = score

        logger.debug(
            f"Query weights built | "
            f"{len(query_terms_scores)} terms → {len(weights)} in index"
        )
        return weights


# ── Document length index ─────────────────────────────────────────────────────

class DocumentLengthIndex:
    """
    Precomputes Length[d] for all documents — the L2 norm of each doc vector.

    Length[d] = sqrt( Σ W(t,d)² )
                 t ∈ doc

    Why precompute and not compute on the fly?
        Every query needs Length[d] for every candidate doc.
        Recomputing it per query = O(vocab_size) per doc per query.
        With 198 test queries × 13,000 docs = 2.5M recomputations.

        Precompute once → O(1) lookup per doc per query.

    Why L2 norm specifically?
        Cosine similarity = dot_product(q,d) / (|q| × |d|)
        We normalize only by |d| (document length) because:
        - |q| is constant for a given query — doesn't affect ranking
        - |d| varies — long docs get unfair score advantage without it

    BAD — recomputing in scorer per query:
        for doc_id in candidates:
            length = sqrt(sum(w² for w in doc_weights))  ← O(vocab) each time

    GOOD — precompute once:
        lengths = DocumentLengthIndex(index)
        lengths.get(doc_id)   ← O(1)
    """

    def __init__(self, index: InvertedIndex):
        self._lengths: dict[int, float] = {}
        self._build(index)

    def _build(self, index: InvertedIndex) -> None:
        """
        Compute L2 norm for every document in the index.

        For each term in index:
            W(t,d) = TF(t,d) × IDF(t)
            contribute W(t,d)² to doc_id's running sum

        Then Length[d] = sqrt(sum)
        """
        logger.info("Building document length index")

        # accumulate sum of squares per doc
        sum_squares: dict[int, float] = {}

        for term, term_dict in index.index.items():
            df  = term_dict.df
            idf = _compute_idf(df, index.total_documents)

            for doc_id, tf in term_dict.posting_list.postings.items():
                # W(t,d) — sublinear TF × IDF
                w_td = (1 + math.log(tf) if tf > 0 else 0.0) * idf

                if doc_id not in sum_squares:
                    sum_squares[doc_id] = 0.0
                sum_squares[doc_id] += w_td ** 2

        # take square root
        self._lengths = {
            doc_id: math.sqrt(total)
            for doc_id, total in sum_squares.items()
        }

        logger.info(f"Document lengths computed | {len(self._lengths)} documents")

    def get(self, doc_id: int) -> float:
        """
        L2 norm for a document.
        Returns 1.0 for unknown doc_id — safe default (no normalization effect).

        BAD — returning 0.0:
            Scores[d] / 0.0 → ZeroDivisionError

        GOOD — returning 1.0:
            Scores[d] / 1.0 → score unchanged (neutral, not crashed)
        """
        return self._lengths.get(doc_id, 1.0)


# ── Scoring strategy ──────────────────────────────────────────────────────────

class ScoringStrategy(ABC):
    """
    Abstract scoring strategy.
    CosineScorer is the default — BM25 or other strategies can be added
    without touching Retriever.

    OCP: new scoring formula = new ScoringStrategy subclass.
    Retriever never changes.
    """

    @abstractmethod
    def score(
        self,
        query_weights: dict[str, float],
        index:         InvertedIndex,
        length_index:  DocumentLengthIndex,
    ) -> dict[int, float]:
        """
        Score all candidate documents against the query.

        Args:
            query_weights: { term → W(t,q) } from QueryProcessor
            index:         InvertedIndex for posting list lookup
            length_index:  precomputed Length[d] for normalization

        Returns:
            { doc_id → cosine_score }
        """
        ...


class CosineScorer(ScoringStrategy):
    """
    Implements the textbook cosine scoring algorithm:

        Scores[N] = 0
        for each query term t:
            W(t,q) = query weight for t
            for each (doc_id, tf) in postings(t):
                W(t,d) = TF-IDF(t, d)
                Scores[d] += W(t,d) × W(t,q)
        for each d:
            Scores[d] /= Length[d]
        return top-k Scores

    This is an ACCUMULATOR pattern:
        We don't build full doc vectors — too expensive.
        Instead we accumulate score contributions term by term.
        Only documents that share at least one term with query
        get a non-zero score — implicit sparsity.
    """

    def score(
        self,
        query_weights: dict[str, float],
        index:         InvertedIndex,
        length_index:  DocumentLengthIndex,
    ) -> dict[int, float]:

        # line 1: Scores[N] = 0
        # using dict not array — sparse: only candidate docs get entries
        scores: dict[int, float] = {}

        # line 3-6: for each query term t
        for term, w_tq in query_weights.items():

            # fetch postings list for t
            term_dict = index.index.get(term)
            if term_dict is None:
                continue

            df  = term_dict.df
            idf = _compute_idf(df, index.total_documents)

            # line 5-6: for each (doc_id, tf) in postings
            for doc_id, tf in term_dict.posting_list.postings.items():

                # W(t,d) = sublinear TF × IDF
                w_td = (1 + math.log(tf) if tf > 0 else 0.0) * idf

                # Scores[d] += W(t,d) × W(t,q)
                if doc_id not in scores:
                    scores[doc_id] = 0.0
                scores[doc_id] += w_td * w_tq

        # lines 7-9: normalize by document length
        for doc_id in scores:
            length = length_index.get(doc_id)
            scores[doc_id] /= length

        return scores


_SCORER_REGISTRY: dict[str, type[ScoringStrategy]] = {
    "cosine": CosineScorer,
}


# ── Retriever — orchestrator ──────────────────────────────────────────────────

class Retriever:
    """
    Facade over QueryProcessor + DocumentLengthIndex + ScoringStrategy.

    Caller provides:
        index           → built InvertedIndex (train corpus)
        k               → how many results to return
        scoring         → which scoring strategy (default: cosine)

    Caller calls:
        retriever.retrieve(query_id, query_terms)
        retriever.retrieve_batch(queries)

    DocumentLengthIndex is built ONCE at construction — not per query.
    QueryProcessor is stateless — reused per query.

    BAD — building length index per query:
        def retrieve(self, query_terms):
            length_index = DocumentLengthIndex(self._index)  ← O(corpus) every call
            ...

    GOOD — build once at construction:
        def __init__(self):
            self._length_index = DocumentLengthIndex(index)  ← O(corpus) once
    """

    def __init__(
        self,
        index:    InvertedIndex,
        k:        int = 10,
        scoring:  str = "cosine",
    ):
        if scoring not in _SCORER_REGISTRY:
            raise ValueError(
                f"Unknown scoring strategy: '{scoring}'. "
                f"Available: {list(_SCORER_REGISTRY.keys())}"
            )

        self._index        = index
        self._k            = k
        self._scorer       = _SCORER_REGISTRY[scoring]()
        self._query_proc   = QueryProcessor(index)
        self._length_index = DocumentLengthIndex(index)  # precomputed once

        logger.info(
            f"Retriever ready | "
            f"k={k} | scoring={scoring} | "
            f"index: {len(index)} terms | "
            f"{index.total_documents} docs"
        )

    # ── public interface ──────────────────────────────────────────────

    def retrieve(
        self,
        query_id:    int,
        query_terms_scores: list[tuple[str, float]],
    ) -> RetrievalResult:
        """
        Retrieve top-k documents for a single query.

        Args:
            query_id:    ID of the test document being queried
            query_terms: keywords from KeywordResult (top 10% TF-IDF terms)

        Returns:
            RetrievalResult with ranked doc list
        """
        if not query_terms_scores:
            logger.warning(f"Query {query_id} has no terms — empty result")
            return RetrievalResult(
                query_id    = query_id,
                ranking     = [],
                query_terms = [],
            )

        # step 1: build W(t,q) for each query term
        query_weights = self._query_proc.build_query_weights(query_terms_scores)

        if not query_weights:
            logger.warning(
                f"Query {query_id}: no terms found in index after OOV filtering"
            )
            return RetrievalResult(
                query_id    = query_id,
                ranking     = [],
                query_terms = query_terms_scores,
            )

        # step 2: score all candidate docs
        scores = self._scorer.score(
            query_weights = query_weights,
            index         = self._index,
            length_index  = self._length_index,
        )

        # step 3: sort by score descending → top-k
        ranking = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        ranking = ranking[:self._k]

        logger.debug(
            f"Query {query_id} | "
            f"terms: {len(query_weights)} | "
            f"candidates: {len(scores)} | "
            f"top score: {ranking[0][1]:.4f}" if ranking else "no results"
        )

        return RetrievalResult(
            query_id    = query_id,
            ranking     = ranking,
            query_terms = list(query_weights.keys()),
        )

    def retrieve_batch(
        self,
        weighted_queries: dict[int, list[tuple[str, float]]],
    ) -> dict[int, RetrievalResult]:
        """
        Retrieve for all test documents.

        Args:
            queries: { test_doc_id → keyword terms_scores list }
                     from KeywordResult.keywords of test corpus

        Returns:
            { test_doc_id → RetrievalResult }

        Usage:
            test_queries = {
                doc_id: kw.terms
                for doc_id, kw in test_keyword_result.keywords.items()
            }
            results = retriever.retrieve_batch(test_queries)
        """
        logger.info(f"Batch retrieval started | {len(weighted_queries)} queries")

        results = {
            query_id: self.retrieve(query_id, terms_scores)
            for query_id, terms_scores in weighted_queries.items()
        }

        total_retrieved = sum(r.total_retrieved for r in results.values())
        empty_queries   = sum(1 for r in results.values() if r.total_retrieved == 0)

        logger.info(
            f"Batch retrieval complete | "
            f"queries: {len(results)} | "
            f"avg retrieved: {total_retrieved / max(len(results), 1):.1f} | "
            f"empty queries: {empty_queries}"
        )

        return results