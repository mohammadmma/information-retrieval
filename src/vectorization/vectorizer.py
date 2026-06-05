import math
import logging
from dataclasses import dataclass, field
from pathlib import Path

from config import default_config, TFIDFConfig
from src.vectorization.vocabulary import Vocabulary, VocabularyBuilder
from src.vectorization.tfidf import TFIDFVectorizer, TFIDFMatrix
from src.preprocessing.pipeline import PipelineResult, PreprocessingPipeline
from src.utils.io import save_json

logger = logging.getLogger(__name__)


# ── Keyword result container ──────────────────────────────────────────────────

@dataclass
class DocumentKeywords:
    """
    Keywords for a single document.


    """
    doc_id: int
    terms_scores: list[tuple[str, float]]
    total_unique_terms: int

    @property
    def count(self) -> int:
        return len(self.terms_scores)

    def as_dict(self) -> dict:
        """
        Serialize to plain dict for JSON persistence.
        Keeps terms and scores aligned by index.
        """
        return {
            "doc_id": self.doc_id,
            "(keyword, score)": self.terms_scores,
            "keyword_count": self.count,
            "total_unique_terms": self.total_unique_terms,
        }


@dataclass
class KeywordResult:
    """
    Keywords for the entire corpus.

    keywords: { docID → DocumentKeywords }
    tfidf_matrix: full TFIDFMatrix
    vocabulary: Vocabulary
    """
    keywords:     dict[int, DocumentKeywords]
    tfidf_matrix: TFIDFMatrix
    vocabulary:   Vocabulary

    @property
    def total_documents(self) -> int:
        return len(self.keywords)

    @property
    def avg_keywords_per_doc(self) -> float:
        if not self.keywords:
            return 0.0
        return sum(kw.count for kw in self.keywords.values()) / len(self.keywords)

    def get_keywords(self, doc_id: int) -> list[str]:
        """
        Convenience — return just the keyword terms for a doc.

        Usage:
            keywords = result.get_keywords(0)
            # ["machine", "retrieval", "probabilistic", ...]
        """
        entry = self.keywords.get(doc_id)
        if entry:
            terms = [term for term, _ in entry.terms_scores]
        return terms if terms else []

    def save(self, path: Path) -> None:
        """
        Persist keyword results to JSON.
        Only keywords are saved here — matrix and vocabulary
        have their own save() methods called separately!
        """
        data = {
            "total_documents": self.total_documents,
            "avg_keywords_per_doc": round(self.avg_keywords_per_doc, 2),
            "documents": {
                str(doc_id): kw.as_dict()
                for doc_id, kw in self.keywords.items()
            }
        }
        save_json(data, path)
        logger.info(f"Keyword results saved → {path}")


# ── Keyword extractor — the 10% logic ────────────────────────────────────────

class KeywordExtractor:
    """
    Extracts top N% keywords from a TFIDFMatrix.
    """

    def __init__(self, top_percent: float = 0.10):
        if not 0 < top_percent <= 1:
            raise ValueError(
                f"top_percent must be between 0 and 1, got {top_percent}"
            )
        self._top_percent = top_percent
        logger.info(f"KeywordExtractor ready | top {top_percent:.0%} of terms per doc")

    def extract(
        self,
        doc_id: int,
        tfidf_matrix: TFIDFMatrix,
    ) -> DocumentKeywords:
        """
        Extract top N% keywords for one document.

        N% is computed from the document's unique scored terms —
        not from the total vocabulary size.

        Example:
            doc has 80 unique terms after preprocessing
            top 10% → math.ceil(80 * 0.10) = 8 keywords

        Why math.ceil and not round() or int()?
            int(0.10 * 3) = 0  → zero keywords for a 3-term doc (wrong)
            math.ceil ensures at least 1 keyword for any non-empty doc.
        """
        doc_scores = tfidf_matrix.scores.get(doc_id, {})

        if not doc_scores:
            logger.warning(f"Doc {doc_id} has no TF-IDF scores — empty keywords")
            return DocumentKeywords(
                doc_id=doc_id,
                terms_scores=[],
                total_unique_terms=0,
            )

        total_unique = len(doc_scores)
        n = max(1, math.ceil(total_unique * self._top_percent))

        top_pairs = tfidf_matrix.get_top_terms(doc_id, n)

        return DocumentKeywords(
            doc_id = doc_id,
            terms_scores = top_pairs,
            total_unique_terms = total_unique,
        )

    def extract_corpus(
        self,
        tfidf_matrix: TFIDFMatrix,
    ) -> dict[int, DocumentKeywords]:
        """
        Extract keywords for all documents in the matrix.

        Returns:
            { docID → DocumentKeywords }
        """
        results = {
            doc_id: self.extract(doc_id, tfidf_matrix)
            for doc_id in tfidf_matrix.scores
        }

        logger.info(
            f"Keyword extraction complete | "
            f"{len(results)} docs | "
            f"avg keywords/doc: "
            f"{sum(kw.count for kw in results.values()) / max(len(results), 1):.1f}"
        )
        return results


# ── Facade — the public interface ─────────────────────────────────────────────

class IRVectorizer:
    """
    Facade over VocabularyBuilder + TFIDFVectorizer + KeywordExtractor.

        WITH facade — main.py calls:
            train_result = ir_vectorizer.fit_transform(train_pipeline_result)
            test_result  = ir_vectorizer.transform(test_pipeline_result)

    State after fit():
        self._vocabulary  → built and stored
        self._vectorizer  → fitted on train corpus
        self._is_fitted   → True
    """

    def __init__(
        self,
        cfg: TFIDFConfig = default_config.tfidf,
        top_percent: float = 0.10,
    ):
        self._cfg = cfg
        self._extractor = KeywordExtractor(top_percent)
        self._vocabulary: Vocabulary | None = None
        self._vectorizer: TFIDFVectorizer | None  = None
        self._is_fitted = False

        logger.info(
            f"IRVectorizer ready | "
            f"top_percent: {top_percent:.0%}"
        )

    # ── public interface ──────────────────────────────────────────────

    def fit_transform(self, train_result: PipelineResult) -> KeywordResult:
        """
        Build vocabulary + compute IDF + score train corpus + extract keywords.
        Call this on training data only.

        Args:
            train_result: PipelineResult from pipeline.run(train_corpus)

        Returns:
            KeywordResult for training corpus
        """
        logger.info("IRVectorizer: fit_transform started (train)")

        # ── Step 1: build vocabulary ──────────────────────────────────
        self._vocabulary = VocabularyBuilder(self._cfg).build(
            corpus = train_result.corpus,
            vocab_hint = train_result.vocab_hint,
        )

        # ── Step 2: fit vectorizer (computes IDF) ─────────────────────
        self._vectorizer = TFIDFVectorizer(self._vocabulary, self._cfg)
        self._vectorizer.fit(train_result.corpus)
        self._is_fitted = True

        # ── Step 3: score training corpus ─────────────────────────────
        train_matrix = self._vectorizer.transform(train_result.corpus)

        # ── Step 4: extract keywords ──────────────────────────────────
        keywords = self._extractor.extract_corpus(train_matrix)

        return KeywordResult(
            keywords = keywords,
            tfidf_matrix = train_matrix,
            vocabulary = self._vocabulary,
        )

    def transform(self, test_result: PipelineResult) -> KeywordResult:
        """
        Score test corpus using **TRAIN vocabulary and IDF**.
        fit_transform() must be called on **TRAIN** first.

        Args:
            test_result: PipelineResult from pipeline.run(test_corpus)

        Returns:
            KeywordResult for test corpus (scored with train IDF)
        """
        self._guard_fitted()
        logger.info("IRVectorizer: transform started (test)")

        test_matrix = self._vectorizer.transform(test_result.corpus)
        keywords = self._extractor.extract_corpus(test_matrix)

        return KeywordResult(
            keywords = keywords,
            tfidf_matrix = test_matrix,
            vocabulary = self._vocabulary,
        )

    def process_query(self, query: str, pipeline: PreprocessingPipeline) -> list[str]:
        """
        Process a raw query string through the same pipeline as documents.
        Returns scored query terms — used for retrieval ranking.

        Args:
            query:    raw query string
            pipeline: the fitted PreprocessingPipeline (same one used for docs)

        Returns:
            list of query terms that exist in vocabulary
        """
        self._guard_fitted()

        query_tokens = pipeline.run_single(query)
        in_vocab = [t for t in query_tokens if t in self._vocabulary]

        if not in_vocab:
            logger.warning(f"Query '{query}' has no terms in vocabulary after processing")

        return in_vocab

    # ── private ───────────────────────────────────────────────────────

    def _guard_fitted(self) -> None:
        """
        Guard clause pattern — fail fast with a clear message.
        """
        if not self._is_fitted:
            raise RuntimeError(
                "IRVectorizer not fitted. "
                "Call fit_transform(train_result) before transform()."
            )