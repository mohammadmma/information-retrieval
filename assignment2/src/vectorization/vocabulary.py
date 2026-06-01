import math
import logging
from dataclasses import dataclass, field
from pathlib import Path

from config import default_config, TFIDFConfig
from src.utils.io import save_json, load_json

logger = logging.getLogger(__name__)


# ── Vocabulary container ──────────────────────────────────────────────────────

@dataclass
class Vocabulary:
    """
    Holds all term-level knowledge about the corpus.

    Three core structures:
        term_to_id   : { "machine": 0, "learn": 1, ... }
        id_to_term   : { 0: "machine", 1: "learn", ... }
        doc_freq     : { "machine": 450, "learn": 890, ... }
                        ↑ how many DOCUMENTS contain this term (not total count)
    """
    term_to_id:      dict[str, int]   = field(default_factory=dict)
    id_to_term:      dict[int, str]   = field(default_factory=dict)
    doc_freq:        dict[str, int]   = field(default_factory=dict)
    total_documents: int              = 0

    # ── read interface ────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.term_to_id)

    def __contains__(self, term: str) -> bool:
        return term in self.term_to_id

    def get_id(self, term: str) -> int | None:
        """
        None instead of KeyError — callers handle unknown terms gracefully.
        """
        return self.term_to_id.get(term)

    def get_term(self, term_id: int) -> str | None:
        return self.id_to_term.get(term_id)

    def get_doc_freq(self, term: str) -> int:
        """
        Returns 0 for unknown terms — safe default for IDF computation.
        log(N / 0) would be a ZeroDivisionError without this guard.
        """
        return self.doc_freq.get(term, 0)

    # ── persistence ───────────────────────────────────────────────────

    def save_vocabulary(self, path: Path) -> None:
        """
        Serialize vocabulary to JSON.
        """
        data = {
            "total_documents": self.total_documents,
            "vocab_size":      len(self),
            "term_to_id":      self.term_to_id,
            "id_to_term":      {str(k): v for k, v in self.id_to_term.items()},
            "doc_freq":        self.doc_freq,
        }
        save_json(data, path)
        logger.info(f"Vocabulary saved | {len(self)} terms → {path}")

    @classmethod
    def load_vocabulary(cls, path: Path) -> "Vocabulary":
        """
        Reconstruct Vocabulary from JSON.
        """
        data = load_json(path)

        return cls(
            term_to_id      = data["term_to_id"],
            # JSON keys are always strings — convert back to int
            id_to_term      = {int(k): v for k, v in data["id_to_term"].items()},
            doc_freq        = data["doc_freq"],
            total_documents = data["total_documents"],
        )


# ── Builder ───────────────────────────────────────────────────────────────────

class VocabularyBuilder:
    """
    Constructs a Vocabulary from a processed corpus.

    Construction steps:
        1. Count raw document frequency for every term
        2. Filter by min_df / max_df thresholds (from TFIDFConfig)
        3. Cap vocabulary at max_features most common terms
        4. Assign stable integer IDs (sorted → reproducible)
        5. Build reverse map
    """

    def __init__(self, cfg: TFIDFConfig = default_config.tfidf):
        self._cfg = cfg

    def build(
        self,
        corpus:     dict[int, list[str]],
        vocab_hint: set[str] | None = None,
    ) -> Vocabulary:
        """
        Build a Vocabulary from a processed corpus.

        Args:
            corpus:     { docID → token list }  from PipelineResult.corpus
            vocab_hint: set of unique terms from PipelineResult.vocab_hint
                        (optimization — skips recomputing the unique term set)

        Returns:
            Vocabulary ready for TF-IDF computation
        """
        if not corpus:
            raise ValueError("Cannot build vocabulary from empty corpus")

        total_docs = len(corpus)
        logger.info(f"Building vocabulary | {total_docs} documents")

        # ── Step 1: count document frequency ─────────────────────────
        # DF = number of DOCUMENTS containing the term (not total occurrences)

        raw_doc_freq: dict[str, int] = {}

        for tokens in corpus.values():
            for term in set(tokens):          # set → count doc once per term
                raw_doc_freq[term] = raw_doc_freq.get(term, 0) + 1

        logger.info(f"Raw vocabulary size: {len(raw_doc_freq)} terms")

        # ── Step 2: apply min_df_count / max_df_percent filters ─────────────────────
        # min_df: drop terms too rare to generalize  (likely noise/typos)
        # max_df: drop terms too common to discriminate (like stopwords that slipped through)
        max_df_count = (
            int(self._cfg.max_df_percent * total_docs)
            if isinstance(self._cfg.max_df_percent, float)
            else self._cfg.max_df_percent
        )

        filtered: dict[str, int] = {
            term: df
            for term, df in raw_doc_freq.items()
            if self._cfg.min_df_count <= df <= max_df_count
        }

        logger.info(
            f"After min_df={self._cfg.min_df_count} / max_df={self._cfg.max_df_percent}: "
            f"{len(filtered)} terms remaining "
            f"({len(raw_doc_freq) - len(filtered)} filtered out)"
        )

        # ── Step 3: cap at max_features ───────────────────────────────
        # Keep the max_features most frequent terms.
        # Sorting by DF descending → most common terms survive the cap.

        if len(filtered) > self._cfg.max_features:
            filtered = dict(
                sorted(filtered.items(), key=lambda x: x[1], reverse=True)[: self._cfg.max_features]
            )
            logger.info(f"Capped at max_features={self._cfg.max_features}")

        # ── Step 4: assign stable integer IDs ─────────────────────────

        sorted_terms  = sorted(filtered.keys())
        term_to_id    = {term: idx for idx, term in enumerate(sorted_terms, start=1)}
        id_to_term    = {idx: term for term, idx in term_to_id.items()}

        vocab = Vocabulary(
            term_to_id      = term_to_id,
            id_to_term      = id_to_term,
            doc_freq        = filtered,
            total_documents = total_docs,
        )

        logger.info(
            f"Vocabulary built | "
            f"size: {len(vocab)} terms | "
            f"total docs: {total_docs}"
        )
        return vocab