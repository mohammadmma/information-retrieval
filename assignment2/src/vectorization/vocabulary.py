"""
vectorization/vocabulary.py

Responsibility: build and manage the term vocabulary for the corpus.

Stores:
- term ↔ ID mappings
- document frequency (DF) for every term  ← feeds IDF computation in tfidf.py
- corpus-level statistics

Design:
- Vocabulary is a pure data container (dataclass)
- VocabularyBuilder handles construction logic (SRP — data vs. build logic separated)
- No TF-IDF logic here — DF is a vocabulary property, IDF is tfidf.py's concern
- frozen=False intentionally — builder populates it incrementally
"""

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

    Why keep both term_to_id AND id_to_term?
        term_to_id  → used during TF-IDF computation   O(1) term lookup
        id_to_term  → used when reading results back    O(1) ID → human readable
        Redundant by design — both directions need to be O(1).

    Why store doc_freq here and not in tfidf.py?
        DF is a property of the vocabulary relative to the corpus.
        It's computed ONCE during vocabulary building and reused for
        every IDF calculation. It belongs with the vocabulary, not the scorer.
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

        BAD:
            vocab.term_to_id[term]   ← KeyError on unknown term
                                       crashes at query time for OOV words

        GOOD:
            vocab.get_id(term)       ← returns None, caller decides what to do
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

    def compute_idf(self, term: str) -> float:
        """
        IDF lives here because it's derived purely from vocabulary data.
        tfidf.py calls this — it never recomputes DF itself.

        Formula: log( (1 + N) / (1 + df(term)) ) + 1
            Smooth IDF variant — avoids zero IDF for terms in every document.
            The +1 outside ensures terms in ALL documents still get a
            positive score instead of being zeroed out entirely.

        Why smoothed IDF over raw IDF?
            Raw:      log(N / df)
                      if df == N (term in every doc) → log(1) = 0
                      term is completely ignored — too aggressive

            Smoothed: log((1+N) / (1+df)) + 1
                      if df == N → log(1) + 1 = 1
                      term is down-weighted but not eliminated

        BAD — raw IDF with no smoothing:
            return math.log(self.total_documents / max(df, 1))
            ← common words zeroed out, division by zero risk

        GOOD — smoothed:
            return math.log((1 + N) / (1 + df)) + 1
        """
        df = self.get_doc_freq(term)

        if df == 0:
            # term not in vocabulary — unseen at train time (OOV)
            # return smoothed IDF as if df=1 (conservative estimate)
            logger.debug(f"OOV term: '{term}' — using fallback IDF")
            return math.log((1 + self.total_documents) / 2) + 1

        return math.log((1 + self.total_documents) / (1 + df)) + 1

    # ── persistence ───────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        """
        Serialize vocabulary to JSON.

        JSON keys must be strings — int keys become strings on save.
        We handle this explicitly on load so there's no silent type mismatch.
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
    def load(cls, path: Path) -> "Vocabulary":
        """
        Reconstruct Vocabulary from JSON.

        classmethod instead of a standalone function because
        it's logically tied to Vocabulary construction —
        it returns a Vocabulary instance, so it belongs on the class.

        BAD — standalone function:
            def load_vocabulary(path) → dict   ← caller has raw dict, not Vocabulary

        GOOD — classmethod:
            vocab = Vocabulary.load(path)      ← caller has typed Vocabulary object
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

    Separated from Vocabulary itself (SRP):
        Vocabulary  → stores and serves data
        Builder     → knows how to construct it from a corpus

    Why not a classmethod Vocabulary.build(corpus)?
        Builder has its own config (min_df, max_df, max_features).
        Putting that logic inside Vocabulary couples the data container
        to construction concerns — SRP violation.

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
        # Use set per doc to avoid counting a term twice in the same document
        #
        # BAD:
        #     for token in tokens:
        #         doc_freq[token] += 1     ← counts occurrences, not documents
        #
        # GOOD:
        #     for token in set(tokens):    ← deduplicate per doc first
        #         doc_freq[token] += 1

        raw_doc_freq: dict[str, int] = {}

        for tokens in corpus.values():
            for term in set(tokens):          # set → count doc once per term
                raw_doc_freq[term] = raw_doc_freq.get(term, 0) + 1

        logger.info(f"Raw vocabulary size: {len(raw_doc_freq)} terms")

        # ── Step 2: apply min_df / max_df filters ─────────────────────
        # min_df: drop terms too rare to generalize  (likely noise/typos)
        # max_df: drop terms too common to discriminate (like stopwords that slipped through)
        #
        # max_df is a float (proportion) → convert to absolute count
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
        # Why most common and not highest IDF?
        #   At vocabulary building time we don't have TF-IDF yet.
        #   DF is the best proxy available. Rare terms filtered by min_df anyway.

        if len(filtered) > self._cfg.max_features:
            filtered = dict(
                sorted(filtered.items(), key=lambda x: x[1], reverse=True)[: self._cfg.max_features]
            )
            logger.info(f"Capped at max_features={self._cfg.max_features}")

        # ── Step 4: assign stable integer IDs ─────────────────────────
        # sorted() → same corpus always produces same term→ID mapping
        # Without sorting, dict ordering is insertion-order (Python 3.7+)
        # but insertion order depends on corpus iteration → not guaranteed stable
        # across different runs if corpus loading order changes.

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