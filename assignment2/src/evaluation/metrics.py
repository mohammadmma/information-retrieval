"""
evaluation/metrics.py

Responsibility: compute Precision@k, Recall@k, F1@k for retrieval results.

Input:
    RetrievalResult     ← from retriever.py
    relevant docs       ← loaded from test_gt/ directory

Design:
- MetricScore         : result container for one query's metrics  (dataclass)
- EvaluationReport    : aggregated results across all queries     (dataclass)
- MetricsCalculator   : computes per-query metrics               (SRP)
- Evaluator           : orchestrates full evaluation             (Facade)
- GroundTruthLoader   : loads test_gt/ files                     (SRP — I/O separated)
"""

import math
import logging
from dataclasses import dataclass, field
from pathlib import Path
from collections import defaultdict

from src.retrieval.retriever import RetrievalResult
from src.utils.io import save_json

logger = logging.getLogger(__name__)


# ── Result containers ─────────────────────────────────────────────────────────

@dataclass
class MetricScore:
    """
    Metrics for ONE query at ONE value of k.

    query_id:   test document ID
    k:          cutoff used
    precision:  P@k
    recall:     R@k
    f1:         F1@k
    retrieved:  how many docs retrieved (may be < k if index small)
    relevant:   how many truly relevant docs exist
    hits:       how many of retrieved_k are relevant (|retrieved ∩ relevant|)
    """
    query_id:  int
    k:         int
    precision: float
    recall:    float
    f1:        float
    retrieved: int
    relevant:  int
    hits:      int

    def as_dict(self) -> dict:
        return {
            "query_id":  self.query_id,
            "k":         self.k,
            "precision": round(self.precision, 4),
            "recall":    round(self.recall,    4),
            "f1":        round(self.f1,        4),
            "hits":      self.hits,
            "retrieved": self.retrieved,
            "relevant":  self.relevant,
        }


@dataclass
class EvaluationReport:
    """
    Aggregated evaluation across ALL queries at ALL k values.

    per_query:   { query_id → { k → MetricScore } }
    macro_avg:   { k → { "precision": float, "recall": float, "f1": float } }
                 averaged across all queries — the headline number

    Why store per_query AND macro_avg?
        macro_avg → headline numbers for the report
        per_query → diagnose which queries failed / succeeded
                    essential for understanding model behavior
    """
    per_query:  dict[int, dict[int, MetricScore]]      = field(default_factory=dict)
    macro_avg:  dict[int, dict[str, float]]            = field(default_factory=dict)
    k_values:   list[int]                              = field(default_factory=list)

    def get_macro(self, k: int) -> dict[str, float] | None:
        return self.macro_avg.get(k)

    def best_f1_k(self) -> tuple[int, float]:
        """
        Which k gives the best macro F1?
        Useful for reporting: 'our system performs best at k=X'
        """
        if not self.macro_avg:
            return 0, 0.0
        best_k = max(
            self.macro_avg,
            key=lambda k: self.macro_avg[k]["f1"]
        )
        return best_k, self.macro_avg[best_k]["f1"]

    def save(self, path: Path) -> None:
        data = {
            "macro_averages": {
                str(k): scores
                for k, scores in self.macro_avg.items()
            },
            "per_query": {
                str(qid): {
                    str(k): score.as_dict()
                    for k, score in k_scores.items()
                }
                for qid, k_scores in self.per_query.items()
            }
        }
        save_json(data, path)
        logger.info(f"Evaluation report saved → {path}")

    def print_summary(self) -> None:
        """
        Print a clean summary table to stdout.
        Useful in notebook / main.py for quick inspection.
        """
        print("\n" + "=" * 52)
        print(f"{'EVALUATION SUMMARY':^52}")
        print("=" * 52)
        print(f"{'k':<6} {'P@k':>10} {'R@k':>10} {'F1@k':>10}")
        print("-" * 52)
        for k in sorted(self.macro_avg.keys()):
            scores = self.macro_avg[k]
            print(
                f"{k:<6} "
                f"{scores['precision']:>10.4f} "
                f"{scores['recall']:>10.4f} "
                f"{scores['f1']:>10.4f}"
            )
        best_k, best_f1 = self.best_f1_k()
        print("=" * 52)
        print(f"Best F1: {best_f1:.4f} at k={best_k}")
        print("=" * 52 + "\n")


# ── Ground truth loader ───────────────────────────────────────────────────────

class GroundTruthLoader:
    """
    Loads relevant document sets from test_gt/ directory.

    Your ground truth structure:
        test_gt/
            A3JkvbPfbAAwJn0AgyyzNw_ref   ← one file per test doc
            fD2uMivSXklxQNO9mK3IBQ_ref

    Each file contains the filenames (or IDs) of relevant train documents.

    Separated from MetricsCalculator (SRP):
        Loader  → knows about file format and directory structure
        Calculator → knows about metric math
        Changing file format → change only Loader
    """

    def __init__(
        self,
        gt_directory:      Path,
        corpus_map:        dict[str, int],   # filename → docID (from load_corpus)
        test_corpus_map:   dict[str, int],   # test filename → test docID
    ):
        self._gt_dir          = Path(gt_directory)
        self._corpus_map      = corpus_map        # train filename → train docID
        self._test_corpus_map = test_corpus_map   # test filename  → test docID

    def load_all(self) -> dict[int, set[int]]:
        """
        Load ground truth for all test documents.

        Returns:
            { test_doc_id → set of relevant train doc_ids }

        File naming convention:
            test file:  A3JkvbPfbAAwJn0AgyyzNw.txt
            gt file:    A3JkvbPfbAAwJn0AgyyzNw_ref
            (strip .txt, append _ref)
        """
        ground_truth: dict[int, set[int]] = {}

        for test_filename, test_doc_id in self._test_corpus_map.items():
            # derive gt filename from test filename
            stem    = test_filename.replace(".txt", "")
            gt_file = self._gt_dir / f"{stem}_ref"
            # gt_file = Path(f'self._gt_dir / {stem}_ref')
            logger.error(f"DEBUG: Python is looking for this absolute path: {gt_file.resolve()}")

            if not gt_file.exists():
                logger.warning(
                    f"No ground truth file for test doc {test_doc_id} "
                    f"({test_filename}) — skipping"
                )
                continue

            relevant_ids = self._load_single(gt_file)
            ground_truth[test_doc_id] = relevant_ids

        logger.info(
            f"Ground truth loaded | "
            f"{len(ground_truth)} test docs | "
            f"avg relevant: "
            f"{sum(len(r) for r in ground_truth.values()) / max(len(ground_truth), 1):.1f}"
        )
        return ground_truth

    def _load_single(self, gt_file: Path) -> set[int]:
        """
        Parse one _ref file → set of relevant train docIDs.

        Handles the format:
            Top 10 Similar Reference Documents:       ← header, skip
            Document: filename.txt\tSimilarity Score: 0.353  ← parse this
            (blank lines)                             ← skip

        Similarity score deliberately ignored — binary relevance model.

        Robust to:
            - Header line variations
            - Blank lines
            - Filenames not found in train corpus (filtered during preprocessing)
            - Tab vs multiple spaces as separator
        """
        relevant_ids: set[int] = set()

        with open(gt_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()

                # skip blank lines and header
                if not line or line.startswith("Top"):
                    continue

                # parse: "Document: filename.txt\tSimilarity Score: 0.353"
                filename = self._parse_document_line(line)
                if filename is None:
                    continue

                # map filename → train docID
                doc_id = (
                    self._corpus_map.get(filename) or
                    self._corpus_map.get(filename + ".txt")
                )

                if doc_id is None:
                    logger.debug(
                        f"'{filename}' in {gt_file.name} "
                        f"not found in train corpus — skipped"
                    )
                    continue

                relevant_ids.add(doc_id)

        if not relevant_ids:
            logger.warning(f"No relevant docs parsed from {gt_file.name}")

        return relevant_ids

    def _parse_document_line(self, line: str) -> str | None:
        """
        Extract filename from one document line.

        Format: "Document: sjZ74I9IjBKYtsENPCtI6A.txt\tSimilarity Score: 0.353"

        Why a separate method?
            SRP — parsing one line is its own concern.
            Testable independently from file I/O.
            If format changes → change only this method.

        Returns:
            filename string if parse succeeds, None otherwise

        BAD — inline parsing with magic indices:
            parts = line.split()
            filename = parts[1]    ← breaks if format changes

        GOOD — explicit parsing with validation:
            check prefix, split on tab, extract first part
        """
        # must start with "Document:"
        if not line.startswith("Document:"):
            logger.debug(f"Unexpected line format — skipped: '{line[:50]}'")
            return None

        # "Document: filename.txt\tSimilarity Score: 0.353"
        # split on tab → ["Document: filename.txt", "Similarity Score: 0.353"]
        parts = line.split("\t")
        doc_part = parts[0].strip()   # "Document: filename.txt"

        # extract filename after "Document: "
        filename = doc_part.replace("Document:", "").strip()

        if not filename:
            logger.warning(f"Empty filename parsed from: '{line[:50]}'")
            return None

        return filename


# ── Metrics calculator ────────────────────────────────────────────────────────

class MetricsCalculator:
    """
    Computes P@k, R@k, F1@k for a single query.

    Pure math — no I/O, no index access.
    Input: retrieved list + relevant set → output: MetricScore

    Why not compute all k values at once in one call?
        Caller specifies which k values to evaluate.
        Computing for k=[1,5,10,20] in one pass is more efficient
        than calling four times — we sort once and slice.

    BAD — separate call per k:
        calc.compute(result, relevant, k=5)
        calc.compute(result, relevant, k=10)   ← re-sorts ranking twice

    GOOD — all k values in one call:
        calc.compute_at_k_values(result, relevant, k_values=[5, 10])
    """

    def compute(
        self,
        result:   RetrievalResult,
        relevant: set[int],
        k:        int,
    ) -> MetricScore:
        """
        Compute P@k, R@k, F1@k for one query at one k.

        Args:
            result:   RetrievalResult from Retriever.retrieve()
            relevant: set of truly relevant train doc IDs (from ground truth)
            k:        cutoff

        Returns:
            MetricScore
        """
        # top-k retrieved doc IDs
        retrieved_k = set(result.top_k_doc_ids(k))

        # |retrieved_k ∩ relevant|
        hits = len(retrieved_k & relevant)

        # edge cases — explicit and documented
        # retrieved might be < k if index has fewer candidates
        actual_retrieved = len(retrieved_k)

        precision = hits / k if k > 0 else 0.0
        # NOTE: precision denominator is ALWAYS k, not actual_retrieved
        # This penalizes the system for not finding k results.
        # If you retrieved only 3 docs for k=10 → P@10 uses 10 as denominator.

        recall = hits / len(relevant) if relevant else 0.0
        # If no relevant docs exist → recall undefined → 0.0
        # This shouldn't happen if ground truth is complete.

        f1 = (
            2 * (precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        # harmonic mean undefined when both are 0 → return 0.0

        return MetricScore(
            query_id  = result.query_id,
            k         = k,
            precision = precision,
            recall    = recall,
            f1        = f1,
            retrieved = actual_retrieved,
            relevant  = len(relevant),
            hits      = hits,
        )

    def compute_at_k_values(
        self,
        result:   RetrievalResult,
        relevant: set[int],
        k_values: list[int],
    ) -> dict[int, MetricScore]:
        """
        Compute metrics at multiple k values in one pass.

        Returns:
            { k → MetricScore }
        """
        return {
            k: self.compute(result, relevant, k)
            for k in k_values
        }


# ── Evaluator — orchestrator ──────────────────────────────────────────────────

class Evaluator:
    """
    Facade over GroundTruthLoader + MetricsCalculator.

    Orchestrates full evaluation:
        1. Load ground truth
        2. For each query: compute metrics at all k values
        3. Macro-average across queries
        4. Return EvaluationReport

    Caller provides:
        retrieval_results → from Retriever.retrieve_batch()
        k_values          → which k values to evaluate (e.g. [1, 5, 10, 20])
    """

    def __init__(self, ground_truth_loader: GroundTruthLoader):
        self._loader     = ground_truth_loader
        self._calculator = MetricsCalculator()

    def evaluate(
        self,
        retrieval_results: dict[int, RetrievalResult],
        k_values:          list[int] = None,
    ) -> EvaluationReport:
        """
        Run full evaluation over all queries.

        Args:
            retrieval_results: { test_doc_id → RetrievalResult }
            k_values:          list of k cutoffs to evaluate
                               default: [1, 5, 10, 20]

        Returns:
            EvaluationReport with per-query and macro-averaged metrics
        """
        if k_values is None:
            k_values = [1, 5, 10, 20]

        logger.info(
            f"Evaluation started | "
            f"{len(retrieval_results)} queries | "
            f"k values: {k_values}"
        )

        # load ground truth once
        ground_truth = self._loader.load_all()

        per_query: dict[int, dict[int, MetricScore]] = {}

        # accumulate scores per k for macro averaging
        accumulated: dict[int, dict[str, list[float]]] = {
            k: {"precision": [], "recall": [], "f1": []}
            for k in k_values
        }

        for query_id, result in retrieval_results.items():

            relevant = ground_truth.get(query_id, set())

            if not relevant:
                logger.warning(
                    f"No ground truth for query {query_id} — excluded from averages"
                )
                continue

            # compute metrics at all k values for this query
            scores = self._calculator.compute_at_k_values(
                result   = result,
                relevant = relevant,
                k_values = k_values,
            )

            per_query[query_id] = scores

            # accumulate for macro average
            for k, score in scores.items():
                accumulated[k]["precision"].append(score.precision)
                accumulated[k]["recall"].append(score.recall)
                accumulated[k]["f1"].append(score.f1)

        # compute macro averages
        macro_avg = self._compute_macro(accumulated)

        report = EvaluationReport(
            per_query = per_query,
            macro_avg = macro_avg,
            k_values  = k_values,
        )

        logger.info(
            f"Evaluation complete | "
            f"{len(per_query)} queries evaluated"
        )
        report.print_summary()
        return report

    def _compute_macro(
        self,
        accumulated: dict[int, dict[str, list[float]]],
    ) -> dict[int, dict[str, float]]:
        """
        Macro average — mean of per-query metrics.

        BAD — micro average (wrong for IR):
            total_hits / total_retrieved   ← dominated by high-relevant queries

        GOOD — macro average:
            mean(P@k per query)            ← each query contributes equally
        """
        macro: dict[int, dict[str, float]] = {}

        for k, metric_lists in accumulated.items():
            n = len(metric_lists["precision"])
            if n == 0:
                macro[k] = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "n_queries": 0}
                continue

            macro[k] = {
                "precision": sum(metric_lists["precision"]) / n,
                "recall":    sum(metric_lists["recall"])    / n,
                "f1":        sum(metric_lists["f1"])        / n,
                "n_queries": n,
            }

        return macro