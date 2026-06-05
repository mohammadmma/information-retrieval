"""
main.py — Entry point. Wires every module together.

Responsibility: orchestration only.
    - No business logic here
    - No math here
    - No I/O formatting here
    - Just: load → preprocess → vectorize → index → retrieve → evaluate → save

Reading this file should give anyone an immediate understanding
of the full IR pipeline without knowing any implementation details.
That's the Facade pattern paying off.
"""

import logging
from pathlib import Path

from config import default_config
from src.utils.logger import setup_logging
from src.utils.io import load_corpus, save_json

from src.preprocessing.pipeline import PipelineBuilder
from src.vectorization.vectorizer import IRVectorizer
from src.indexing.indexer import get_indexer
from src.indexing.index_writer import IndexWriter
from src.retrieval.retriever import Retriever
from src.evaluation.metrics import GroundTruthLoader, Evaluator

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  Pipeline steps — each is one clear responsibility
#  Functions here are pure orchestration — they call module APIs, nothing else.
# ─────────────────────────────────────────────────────────────────────────────

def step_load(cfg):
    """Load raw train and test corpora from disk."""
    logger.info("=" * 60)
    logger.info("STEP 1 — Load corpora")
    logger.info("=" * 60)

    train_corpus = load_corpus(cfg.paths.train_dir)
    test_corpus  = load_corpus(cfg.paths.test_dir)

    logger.info(f"Train: {len(train_corpus)} documents")
    logger.info(f"Test:  {len(test_corpus)} documents")

    return train_corpus, test_corpus


def step_preprocess(train_corpus, test_corpus):
    """Run preprocessing pipeline on train and test corpora."""
    logger.info("=" * 60)
    logger.info("STEP 2 — Preprocessing")
    logger.info("=" * 60)

    pipeline = (
        PipelineBuilder().build()
    )

    train_result = pipeline.run(train_corpus.documents)
    test_result  = pipeline.run(test_corpus.documents)

    logger.info(f"Train: {train_result.total_documents} docs | "
                f"{train_result.total_tokens} tokens | "
                f"{len(train_result.vocab_hint)} unique terms")
    logger.info(f"Test:  {test_result.total_documents} docs | "
                f"{test_result.total_tokens} tokens")

    return pipeline, train_result, test_result


def step_vectorize(train_result, test_result):
    """Build vocabulary, compute TF-IDF, extract keywords."""
    logger.info("=" * 60)
    logger.info("STEP 3 — Vectorization + Keyword Extraction")
    logger.info("=" * 60)

    ir_vectorizer = IRVectorizer()

    # fit on train → transform train and test
    # IDF established from train only — no leakage
    train_keywords = ir_vectorizer.fit_transform(train_result)
    test_keywords  = ir_vectorizer.transform(test_result)

    logger.info(f"Vocabulary size: {len(train_keywords.vocabulary)}")
    logger.info(f"Avg keywords/doc (train): "
                f"{train_keywords.avg_keywords_per_doc:.1f}")
    logger.info(f"Avg keywords/doc (test):  "
                f"{test_keywords.avg_keywords_per_doc:.1f}")

    return train_keywords, test_keywords


def step_index(train_result, train_keywords):
    """Build inverted index from train corpus using shared vocabulary."""
    logger.info("=" * 60)
    logger.info("STEP 4 — Inverted Index")
    logger.info("=" * 60)

    # vocabulary-aware: only index terms that survived vocab filtering
    index = get_indexer("vocabulary_inverted_index").build(
        corpus     = train_result.corpus,
        vocabulary = train_keywords.vocabulary,
    )

    logger.info(f"Index built | "
                f"{index.vocabulary_size} terms | "
                f"{index.total_documents} documents")

    # human-readable text output (assignment requirement)
    IndexWriter().write(
        index = index,
        path  = default_config.paths.data_processed / "inverted_index.txt",
    )

    # machine-readable for persistence
    index.save(default_config.paths.data_processed / "inverted_index.json")

    return index


def step_retrieve(index, test_keywords, k_values):
    """Retrieve top-k train documents for each test query."""
    logger.info("=" * 60)
    logger.info("STEP 5 — Retrieval")
    logger.info("=" * 60)

    # k = max k_value — retriever fetches enough, evaluator slices at each k
    max_k = max(k_values)

    retriever = Retriever(
        index   = index,
        k       = max_k,
        scoring = "cosine",
    )

    # each test doc's keywords become its query
    test_queries = {
        doc_id: kw.terms_scores
        for doc_id, kw in test_keywords.keywords.items()
    }

    retrieval_results = retriever.retrieve_batch(test_queries)

    empty = sum(1 for r in retrieval_results.values() if r.total_retrieved == 0)
    logger.info(f"Retrieved for {len(retrieval_results)} queries | "
                f"empty: {empty}")

    return retrieval_results


def step_evaluate(retrieval_results, train_corpus, test_corpus, k_values):
    """Compute Precision@k, Recall@k, F1@k across all test queries."""
    logger.info("=" * 60)
    logger.info("STEP 6 — Evaluation")
    logger.info("=" * 60)
    project_root = Path(__file__).resolve().parent.parent
    gt_loader = GroundTruthLoader(
        gt_directory    = project_root / "Yelp_Dataset" / "test_gt",
        corpus_map      = train_corpus.filename_to_docid,
        test_corpus_map = test_corpus.filename_to_docid,
    )

    evaluator = Evaluator(ground_truth_loader=gt_loader)

    report = evaluator.evaluate(
        retrieval_results = retrieval_results,
        k_values          = k_values,
    )

    return report


def step_save(train_keywords, test_keywords, report):
    """Persist all outputs to disk."""
    logger.info("=" * 60)
    logger.info("STEP 7 — Saving outputs")
    logger.info("=" * 60)

    processed = default_config.paths.data_processed

    # vocabulary
    train_keywords.vocabulary.save_vocabulary(
        default_config.paths.vocab_output
    )

    # keywords
    train_keywords.save(processed / "train_keywords.json")
    test_keywords.save(processed / "test_keywords.json")

    # evaluation report
    report.save(processed / "evaluation_report.json")

    logger.info("All outputs saved")


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── logging ───────────────────────────────────────────────────────
    setup_logging(
        level    = "INFO",
        log_file = default_config.paths.root / "logs" / "run.log",
    )

    logger.info("IR Pipeline started")
    logger.info(f"Project root: {default_config.paths.root}")

    # ── k values for evaluation ───────────────────────────────────────
    # evaluate at multiple k — gives full picture of system behavior
    k_values = [1, 5, 10, 20]

    # ── pipeline ──────────────────────────────────────────────────────
    train_corpus, test_corpus = step_load(default_config)

    pipeline, train_result, test_result = step_preprocess(
        train_corpus,
        test_corpus,
    )

    train_keywords, test_keywords = step_vectorize(
        train_result,
        test_result,
    )

    index = step_index(
        train_result   = train_result,
        train_keywords = train_keywords,
    )

    retrieval_results = step_retrieve(
        index         = index,
        test_keywords = test_keywords,
        k_values      = k_values,
    )

    report = step_evaluate(
        retrieval_results = retrieval_results,
        train_corpus      = train_corpus,
        test_corpus       = test_corpus,
        k_values          = k_values,
    )

    step_save(
        train_keywords = train_keywords,
        test_keywords  = test_keywords,
        report         = report,
    )

    logger.info("IR Pipeline complete")


if __name__ == "__main__":
    main()