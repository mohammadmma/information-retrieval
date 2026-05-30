"""
utils/io.py — File I/O utilities for the IR project.

Design decisions:
- All functions are pure (no side effects beyond reading/writing files)
- Uses pathlib.Path throughout — not raw strings
- Raises descriptive exceptions instead of silently returning None
- Logging instead of print() — production-grade habit
- Each function does ONE thing (Single Responsibility Principle)
"""

import json
import logging
from pathlib import Path
from dataclasses import dataclass

logger = logging.getLogger(__name__)
# __name__ means the log messages will be tagged "utils.io" automatically
# so you always know which module produced a log line.


# ─────────────────────────────────────────────
#  Text file reading
# ─────────────────────────────────────────────

def read_text_file(path: Path) -> str:
    """
    Read an entire text file and return its content as a single string.

    Args:
        path: Path to the file.

    Returns:
        File content as a string.

    Raises:
        FileNotFoundError: if the file does not exist.
        IOError: if the file cannot be read.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    logger.info(f"Reading file: {path}")

    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    logger.debug(f"Read {len(content)} characters from {path.name}")
    return content


def read_lines(path: Path, skip_empty: bool = True) -> list[str]:
    """
    Read a file and return a list of lines.

    Args:
        path: Path to the file.
        skip_empty: If True (default), blank lines are excluded.

    Returns:
        List of stripped lines.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    logger.info(f"Reading lines from: {path}")

    with open(path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f]

    if skip_empty:
        lines = [line for line in lines if line]

    logger.debug(f"Loaded {len(lines)} lines from {path.name}")
    return lines


# ─────────────────────────────────────────────
#  Stopwords
# ─────────────────────────────────────────────

def load_stopwords(path: Path) -> frozenset[str]:
    """
    Load a stopword list (one word per line) and return a frozenset.

    Why frozenset and not list?
    - Membership check  →  "word" in stopwords
    - list:      O(n)   — scans every element
    - frozenset: O(1)   — hash lookup
    For a vocabulary of 10,000 tokens and 500 stopwords, this is a 500x speedup
    on the inner loop of your preprocessor.

    Why frozenset over set?
    - frozenset is immutable — nobody can accidentally .add() to it later.

    BAD:
        stopwords = read_lines(path)           # list — slow lookups
        if token in stopwords: ...             # O(n) every time

    GOOD:
        stopwords = load_stopwords(path)       # frozenset — O(1) every time
        if token in stopwords: ...
    """
    lines = read_lines(path, skip_empty=True)
    stopwords = frozenset(word.lower() for word in lines)
    logger.info(f"Loaded {len(stopwords)} stopwords from {path.name}")
    return stopwords


# ─────────────────────────────────────────────
#  Corpus loading
# ─────────────────────────────────────────────
@dataclass
class Corpus:
    """
    Holds both the content and the ID↔filename mapping together.

    Fields:
        documents: dict[int, str | list[str]]   # docID → raw content
        docid_to_filename: dict[int, str] # docID → original filename
        filename_to_docid: dict[str, int] # reverse lookup
    """
    documents: dict[int, str | list[str]]         # docID → raw content
    docid_to_filename: dict[int, str] # docID → original filename
    filename_to_docid: dict[str, int] # reverse lookup

    def __len__(self):
        return len(self.documents)


def load_corpus(directory: Path) -> Corpus:
    """
    Load all .txt files in a directory.
    Assigns a stable integer docID to each file (sorted order).

    Returns:
        Corpus object containing documents and both lookup maps.
    """
    files = sorted(directory.glob("*.txt"))  # sorted → stable IDs across runs

    if not files:
        raise FileNotFoundError(f"No .txt files found in {directory}")

    documents = {}
    docid_to_filename = {}
    filename_to_docid = {}

    for doc_id, file in enumerate(files, start=1):  # enumerate gives you 1,2,3...
        content = read_text_file(file)
        documents[doc_id] = content
        docid_to_filename[doc_id] = file.name
        filename_to_docid[file.name] = doc_id

    logger.info(f"Loaded {len(documents)} documents from {directory.name}")

    return Corpus(
        documents=documents,
        docid_to_filename=docid_to_filename,
        filename_to_docid=filename_to_docid,
    )


# ─────────────────────────────────────────────
#  JSON persistence (for saving vocabulary / TF-IDF results / corpus mapping)
# ─────────────────────────────────────────────

def save_json(data: dict | list, path: Path, indent: int = 2) -> None:
    """
    Save a Python dict or list as a JSON file.
    Creates parent directories automatically if they don't exist.

    Args:
        data:   The object to serialize.
        path:   Destination file path.
        indent: Pretty-print indentation level (default 2).
    """
    path = Path(path)
    
    try:
        ensure_dir(path.parent)
    except Exception as e:
        raise ValueError(f'Exception occurred during directory creation: {e}')

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)
        # ensure_ascii=False → preserves non-ASCII chars (important for multilingual text)

    logger.info(f"Saved JSON to: {path}")


def load_json(path: Path) -> dict | list:
    """
    Load a JSON file and return the parsed Python object.

    Raises:
        FileNotFoundError: if the file doesn't exist.
        json.JSONDecodeError: if the file is not valid JSON (re-raised with context).
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as e:
            raise json.JSONDecodeError(
                f"Invalid JSON in {path}: {e.msg}", e.doc, e.pos
            )

    logger.debug(f"Loaded JSON from: {path}")
    return data


def save_corpus_map(corpus: Corpus, path: Path) -> None:
    """
    Persist the docID↔filename mapping to disk.
    The actual content is NOT saved here — it gets saved
    after preprocessing as processed tokens, not raw text.
    """
    data = {
        "docid_to_filename": corpus.docid_to_filename,
        "filename_to_docid": corpus.filename_to_docid,
        "total_documents": len(corpus)
    }
    save_json(data, path)


# ─────────────────────────────────────────────
#  Directory helpers
# ─────────────────────────────────────────────

def ensure_dir(path: Path) -> Path:
    """
    Create a directory (and all parents) if it doesn't already exist.
    Returns the path for fluent chaining:

        output_path = ensure_dir(config.paths.data_processed) / "result.json"
    """
    path = Path(path)
    try:
        path.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        raise OSError(f"Failed to create directory {path}: {e}")
    return path