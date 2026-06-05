"""
indexing/index_writer.py

Responsibility: write human-readable text representation of the inverted index.

Output format (from assignment):
    token1: df1
    DocID4:tf4
    DocID12:tf12
    ------------------------
    token2: df2
    ...

SRP: InvertedIndex owns the DATA.
     IndexWriter owns the DISPLAY FORMAT.
     Changing the output format → change only this file.
"""

import logging
from pathlib import Path
from src.utils.io import ensure_dir
from src.indexing.indexer import InvertedIndex

logger = logging.getLogger(__name__)

SEPARATOR = "-" * 24

class IndexWriter:
    """
    Writes the inverted index to a human-readable text file.

    Why a class and not a function?
        Format details (separator, header, encoding) are configuration.
        A class holds that config cleanly without polluting function signatures.

    BAD — format logic inside InvertedIndex:
        index.write_text(path)     ← display concern inside data class

    GOOD — separate writer:
        IndexWriter().write(index, path)
    """

    def write(self, index: InvertedIndex, path: Path) -> None:
        """
        Write full index text representation to disk.

        Args:
            index: built InvertedIndex
            path:  output file path (.txt)
        """
        path = Path(path)
        try:
            ensure_dir(path.parent)
        except Exception as e:
            raise ValueError(f'Exception occurred during directory creation: {e}')

        logger.info(f"Writing index text | {len(index)} terms → {path}")

        with open(path, "w", encoding="utf-8") as f:

            # header
            f.write(f"INVERTED INDEX\n")
            f.write(f"Total documents : {index.total_documents}\n")
            f.write(f"Vocabulary size : {len(index)}\n")
            f.write(f"{SEPARATOR}\n\n")

            # one block per term — alphabetically sorted (guaranteed by builder)
            for term, term_dict in index.index.items():
                # term line: "machine: 450"
                f.write(f"{term}: {term_dict.df}\n")

                # one posting per line: "DocID42:3"
                for doc_id in term_dict.posting_list.get_doc_ids():   # doc_ids already sorted
                    tf = term_dict.posting_list.get_tf(doc_id)
                    f.write(f"DocID={doc_id}: TF={tf}\n")

                f.write(f"\n{SEPARATOR}\n")

        logger.info("Index text written successfully")

    def write_term(self, index: InvertedIndex, term: str, path: Path) -> None:
        """
        Write a single term's posting list — useful for debugging.

        Usage:
            writer.write_term(index, "machine", Path("debug_machine.txt"))
        """
        posting = index.get_postings(term)

        if posting is None:
            logger.warning(f"Term '{term}' not found in index")
            return

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            f.write(f"{term}: {posting.df}\n")
            for doc_id in posting.doc_ids:
                f.write(f"DocID{doc_id}:{posting.get_tf(doc_id)}\n")
            f.write(f"{SEPARATOR}\n")

        logger.info(f"Term '{term}' written → {path}")