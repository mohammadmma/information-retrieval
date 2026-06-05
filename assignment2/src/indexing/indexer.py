from dataclasses import dataclass, field
from pathlib import Path
from collections import Counter
from src.vectorization.vocabulary import Vocabulary
from abc import ABC, abstractmethod
import logging
logger = logging.getLogger(__name__)


@dataclass
class PostingList:
    """
    postings = {doc_id: tf, doc_id: tf, ...}
    """
    postings: dict[int, int] = field(default_factory=dict)

    def __len__(self):
        return len(self.postings)

    def get_tf(self, doc_id):
        return self.postings.get(doc_id)

    def get_doc_ids(self) -> list[int]:
        doc_ids = []
        if self.postings:
            for doc_id, _ in self.postings.items():
                doc_ids.append(doc_id)
            return doc_ids
        else:
            return []
        # return [doc_id for doc_id, _ in self.postings.items()] if self.postings else []

@dataclass
class TermDictionary:
    df: int
    posting_list: PostingList

@dataclass
class InvertedIndex:
    """
    index = {
            "term1": TermDictionary,
            "term2": TermDictionary,
            ...
        }
    
    total_documents = N
    """
    index: dict[str, TermDictionary]
    total_documents: int = 0

    def __contains__(self, term: str) -> bool:
        return term in self.index

    def __len__(self) -> int:
        return len(self.index)
    
    def get_postings(self, term: str) -> PostingList | None:
        entry = self.index.get(term)
        return entry.posting_list if entry else None
    
    def get_docs(self, term: str) -> list[int]:
        """
        All document IDs containing this term.
        Returns empty list for unknown terms.
        """
        posting = self.get_postings(term)
        return posting.get_doc_ids()
    
    def get_tf(self, term: str, doc_id: int) -> int:
        """
        Raw TF of a term in a specific document.
        Returns 0 if term not in doc or term not in index.
        """
        posting = self.get_postings(term)
        return posting.get_tf(doc_id) if posting else 0
    def get_df(self, term: str) -> int:
        term_dict = self.index.get(term)
        return term_dict.df if term_dict else 0
    
    def sort_by_df(self, terms: list[str]) -> list[str]:
        known = [term for term in terms if term in self.index]
        unknown = [term for term in terms if term not in self.index]

        sorted_known = sorted(known, key=lambda term: self.get_df(term))

        if unknown:
            logger.debug(f"OOV query terms (skipped): {unknown}")

        return sorted_known  # unknown terms produce no postings — safe to drop
    
    def search(
        self,
        query_terms: list[str],
        sort_by_df:  bool = True,
    ) -> set[int]:
        terms = (
            self.sort_by_df(query_terms)
            if sort_by_df
            else [term for term in query_terms if term in self.index]
        )
        candidates: set[int] = set()
        for term in terms:
            posting = self.get_postings(term)
            if posting:
                candidates |= set(posting.get_doc_ids())

        logger.debug(
            f"Search | {len(query_terms)} terms → "
            f"{len(candidates)} candidates"
        )
        return candidates
    
    # ── statistics ────────────────────────────────────────────────────

    @property
    def vocabulary_size(self) -> int:
        return len(self.index)
    
    # ── persistence ───────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        pass

    @classmethod
    def load(cls, path: Path) -> "InvertedIndex":
        pass
    
    

class IndexerInterface(ABC):
    @abstractmethod
    def build(self, corpus: dict[int, list[str]], **kwargs) -> InvertedIndex:
        ...

class CorpusIndexBuilder(IndexerInterface):

    def build(self, corpus: dict[int, list[str]]) -> InvertedIndex:
        if not corpus:
            raise ValueError("Cannot build inverted index from empty corpus")
        
        accumulator = {}

        for doc_id, terms in corpus.items():
            counter = Counter(terms)
            for term, term_freq in counter.items():
                if term not in accumulator:
                    accumulator[term] = {}
                accumulator[term][doc_id] = term_freq
        
        index = {
            term: TermDictionary(
                len(posting), PostingList(
                    posting
                )
            )
            for term, posting in accumulator.items()
        }

        index = dict(sorted(index.items()))

        inverted_index = InvertedIndex(
            index           = index,
            total_documents = len(corpus),
        )

        return inverted_index
    
class VocabularyAwareIndexBuilder(IndexerInterface):

    def build(self, corpus: dict[int, list[str]], vocabulary: Vocabulary) -> InvertedIndex:
        if not corpus:
            raise ValueError("Cannot build inverted index from empty corpus")
        if not vocabulary:
            raise ValueError("Cannot build vocabulary aware inverted index from empty vocabulary")

        
        accumulator = {}

        for doc_id, terms in corpus.items():
            counter = Counter(terms)
            for term, term_freq in counter.items():
                if term not in vocabulary:
                    continue
                if term not in accumulator:
                    accumulator[term] = {}
                accumulator[term][doc_id] = term_freq
        
        index = {
            term: TermDictionary(
                len(posting), PostingList(
                    posting
                )
            )
            for term, posting in accumulator.items()
        }
        index = dict(sorted(index.items()))

        inverted_index = InvertedIndex(
            index           = index,
            total_documents = len(corpus),
        )

        return inverted_index
        


_INDEXER_STRATEGY = {
    'corpus_inverted_index': CorpusIndexBuilder,
    'vocabulary_inverted_index': VocabularyAwareIndexBuilder,
}
def get_indexer(strategy: str = "corpus_inverted_index") -> IndexerInterface:
    indexer = _INDEXER_STRATEGY[strategy]

    return indexer()