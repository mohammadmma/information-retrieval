from dataclasses import dataclass, field
from collections import Counter
from src.vectorization.vocabulary import Vocabulary
from abc import ABC, abstractmethod
import logging
logger = logging.getLogger(__name__)


@dataclass
class PostingList:
    """
    postings = [(doc_id1, tf1), (doc_id2, tf2), ...]
    """
    postings: list[tuple[int, int]] = field(default_factory=list)

    def __len__(self):
        return len(self.postings)

    def get_tf(self, doc_id):
        doc_index = self.doc_ids.index(doc_id)
        return self.postings[doc_index][1]

    @property
    def doc_ids(self) -> list[int]:
        return [doc_id for doc_id, _ in self.postings] if self.postings else []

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
        return self.index.get(term).posting_list
    
    def get_docs(self, term: str) -> list[int]:
        """
        All document IDs containing this term.
        Returns empty list for unknown terms.
        """
        return self.get_postings(term).doc_ids
    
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
    
    
    

class IndexerInterface(ABC):
    @abstractmethod
    def build(self, corpus: dict[int, list[str]]) -> InvertedIndex:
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
                    list(tuple(posting.items()))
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

    def __init__(self):
        self._vocab: Vocabulary | None = None

    def build(self, corpus: dict[int, list[str]], vocabulary: Vocabulary) -> InvertedIndex:
        if not corpus:
            raise ValueError("Cannot build inverted index from empty corpus")
        if not vocabulary:
            raise ValueError("Cannot build vocabulary aware inverted index from empty vocabulary")
        self._vocab = vocabulary

        
        accumulator = {}

        for doc_id, terms in corpus.items():
            counter = Counter(terms)
            for term, term_freq in counter.items():
                if term not in self._vocab:
                    continue
                if term not in accumulator:
                    accumulator[term] = {}
                accumulator[term][doc_id] = term_freq
        
        index = {
            term: TermDictionary(
                len(posting), PostingList(
                    list(tuple(posting.items()))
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