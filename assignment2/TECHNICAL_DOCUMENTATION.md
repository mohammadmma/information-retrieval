# Assignment 2: Complete Technical Documentation

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Module Breakdown](#module-breakdown)
3. [Classes & Entities](#classes--entities)
4. [Design Patterns](#design-patterns)
5. [Data Flow](#data-flow)
6. [API Reference](#api-reference)
7. [Implementation Details](#implementation-details)

---

## Architecture Overview

### High-Level Architecture

The system follows a **layered architecture** with clear separation of concerns:

```
┌─────────────────────────────────────────────────────────────┐
│                     MAIN ORCHESTRATOR                        │
│                      (main.py)                               │
│  Responsible: Pipeline execution, step coordination          │
└──────────────┬──────────────────────────────────────────────┘
               │
      ┌────────┼────────┬──────────────┬──────────────┐
      ▼        ▼        ▼              ▼              ▼
   ┌────┐  ┌───────┐ ┌──────────┐ ┌───────────┐ ┌──────────┐
   │I/O │  │PREPROC│ │VECTORIZE │ │INDEXING  │ │RETRIEVAL │
   │    │  │       │ │          │ │          │ │          │
   └────┘  └───────┘ └──────────┘ └───────────┘ └──────────┘
      │        │         │            │             │
   ┌──────────────────────────────────────────────────────┐
   │                  EVALUATION & OUTPUT                  │
   │              (metrics.py, index_writer.py)            │
   └──────────────────────────────────────────────────────┘
      │
   ┌──────────┐
   │CONFIGURATION (config.py) - Immutable, typed settings
   └──────────┘
```

### Design Philosophy

1. **Single Responsibility**: Each module does one thing well
2. **Composition Over Inheritance**: Use dataclasses and composition
3. **Explicit Over Implicit**: Clear function signatures, no hidden state
4. **Fail Fast**: Guard clauses catch errors early with informative messages
5. **Immutability Where Possible**: Frozen dataclasses prevent bugs

---

## Module Breakdown

### 1. Configuration Module (`config.py`)

**Purpose**: Centralized, immutable configuration for the entire system

#### Classes

```python
@dataclass(frozen=True)
class PathConfig:
    """
    Handles all filesystem paths.
    - Immutable (frozen=True) prevents accidental mutations
    - Relative to module location, works from any CWD
    - All properties computed lazily via @property
    """
    root: Path = field(default_factory=lambda: Path(__file__).parent)
    
    @property
    def data_raw(self) -> Path: ...
    @property
    def train_files(self) -> list[Path]: ...
    
@dataclass(frozen=True)
class CleanerConfig:
    lowercase: bool = True
    remove_punctuation: bool = True
    remove_numbers: bool = True

@dataclass(frozen=True)
class TokenizerConfig:
    min_token_length: int = 2

@dataclass(frozen=True)
class NormalizerConfig:
    apply_stemming: bool = False
    apply_lemmatization: bool = True

@dataclass(frozen=True)
class StopWordConfig:
    remove_stopwords: bool = True

@dataclass(frozen=True)
class PreprocessingConfig:
    cleaner_cfg: CleanerConfig = field(default_factory=CleanerConfig)
    tokenizer_cfg: TokenizerConfig = field(default_factory=TokenizerConfig)
    normalizer_cfg: NormalizerConfig = field(default_factory=NormalizerConfig)
    stopword_cfg: StopWordConfig = field(default_factory=StopWordConfig)

@dataclass(frozen=True)
class TFIDFConfig:
    """TF-IDF parameters centralized to avoid magic numbers"""
    max_features: int = 10_000          # Cap vocabulary size
    min_df_count: int = 2               # Min documents containing term
    max_df_percent: float = 0.95        # Max percentage of docs
    sublinear_tf: bool = True           # Use 1 + log(tf) vs raw tf

@dataclass(frozen=True)
class ProjectConfig:
    """Root config composing all sub-configs"""
    paths: PathConfig = field(default_factory=PathConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    tfidf: TFIDFConfig = field(default_factory=TFIDFConfig)

# Module-level singleton (Singleton pattern via module import)
default_config = ProjectConfig()
```

**Key Design Decisions**:
- `frozen=True` makes instances immutable → prevents accidental mutation
- Lazy evaluation via `@property` → no computed values in __init__
- Single import point: `from config import default_config`

---

### 2. Preprocessing Module (`src/preprocessing/`)

**Purpose**: Transform raw documents into clean token lists

#### 2.1 Pipeline Architecture (`pipeline.py`)

**Pattern**: Chain of Responsibility

```python
@dataclass
class Document:
    """Travels through pipeline, accumulating transformations"""
    doc_id: int
    raw: str            # Original text
    clean: str = ""     # After cleaning
    tokens: list[str] = field(default_factory=list)  # After tokenization
    is_empty: bool = False  # Short-circuit flag

class PipelineStep(ABC):
    """Abstract base for pipeline steps"""
    @abstractmethod
    def process(self, document: Document) -> Document:
        """Process one document, return modified document"""
        ...

class CleaningStep(PipelineStep):
    """Wrapper around CleanerBase implementation"""
    def __init__(self, cleaner: CleanerBase):
        self._cleaner = cleaner
    
    def process(self, document: Document) -> Document:
        if document.is_empty:
            return document
        document.clean = self._cleaner.clean(document.raw)
        if not document.clean:
            document.is_empty = True
        return document

# Similar: TokenizingStep, StopwordStep, NormalizingStep

class PreprocessingPipeline:
    """Executes ordered list of steps"""
    def __init__(self, steps: list[PipelineStep]):
        self._steps = steps
    
    def run(self, corpus: dict[int, str]) -> PipelineResult:
        """
        Process entire corpus through pipeline.
        
        Returns:
            PipelineResult with:
            - corpus: { doc_id → token list }
            - stats: execution statistics
            - vocab_hint: unique terms (for vocabulary builder)
        """
        ...

@dataclass
class PipelineResult:
    """Output of preprocessing"""
    corpus: dict[int, list[str]]    # { docID → tokens }
    stats: dict[str, int]            # processing statistics
    vocab_hint: set[str]             # unique terms

class PipelineBuilder:
    """Builder pattern for pipeline construction"""
    def with_cleaner(self, strategy: str) -> Self: ...
    def with_tokenizer(self, strategy: str) -> Self: ...
    def with_normalizer(self, strategy: str) -> Self: ...
    def with_stopword_remover(self, strategy: str) -> Self: ...
    def with_steps(self, steps: list[PipelineStep]) -> Self: ...
    
    def build(self) -> PreprocessingPipeline:
        """Build pipeline with configured or default steps"""
        ...
```

**Advantages**:
- Each step can be tested independently
- Custom step orderings for experiments (e.g., skip normalization)
- Document travels through intact → all previous states accessible
- Short-circuit on empty documents (efficiency)

#### 2.2 Text Cleaner (`cleaner.py`)

**Pattern**: Factory + Strategy

```python
class CleanerBase(ABC):
    """Interface for all text cleaners"""
    @abstractmethod
    def clean(self, text: str) -> str: ...

class NaiveTextCleaner(CleanerBase):
    """
    Concrete implementation with multiple cleaning steps.
    Order matters: fix encoding → remove URLs → lowercase → remove punctuation
    """
    _URL_PATTERN = re.compile(r'https?://\S+|www\.\S+')
    _EMAIL_PATTERN = re.compile(r'\S+@\S+\.\S+')
    _HTML_PATTERN = re.compile(r'<[^>]+>')
    # ... more patterns
    
    def __init__(self, cfg: CleanerConfig = default_config.preprocessing.cleaner_cfg):
        self._cfg = cfg
    
    def clean(self, text: str) -> str:
        """Apply all enabled cleaning steps in order"""
        text = self._fix_encoding(text)       # Normalize unicode
        text = self._remove_urls(text)        # Remove web links
        text = self._remove_emails(text)      # Remove email addresses
        text = self._remove_html(text)        # Remove HTML tags
        
        if self._cfg.lowercase:
            text = self._to_lowercase(text)
        if self._cfg.remove_punctuation:
            text = self._remove_punctuation(text)  # Replace with space, not delete
        if self._cfg.remove_numbers:
            text = self._remove_numbers(text)      # Remove standalone numbers
        
        text = self._normalize_whitespace(text)   # Collapse multiple spaces
        return text
    
    def _fix_encoding(self, text: str) -> str:
        """
        Two-step encoding normalization:
        1. NFKC unicode normalization (ligatures, fullwidth chars)
        2. UTF-8 encode/decode to drop unconvertible chars
        """
        text = unicodedata.normalize("NFKC", text)
        text = text.encode("utf-8", errors="ignore").decode("utf-8")
        return text

# Factory function with registry
_CLEANER_REGISTRY: dict[str, type[CleanerBase]] = {
    "naive": NaiveTextCleaner,
}

def get_cleaner(strategy: str = "naive", cfg: CleanerConfig = ...) -> CleanerBase:
    """Factory - returns appropriate cleaner instance"""
    ...
```

**Key Features**:
- Regex patterns compiled once at class level (cached)
- Punctuation replaced with space (not deleted) to prevent word merging
- Unicode encoding handled robustly
- Configuration controls which steps run

#### 2.3 Tokenizer (`tokenizer.py`)

**Pattern**: Factory + Strategy

```python
class TokenizerBase(ABC):
    """Interface for tokenizers"""
    @abstractmethod
    def tokenize(self, text: str) -> list[str]: ...

class NLTKTokenizer(TokenizerBase):
    """Uses NLTK's word_tokenize - academic standard"""
    def __init__(self, cfg: TokenizerConfig = ...):
        self._min_length = cfg.min_token_length
    
    def tokenize(self, text: str) -> list[str]:
        tokens = word_tokenize(text)
        tokens = [t for t in tokens if len(t) >= self._min_length]
        return tokens

class WhitespaceTokenizer(TokenizerBase):
    """Naive baseline - split on whitespace"""
    def tokenize(self, text: str) -> list[str]:
        tokens = text.split()
        tokens = [t for t in tokens if len(t) >= self._min_length]
        return tokens

class TweetNLTKTokenizer(TokenizerBase):
    """Handles informal/social text - preserves hashtags"""
    def __init__(self, cfg: TokenizerConfig = ...):
        self._tokenizer = TweetTokenizer(
            strip_handles=True,  # remove @mentions
            reduce_len=True,     # "cooool" → "cool"
        )
    
    def tokenize(self, text: str) -> list[str]:
        ...

_TOKENIZER_REGISTRY: dict[str, type[TokenizerBase]] = {
    "nltk": NLTKTokenizer,
    "whitespace": WhitespaceTokenizer,
    "tweet": TweetNLTKTokenizer,
}

def get_tokenizer(strategy: str = "nltk", cfg: TokenizerConfig = ...) -> TokenizerBase:
    ...
```

**NLTK Resource Management**:
```python
def _ensure_nltk_resources() -> None:
    """Download NLTK data if missing - runs once at module import"""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
    ]
    for resource_path, resource_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(resource_name, quiet=True)

_ensure_nltk_resources()  # Module-level initialization
```

#### 2.4 Stopword Remover (`stopword.py`)

**Pattern**: Factory + Strategy

```python
class StopWordRemoverBase(ABC):
    """Interface for stopword removal"""
    @abstractmethod
    def remove_stopword(self, tokens: list[str]) -> list[str]: ...

class ManualStopwordRemover(StopWordRemoverBase):
    """
    Filters stopwords from token list.
    Uses frozenset for O(1) lookup.
    """
    def __init__(self, stopwords: frozenset[str], cfg: StopWordConfig = ...):
        self._stopwords = stopwords  # Immutable set
        self._cfg = cfg
    
    def remove_stopword(self, tokens: list[str]) -> list[str]:
        """Filter tokens not in stopword set"""
        if not self._cfg.remove_stopwords:
            return tokens  # Respect config
        
        filtered = [t for t in tokens if t.lower() not in self._stopwords]
        return filtered

_STOPWORD_REMOVER_REGISTRY: dict[str, type[StopWordRemoverBase]] = {
    "manual": ManualStopwordRemover,
}

def get_stopword_remover(
    strategy: str = "manual",
    stopword_path: Path = ...,
    cfg: StopWordConfig = ...,
) -> StopWordRemoverBase:
    """Factory - loads stopwords and returns remover"""
    stopwords = load_stopwords(stopword_path)
    remover_class = _STOPWORD_REMOVER_REGISTRY[strategy]
    return remover_class(stopwords=stopwords, cfg=cfg)
```

#### 2.5 Normalizer (`normalizer.py`)

**Pattern**: Factory + Strategy + Template Method

```python
class NormalizerBase(ABC):
    """
    Template method pattern:
    - Base class owns algorithm structure (loop, filtering)
    - Subclass implements normalize_token()
    """
    @abstractmethod
    def normalize_token(self, token: str) -> str:
        """Normalize a single token - subclass implements"""
        ...
    
    def normalize(self, tokens: list[str]) -> list[str]:
        """Template method - calls normalize_token() for each token"""
        normalized = [self.normalize_token(t) for t in tokens]
        normalized = [t for t in normalized if t]  # Filter empty
        return normalized

class StemmingNormalizer(NormalizerBase):
    """
    Mechanical suffix stripping - fast.
    Reduces "running" → "runn", "computer" → "comput"
    """
    _SUPPORTED = {
        "porter": PorterStemmer,
        "snowball": lambda: SnowballStemmer('english'),
    }
    
    def __init__(self, stemmer_type: str = "porter", cfg: NormalizerConfig = ...):
        self._stemmer = self._build_stemmer(stemmer_type)
        self._cfg = cfg
    
    def normalize_token(self, token: str) -> str:
        return self._stemmer.stem(token)

class LemmatizationNormalizer(NormalizerBase):
    """
    Dictionary-based normalization - accurate but slower.
    Reduces "running" → "run", "better" → "good"
    
    Critical insight: WordNet lemmatizer REQUIRES POS tags for accuracy
    - lemmatize("better") → "better" (wrong, treats as noun)
    - lemmatize("better", pos="a") → "good" (correct, adjective)
    """
    _POS_MAP = {
        "N": wordnet.NOUN,
        "V": wordnet.VERB,
        "R": wordnet.ADV,
        "J": wordnet.ADJ,
    }
    
    def __init__(self, cfg: NormalizerConfig = ...):
        self._lemmatizer = WordNetLemmatizer()
        self._cfg = cfg
    
    def normalize_token(self, token: str) -> str:
        """Single token lemmatization - uses default POS (NOUN)"""
        return self._lemmatizer.lemmatize(token, pos=wordnet.NOUN)
    
    def normalize(self, tokens: list[str]) -> list[str]:
        """Override - POS tag entire list for context"""
        if not tokens:
            return []
        
        # Step 1: POS tag all tokens at once
        tagged = nltk.pos_tag(tokens)  # [("running", "VBG"), ...]
        
        # Step 2: lemmatize with POS context
        normalized = []
        for token, tag in tagged:
            wordnet_pos = self._get_wordnet_pos(tag)
            lemma = self._lemmatizer.lemmatize(token, pos=wordnet_pos)
            normalized.append(lemma)
        
        return [t for t in normalized if t]

def _get_wordnet_pos(self, treebank_tag: str) -> str:
    """Convert NLTK POS tag (VBG, NNS, etc) to WordNet constant"""
    first_char = treebank_tag[0] if treebank_tag else ""
    return self._POS_MAP.get(first_char, wordnet.NOUN)

_NORMALIZER_REGISTRY: dict[str, type[NormalizerBase]] = {
    "stemming": StemmingNormalizer,
    "lemmatization": LemmatizationNormalizer,
}

def get_normalizer(
    strategy: str | None = None,
    cfg: NormalizerConfig = ...,
    stemmer_type: str | None = None,
) -> NormalizerBase | None:
    """Factory - returns normalizer based on strategy or config"""
    if strategy is not None:
        if strategy == "stemming":
            return StemmingNormalizer(stemmer_type=stemmer_type, cfg=cfg)
        elif strategy == "lemmatization":
            return LemmatizationNormalizer(cfg=cfg)
    
    # Fall back to config
    if cfg.apply_lemmatization:
        return LemmatizationNormalizer()
    if cfg.apply_stemming:
        return StemmingNormalizer()
    
    return None  # Normalization disabled
```

---

### 3. Vectorization Module (`src/vectorization/`)

**Purpose**: Convert token lists to numerical TF-IDF vectors

#### 3.1 Vocabulary (`vocabulary.py`)

**Pattern**: Builder

```python
@dataclass
class Vocabulary:
    """
    Holds corpus-level term knowledge.
    Three core structures for efficient lookup.
    """
    term_to_id: dict[str, int] = field(default_factory=dict)
    id_to_term: dict[int, str] = field(default_factory=dict)
    doc_freq: dict[str, int] = field(default_factory=dict)  # DF, not TF
    total_documents: int = 0
    
    def __len__(self) -> int:
        return len(self.term_to_id)
    
    def __contains__(self, term: str) -> bool:
        return term in self.term_to_id
    
    def get_id(self, term: str) -> int | None:
        """Return None for unknown terms (graceful handling)"""
        return self.term_to_id.get(term)
    
    def get_doc_freq(self, term: str) -> int:
        """Return 0 for unknown terms (safe for IDF calculation)"""
        return self.doc_freq.get(term, 0)
    
    def save_vocabulary(self, path: Path) -> None:
        """Persist to JSON for reproducibility"""
        data = {
            "total_documents": self.total_documents,
            "vocab_size": len(self),
            "term_to_id": self.term_to_id,
            "id_to_term": {str(k): v for k, v in self.id_to_term.items()},
            "doc_freq": self.doc_freq,
        }
        save_json(data, path)
    
    @classmethod
    def load_vocabulary(cls, path: Path) -> "Vocabulary":
        """Reconstruct from saved JSON"""
        data = load_json(path)
        return cls(
            term_to_id=data["term_to_id"],
            id_to_term={int(k): v for k, v in data["id_to_term"].items()},
            doc_freq=data["doc_freq"],
            total_documents=data["total_documents"],
        )

class VocabularyBuilder:
    """
    Constructs Vocabulary from corpus.
    
    Process:
    1. Count document frequency (how many docs contain term)
    2. Apply min_df / max_df filters
    3. Cap at max_features
    4. Assign stable integer IDs (sorted)
    5. Build reverse map
    """
    def __init__(self, cfg: TFIDFConfig = default_config.tfidf):
        self._cfg = cfg
    
    def build(
        self,
        corpus: dict[int, list[str]],
        vocab_hint: set[str] | None = None,
    ) -> Vocabulary:
        """
        Build vocabulary from corpus.
        
        DF = number of DOCUMENTS containing term (not total count)
        Example: if "machine" appears 5 times in doc1, and 2 times in doc2:
                 DF("machine") = 2 (not 7)
        """
        if not corpus:
            raise ValueError("Cannot build vocabulary from empty corpus")
        
        total_docs = len(corpus)
        
        # Step 1: Count document frequency
        raw_doc_freq: dict[str, int] = {}
        for tokens in corpus.values():
            for term in set(tokens):  # set() counts doc once per term
                raw_doc_freq[term] = raw_doc_freq.get(term, 0) + 1
        
        # Step 2: Apply filters
        max_df_count = int(self._cfg.max_df_percent * total_docs)
        filtered = {
            term: df
            for term, df in raw_doc_freq.items()
            if self._cfg.min_df_count <= df <= max_df_count
        }
        
        # Step 3: Cap vocabulary
        if len(filtered) > self._cfg.max_features:
            filtered = dict(
                sorted(filtered.items(), key=lambda x: x[1], reverse=True)
                [: self._cfg.max_features]
            )
        
        # Step 4: Assign stable IDs
        sorted_terms = sorted(filtered.keys())
        term_to_id = {term: idx for idx, term in enumerate(sorted_terms, start=1)}
        id_to_term = {idx: term for term, idx in term_to_id.items()}
        
        return Vocabulary(
            term_to_id=term_to_id,
            id_to_term=id_to_term,
            doc_freq=filtered,
            total_documents=total_docs,
        )
```

**Key Insights**:
- Document Frequency ≠ Term Frequency
- IDs start at 1 (not 0) - 0 reserved for padding/OOV
- Sorted term assignment ensures reproducibility
- Filtering prevents vocabulary explosion and noise

#### 3.2 TF-IDF (`tfidf.py`)

**Pattern**: Strategy + Facade

```python
class TFStrategy(ABC):
    """Abstract base for TF computation strategies"""
    @abstractmethod
    def compute(self, term_count: int, doc_length: int) -> float: ...

class RawTFStrategy(TFStrategy):
    """
    TF(t,d) = count(t,d) / total_tokens_in_doc
    
    Proportional frequency. Sensitive to document length.
    """
    def compute(self, term_count: int, doc_length: int) -> float:
        if doc_length == 0:
            return 0.0
        return term_count / doc_length

class SublinearTFStrategy(TFStrategy):
    """
    TF(t,d) = 1 + log(count(t,d))   if count > 0
             = 0                      if count == 0
    
    Why sublinear?
    - A term appearing 100 times is NOT 100× more relevant than once
    - Log scale reflects diminishing returns
    - Prevents high-frequency terms from dominating
    
    Note: NOT divided by doc length
    Sublinear TF has implicit normalization via log
    """
    def compute(self, term_count: int, doc_length: int) -> float:
        if term_count == 0:
            return 0.0
        return 1 + math.log(term_count)

_TF_STRATEGY_REGISTRY: dict[str, type[TFStrategy]] = {
    "raw": RawTFStrategy,
    "sublinear": SublinearTFStrategy,
}

@dataclass
class TFIDFMatrix:
    """
    Holds TF-IDF scores for entire corpus.
    
    Structure:
    scores: { doc_id → { term → tfidf_score } }
    
    Sparse representation - only non-zero scores stored
    """
    scores: dict[int, dict[str, float]] = field(default_factory=dict)
    total_documents: int = 0
    tf_strategy: str = "sublinear"
    
    def get_score(self, doc_id: int, term: str) -> float:
        """Safe access - returns 0.0 for missing entries"""
        return self.scores.get(doc_id, {}).get(term, 0.0)
    
    def get_top_terms(self, doc_id: int, n: int) -> list[tuple[str, float]]:
        """Return top-n (term, score) pairs sorted by score descending"""
        doc_scores = self.scores.get(doc_id, {})
        return sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)[:n]

class TFIDFScorer:
    """
    Computes TF-IDF scores for a single document.
    
    Steps:
    1. Count term occurrences
    2. For each unique term:
       - Compute TF via strategy
       - Fetch IDF from precomputed table
       - Multiply → TF-IDF
    3. Skip OOV (out-of-vocabulary) terms
    """
    def __init__(
        self,
        vocabulary: Vocabulary,
        idf: dict[str, float],      # Precomputed IDF values
        oov_idf: float,             # Fallback for unseen terms
        tf_strategy: TFStrategy,
    ):
        self._vocab = vocabulary
        self._tf_strategy = tf_strategy
        self._idf = idf
        self._oov_idf = oov_idf
    
    def score_document(self, tokens: list[str]) -> dict[str, float]:
        """
        Compute TF-IDF score for every unique term in a document.
        
        Returns:
            { term → tfidf_score } sparse - only non-zero scores
        """
        if not tokens:
            return {}
        
        term_counts = Counter(tokens)
        doc_length = len(tokens)
        scores = {}
        
        for term, count in term_counts.items():
            # Skip OOV terms (not in training vocabulary)
            if term not in self._vocab:
                continue
            
            tf = self._tf_strategy.compute(count, doc_length)
            idf = self._idf.get(term)
            tfidf = tf * idf
            
            # Only store non-zero scores
            if tfidf > 0:
                scores[term] = round(tfidf, 6)
        
        return scores

class TFIDFVectorizer:
    """
    Orchestrates TF-IDF scoring across full corpus.
    
    Separation of fit/transform prevents data leakage:
    - fit(train_corpus) → compute IDF from train ONLY
    - transform(train_corpus) → score train using train IDF
    - transform(test_corpus)  → score test using TRAIN IDF
    
    This ensures test set doesn't influence IDF calculation.
    """
    def __init__(
        self,
        vocabulary: Vocabulary,
        cfg: TFIDFConfig = default_config.tfidf,
        tf_strategy: str | None = None,
    ):
        self._vocab = vocabulary
        self._cfg = cfg
        self._idf: dict[str, float] = {}
        
        if tf_strategy:
            self._tf_strategy = get_tf_strategy(tf_strategy)
        else:
            strategy_name = "sublinear" if cfg.sublinear_tf else "raw"
            self._tf_strategy = get_tf_strategy(strategy_name)
        
        self._scorer = None
        self._is_fitted = False
    
    def fit(self, corpus: dict[int, list[str]]) -> Self:
        """
        Compute IDF for every vocabulary term from training corpus.
        
        Formula: IDF(t) = log((1+N) / (1+df)) + 1
        - Smoothed: avoids zero for ubiquitous terms
        - log((1+50000) / (1+450)) + 1 for "machine"
        
        Returns self for fluent chaining
        """
        if not corpus:
            raise ValueError("Cannot fit on empty corpus")
        
        total_docs = len(corpus)
        
        for term, df in self._vocab.doc_freq.items():
            self._idf[term] = math.log((1 + total_docs) / (1 + df)) + 1
        
        # OOV fallback IDF
        self._oov_idf = math.log((1 + total_docs) / 1 + 1) + 1
        
        self._scorer = TFIDFScorer(
            self._vocab, self._idf, self._oov_idf, self._tf_strategy
        )
        self._is_fitted = True
        
        return self
    
    def transform(self, corpus: dict[int, list[str]]) -> TFIDFMatrix:
        """
        Score documents using fitted vocabulary and IDF.
        
        Can be called on train or test corpus after fit().
        Test documents with OOV terms: those terms are silently skipped.
        """
        if not self._is_fitted:
            raise RuntimeError("Call fit() before transform()")
        
        if not corpus:
            raise ValueError("Cannot transform empty corpus")
        
        scores = {}
        for doc_id, tokens in corpus.items():
            scores[doc_id] = self._scorer.score_document(tokens)
        
        return TFIDFMatrix(
            scores=scores,
            total_documents=len(corpus),
            tf_strategy="sublinear" if self._cfg.sublinear_tf else "raw",
        )
```

#### 3.3 Vectorizer Facade (`vectorizer.py`)

**Pattern**: Facade

```python
@dataclass
class DocumentKeywords:
    """Keywords extracted from single document"""
    doc_id: int
    terms_scores: list[tuple[str, float]]    # Top 10% terms with scores
    total_unique_terms: int                   # Total unique terms in doc

@dataclass
class KeywordResult:
    """Keywords for entire corpus"""
    keywords: dict[int, DocumentKeywords]    # { doc_id → keywords }
    tfidf_matrix: TFIDFMatrix                # Full TF-IDF scores
    vocabulary: Vocabulary                   # Shared vocabulary

class KeywordExtractor:
    """Extracts top N% keywords from TFIDFMatrix"""
    def __init__(self, top_percent: float = 0.10):
        if not 0 < top_percent <= 1:
            raise ValueError("top_percent must be between 0 and 1")
        self._top_percent = top_percent
    
    def extract(
        self,
        doc_id: int,
        tfidf_matrix: TFIDFMatrix,
    ) -> DocumentKeywords:
        """
        Extract top N% keywords for one document.
        
        N% computed from document's unique scored terms (not total vocab).
        Example: doc has 80 unique terms → top 10% = ceil(80*0.1) = 8
        
        Why ceil and not round?
            int(0.10 * 3) = 0 → zero keywords for 3-term doc (wrong)
            ceil ensures at least 1 keyword for non-empty doc
        """
        doc_scores = tfidf_matrix.scores.get(doc_id, {})
        
        if not doc_scores:
            return DocumentKeywords(doc_id=doc_id, terms_scores=[], total_unique_terms=0)
        
        total_unique = len(doc_scores)
        n = max(1, math.ceil(total_unique * self._top_percent))
        
        top_pairs = tfidf_matrix.get_top_terms(doc_id, n)
        
        return DocumentKeywords(
            doc_id=doc_id,
            terms_scores=top_pairs,
            total_unique_terms=total_unique,
        )

class IRVectorizer:
    """
    Facade over VocabularyBuilder + TFIDFVectorizer + KeywordExtractor.
    
    Single unified interface for vectorization pipeline:
        fit_transform(train_result) → process training data
        transform(test_result)       → process test data
    """
    def __init__(
        self,
        cfg: TFIDFConfig = default_config.tfidf,
        top_percent: float = 0.10,
    ):
        self._cfg = cfg
        self._extractor = KeywordExtractor(top_percent)
        self._vocabulary: Vocabulary | None = None
        self._vectorizer: TFIDFVectorizer | None = None
        self._is_fitted = False
    
    def fit_transform(self, train_result: PipelineResult) -> KeywordResult:
        """
        Build vocabulary + compute IDF + score train corpus + extract keywords.
        
        One call processes entire train pipeline:
        1. Build vocabulary from training tokens
        2. Fit TF-IDF vectorizer (compute IDF)
        3. Transform train corpus → get scores
        4. Extract keywords from scores
        """
        self._vocabulary = VocabularyBuilder(self._cfg).build(
            corpus=train_result.corpus,
            vocab_hint=train_result.vocab_hint,
        )
        
        self._vectorizer = TFIDFVectorizer(self._vocabulary, self._cfg)
        self._vectorizer.fit(train_result.corpus)
        self._is_fitted = True
        
        train_matrix = self._vectorizer.transform(train_result.corpus)
        keywords = self._extractor.extract_corpus(train_matrix)
        
        return KeywordResult(
            keywords=keywords,
            tfidf_matrix=train_matrix,
            vocabulary=self._vocabulary,
        )
    
    def transform(self, test_result: PipelineResult) -> KeywordResult:
        """
        Score test corpus using TRAIN vocabulary and IDF.
        fit_transform() must be called on TRAIN first.
        """
        self._guard_fitted()
        
        test_matrix = self._vectorizer.transform(test_result.corpus)
        keywords = self._extractor.extract_corpus(test_matrix)
        
        return KeywordResult(
            keywords=keywords,
            tfidf_matrix=test_matrix,
            vocabulary=self._vocabulary,
        )
    
    def _guard_fitted(self) -> None:
        """Guard clause - fail fast if not fitted"""
        if not self._is_fitted:
            raise RuntimeError(
                "IRVectorizer not fitted. "
                "Call fit_transform(train_result) before transform()."
            )
```

---

### 4. Indexing Module (`src/indexing/`)

**Purpose**: Build and write inverted index

#### 4.1 Indexer (`indexer.py`)

**Pattern**: Factory + Strategy

```python
@dataclass
class PostingList:
    """
    Posting list for single term.
    
    postings: { doc_id → term_frequency }
    """
    postings: dict[int, int] = field(default_factory=dict)
    
    def __len__(self) -> int:
        return len(self.postings)
    
    def get_tf(self, doc_id) -> int:
        return self.postings.get(doc_id)
    
    def get_doc_ids(self) -> list[int]:
        return list(self.postings.keys())

@dataclass
class TermDictionary:
    """
    Dictionary entry for single term.
    
    df: document frequency (how many docs contain this term)
    posting_list: the actual postings for this term
    """
    df: int
    posting_list: PostingList

@dataclass
class InvertedIndex:
    """
    Complete inverted index structure.
    
    index: { term → TermDictionary }
    total_documents: N (for IDF computation)
    
    Core operations:
    - get_postings(term) → list of (doc_id, tf) pairs
    - get_docs(term) → document IDs containing term
    - search(query_terms) → union of all postings
    """
    index: dict[str, TermDictionary]
    total_documents: int = 0
    
    def __contains__(self, term: str) -> bool:
        return term in self.index
    
    def __len__(self) -> int:
        return len(self.index)
    
    def get_postings(self, term: str) -> PostingList | None:
        """Get posting list for term"""
        entry = self.index.get(term)
        return entry.posting_list if entry else None
    
    def get_docs(self, term: str) -> list[int]:
        """All document IDs containing this term"""
        posting = self.get_postings(term)
        return posting.get_doc_ids() if posting else []
    
    def get_tf(self, term: str, doc_id: int) -> int:
        """Raw TF of term in document"""
        posting = self.get_postings(term)
        return posting.get_tf(doc_id) if posting else 0
    
    def get_df(self, term: str) -> int:
        """Document frequency (count of docs containing term)"""
        term_dict = self.index.get(term)
        return term_dict.df if term_dict else 0
    
    def sort_by_df(self, terms: list[str]) -> list[str]:
        """
        Sort query terms by document frequency.
        
        Heuristic: process rarest terms first → fewer candidates accumulated
        """
        known = [term for term in terms if term in self.index]
        unknown = [term for term in terms if term not in self.index]
        
        sorted_known = sorted(known, key=lambda term: self.get_df(term))
        return sorted_known
    
    def search(
        self,
        query_terms: list[str],
        sort_by_df: bool = True,
    ) -> set[int]:
        """
        Disjunctive search (OR semantics).
        
        Returns union of all documents containing any query term.
        Used in retrieval to find candidate documents.
        """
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
        
        return candidates
    
    @property
    def vocabulary_size(self) -> int:
        return len(self.index)

class IndexerInterface(ABC):
    """Abstract base for index builders"""
    @abstractmethod
    def build(self, corpus: dict[int, list[str]], **kwargs) -> InvertedIndex: ...

class CorpusIndexBuilder(IndexerInterface):
    """
    Simple index builder using all terms in corpus.
    No vocabulary filtering.
    """
    def build(self, corpus: dict[int, list[str]]) -> InvertedIndex:
        if not corpus:
            raise ValueError("Cannot build index from empty corpus")
        
        # Accumulate posting lists
        accumulator: dict[str, dict[int, int]] = {}
        for doc_id, terms in corpus.items():
            counter = Counter(terms)
            for term, term_freq in counter.items():
                if term not in accumulator:
                    accumulator[term] = {}
                accumulator[term][doc_id] = term_freq
        
        # Build index
        index = {
            term: TermDictionary(
                len(posting),
                PostingList(posting)
            )
            for term, posting in accumulator.items()
        }
        
        # Alphabetically sort for consistent output
        index = dict(sorted(index.items()))
        
        return InvertedIndex(
            index=index,
            total_documents=len(corpus),
        )

class VocabularyAwareIndexBuilder(IndexerInterface):
    """
    Advanced index builder that filters terms using vocabulary.
    Only indexes terms that passed vocabulary filtering.
    
    This is the PREFERRED builder - prevents indexing noisy/rare terms.
    """
    def build(
        self,
        corpus: dict[int, list[str]],
        vocabulary: Vocabulary,
    ) -> InvertedIndex:
        if not corpus:
            raise ValueError("Cannot build index from empty corpus")
        if not vocabulary:
            raise ValueError("Cannot build index without vocabulary")
        
        # Accumulate, filtering by vocabulary
        accumulator: dict[str, dict[int, int]] = {}
        for doc_id, terms in corpus.items():
            counter = Counter(terms)
            for term, term_freq in counter.items():
                if term not in vocabulary:
                    continue  # Skip OOV
                if term not in accumulator:
                    accumulator[term] = {}
                accumulator[term][doc_id] = term_freq
        
        # Build index
        index = {
            term: TermDictionary(
                len(posting),
                PostingList(posting)
            )
            for term, posting in accumulator.items()
        }
        
        index = dict(sorted(index.items()))
        
        return InvertedIndex(
            index=index,
            total_documents=len(corpus),
        )

_INDEXER_STRATEGY: dict[str, type[IndexerInterface]] = {
    'corpus_inverted_index': CorpusIndexBuilder,
    'vocabulary_inverted_index': VocabularyAwareIndexBuilder,
}

def get_indexer(strategy: str = "corpus_inverted_index") -> IndexerInterface:
    """Factory - returns appropriate indexer"""
    indexer_class = _INDEXER_STRATEGY[strategy]
    return indexer_class()
```

#### 4.2 Index Writer (`index_writer.py`)

**Pattern**: Separate responsibility (SRP)

```python
class IndexWriter:
    """
    Writes human-readable text representation of inverted index.
    
    Why separate class?
    - InvertedIndex owns DATA
    - IndexWriter owns DISPLAY FORMAT
    - Changing output format → change only this file
    """
    def write(self, index: InvertedIndex, path: Path) -> None:
        """
        Write full index to human-readable text file.
        
        Format:
            INVERTED INDEX
            Total documents : 50000
            Vocabulary size : 10000
            ------------------------
            
            machine: 450
            DocID=1: TF=3
            DocID=42: TF=1
            ...
        """
        path = Path(path)
        ensure_dir(path.parent)
        
        with open(path, "w", encoding="utf-8") as f:
            # Header
            f.write(f"INVERTED INDEX\n")
            f.write(f"Total documents : {index.total_documents}\n")
            f.write(f"Vocabulary size : {len(index)}\n")
            f.write("-" * 24 + "\n\n")
            
            # One block per term (alphabetically sorted)
            for term, term_dict in index.index.items():
                f.write(f"{term}: {term_dict.df}\n")
                
                for doc_id in term_dict.posting_list.get_doc_ids():
                    tf = term_dict.posting_list.get_tf(doc_id)
                    f.write(f"DocID={doc_id}: TF={tf}\n")
                
                f.write("-" * 24 + "\n")
```

---

### 5. Retrieval Module (`src/retrieval/`)

**Purpose**: Rank and retrieve relevant documents

#### 5.1 Retriever (`retriever.py`)

**Pattern**: Facade + Strategy

```python
@dataclass
class RetrievalResult:
    """Ranked results for single query"""
    query_id: int
    ranking: list[tuple[int, float]]      # [(doc_id, score), ...] descending
    query_terms: list[str]                # Terms actually used for retrieval

def _compute_idf(df: int, total_documents: int) -> float:
    """Smoothed IDF - same formula as in tfidf.py for consistency"""
    return math.log((1 + total_documents) / (1 + df)) + 1

class QueryProcessor:
    """
    Converts test document keywords into query term weights.
    
    Keywords from test document already have TF-IDF scores.
    These scores become the query weights directly.
    """
    def __init__(self, index: InvertedIndex, sublinear_tf: bool = True):
        self._index = index
        self._sublinear = sublinear_tf
    
    def build_query_weights(
        self,
        query_terms_scores: list[tuple[str, float]],
    ) -> dict[str, float]:
        """
        Build W(t,q) for each query term.
        
        Input: [(term, score), ...] from KeywordResult
        Output: { term → weight }
        
        Only terms in index are included (OOV terms dropped).
        """
        weights = {}
        for term, score in query_terms_scores:
            if term not in self._index:
                continue  # Skip OOV
            weights[term] = score
        
        return weights

class DocumentLengthIndex:
    """
    Precomputed L2 norms for all documents.
    
    Length[d] = sqrt( Σ W(t,d)² )
    
    Precomputation benefits:
    - With 200 test queries × 50K train docs = 10M lookups
    - Computing on the fly: O(vocab_size) per lookup
    - Precomputed: O(1) per lookup
    - Saves ~hours of computation
    """
    def __init__(self, index: InvertedIndex):
        self._lengths: dict[int, float] = {}
        self._build(index)
    
    def _build(self, index: InvertedIndex) -> None:
        """Compute L2 norm for every document"""
        sum_squares: dict[int, float] = {}
        
        for term, term_dict in index.index.items():
            df = term_dict.df
            idf = _compute_idf(df, index.total_documents)
            
            for doc_id, tf in term_dict.posting_list.postings.items():
                # W(t,d) = sublinear TF × IDF
                w_td = (1 + math.log(tf) if tf > 0 else 0.0) * idf
                
                if doc_id not in sum_squares:
                    sum_squares[doc_id] = 0.0
                sum_squares[doc_id] += w_td ** 2
        
        self._lengths = {
            doc_id: math.sqrt(total)
            for doc_id, total in sum_squares.items()
        }
    
    def get(self, doc_id: int) -> float:
        """Get length - returns 1.0 for unknown docs (safe default)"""
        return self._lengths.get(doc_id, 1.0)

class ScoringStrategy(ABC):
    """Abstract scoring strategy for extensibility"""
    @abstractmethod
    def score(
        self,
        query_weights: dict[str, float],
        index: InvertedIndex,
        length_index: DocumentLengthIndex,
    ) -> dict[int, float]: ...

class CosineScorer(ScoringStrategy):
    """
    Textbook cosine similarity scoring.
    
    Algorithm:
        Scores[d] = 0 for all d
        for each query term t:
            W(t,q) = query weight for t
            for each (doc_id, tf) in postings(t):
                W(t,d) = TF(t,d) × IDF(t)
                Scores[d] += W(t,d) × W(t,q)
        for each d:
            Scores[d] /= Length[d]
        return sorted Scores
    
    Efficiency: Accumulator pattern - only candidate docs get scores
    """
    def score(
        self,
        query_weights: dict[str, float],
        index: InvertedIndex,
        length_index: DocumentLengthIndex,
    ) -> dict[int, float]:
        
        scores: dict[int, float] = {}
        
        # For each query term
        for term, w_tq in query_weights.items():
            term_dict = index.index.get(term)
            if term_dict is None:
                continue
            
            df = term_dict.df
            idf = _compute_idf(df, index.total_documents)
            
            # For each document containing this term
            for doc_id, tf in term_dict.posting_list.postings.items():
                # W(t,d) = sublinear TF × IDF
                w_td = (1 + math.log(tf) if tf > 0 else 0.0) * idf
                
                # Accumulate score
                if doc_id not in scores:
                    scores[doc_id] = 0.0
                scores[doc_id] += w_td * w_tq
        
        # Normalize by document length
        for doc_id in scores:
            length = length_index.get(doc_id)
            scores[doc_id] /= length
        
        return scores

class Retriever:
    """
    Facade over query processing, document length normalization, and scoring.
    
    One-time setup (constructor):
    - Build document length index once
    - Initialize query processor
    
    Per-query operation:
    - Process query terms → weights
    - Score candidates
    - Sort and return top-k
    """
    def __init__(
        self,
        index: InvertedIndex,
        k: int = 10,
        scoring: str = "cosine",
    ):
        self._index = index
        self._k = k
        self._scorer = _SCORER_REGISTRY[scoring]()
        self._query_proc = QueryProcessor(index)
        self._length_index = DocumentLengthIndex(index)  # O(V·P) once
    
    def retrieve(
        self,
        query_id: int,
        query_terms_scores: list[tuple[str, float]],
    ) -> RetrievalResult:
        """
        Retrieve top-k documents for single query.
        
        Steps:
        1. Build query weights from keywords
        2. Score all candidate documents
        3. Sort by score descending
        4. Return top-k
        """
        if not query_terms_scores:
            return RetrievalResult(
                query_id=query_id,
                ranking=[],
                query_terms=[],
            )
        
        # Step 1: Build query weights
        query_weights = self._query_proc.build_query_weights(query_terms_scores)
        
        if not query_weights:
            return RetrievalResult(
                query_id=query_id,
                ranking=[],
                query_terms=[],
            )
        
        # Step 2: Score documents
        scores = self._scorer.score(
            query_weights=query_weights,
            index=self._index,
            length_index=self._length_index,
        )
        
        # Step 3 & 4: Sort and slice
        ranking = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:self._k]
        
        return RetrievalResult(
            query_id=query_id,
            ranking=ranking,
            query_terms=list(query_weights.keys()),
        )
    
    def retrieve_batch(
        self,
        weighted_queries: dict[int, list[tuple[str, float]]],
    ) -> dict[int, RetrievalResult]:
        """Retrieve for all test documents"""
        return {
            query_id: self.retrieve(query_id, terms_scores)
            for query_id, terms_scores in weighted_queries.items()
        }
```

---

### 6. Evaluation Module (`src/evaluation/`)

**Purpose**: Compute and aggregate metrics

#### 6.1 Metrics (`metrics.py`)

**Pattern**: Facade

```python
@dataclass
class MetricScore:
    """Metrics for one query at one k value"""
    query_id: int
    k: int
    precision: float
    recall: float
    f1: float
    retrieved: int          # How many docs retrieved (≤ k)
    relevant: int           # Total relevant docs
    hits: int               # retrieved ∩ relevant

@dataclass
class EvaluationReport:
    """Aggregated results across all queries"""
    per_query: dict[int, dict[int, MetricScore]]    # { qid → { k → score } }
    macro_avg: dict[int, dict[str, float]]          # { k → { metric → value } }
    k_values: list[int]
    
    def best_f1_k(self) -> tuple[int, float]:
        """Find k with best F1 score"""
        best_k = max(
            self.macro_avg,
            key=lambda k: self.macro_avg[k]["f1"]
        )
        return best_k, self.macro_avg[best_k]["f1"]
    
    def print_summary(self) -> None:
        """Pretty-print results table"""
        ...

class GroundTruthLoader:
    """
    Loads ground truth relevance from test_gt/ directory.
    
    File format:
        test_gt/A3JkvbPfbAAwJn0AgyyzNw_ref
        
    Contains relevant document filenames.
    """
    def __init__(
        self,
        gt_directory: Path,
        corpus_map: dict[str, int],       # train filename → docID
        test_corpus_map: dict[str, int],  # test filename → docID
    ):
        self._gt_dir = Path(gt_directory)
        self._corpus_map = corpus_map
        self._test_corpus_map = test_corpus_map
    
    def load_all(self) -> dict[int, set[int]]:
        """
        Load ground truth for all test documents.
        
        Returns:
            { test_doc_id → set of relevant train doc_ids }
        """
        ground_truth: dict[int, set[int]] = {}
        
        for test_filename, test_doc_id in self._test_corpus_map.items():
            stem = test_filename.replace(".txt", "")
            gt_file = self._gt_dir / f"{stem}_ref"
            
            if not gt_file.exists():
                continue
            
            relevant_ids = self._load_single(gt_file)
            ground_truth[test_doc_id] = relevant_ids
        
        return ground_truth
    
    def _load_single(self, gt_file: Path) -> set[int]:
        """Parse one _ref file → set of relevant train docIDs"""
        relevant_ids: set[int] = set()
        
        with open(gt_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                
                # Skip headers and blank lines
                if not line or line.startswith("Top"):
                    continue
                
                # Parse document line
                filename = self._parse_document_line(line)
                if filename is None:
                    continue
                
                # Map filename to docID
                doc_id = self._corpus_map.get(filename)
                if doc_id is None:
                    continue
                
                relevant_ids.add(doc_id)
        
        return relevant_ids
    
    def _parse_document_line(self, line: str) -> str | None:
        """
        Extract filename from line.
        
        Format: "Document: filename.txt\tSimilarity Score: 0.353"
        """
        if not line.startswith("Document:"):
            return None
        
        parts = line.split("\t")
        doc_part = parts[0].replace("Document:", "").strip()
        return doc_part

class MetricsCalculator:
    """Computes P@k, R@k, F1@k for a single query"""
    
    def compute(
        self,
        result: RetrievalResult,
        relevant: set[int],
        k: int,
    ) -> MetricScore:
        """
        Compute metrics for one query at one k.
        
        Formulas:
            retrieved_k = first k documents in ranking
            hits = |retrieved_k ∩ relevant|
            
            P@k = hits / k               (note: denominator is K, not actual retrieved)
            R@k = hits / |relevant|
            F1@k = 2·P·R / (P+R)
        """
        retrieved_k = set(result.top_k_doc_ids(k))
        hits = len(retrieved_k & relevant)
        actual_retrieved = len(retrieved_k)
        
        precision = hits / k if k > 0 else 0.0
        recall = hits / len(relevant) if relevant else 0.0
        f1 = (
            2 * (precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        
        return MetricScore(
            query_id=result.query_id,
            k=k,
            precision=precision,
            recall=recall,
            f1=f1,
            retrieved=actual_retrieved,
            relevant=len(relevant),
            hits=hits,
        )
    
    def compute_at_k_values(
        self,
        result: RetrievalResult,
        relevant: set[int],
        k_values: list[int],
    ) -> dict[int, MetricScore]:
        """Compute metrics at multiple k values in one pass"""
        return {
            k: self.compute(result, relevant, k)
            for k in k_values
        }

class Evaluator:
    """
    Facade orchestrating full evaluation.
    
    Flow:
    1. Load ground truth for all test docs
    2. For each query: compute metrics at all k values
    3. Macro-average across queries
    4. Return EvaluationReport
    """
    def __init__(self, ground_truth_loader: GroundTruthLoader):
        self._loader = ground_truth_loader
        self._calculator = MetricsCalculator()
    
    def evaluate(
        self,
        retrieval_results: dict[int, RetrievalResult],
        k_values: list[int] = None,
    ) -> EvaluationReport:
        """Run full evaluation over all queries"""
        if k_values is None:
            k_values = [1, 5, 10, 20]
        
        ground_truth = self._loader.load_all()
        
        per_query: dict[int, dict[int, MetricScore]] = {}
        accumulated: dict[int, dict[str, list[float]]] = {
            k: {"precision": [], "recall": [], "f1": []}
            for k in k_values
        }
        
        for query_id, result in retrieval_results.items():
            relevant = ground_truth.get(query_id, set())
            
            if not relevant:
                continue
            
            scores = self._calculator.compute_at_k_values(
                result=result,
                relevant=relevant,
                k_values=k_values,
            )
            
            per_query[query_id] = scores
            
            # Accumulate for macro averaging
            for k, score in scores.items():
                accumulated[k]["precision"].append(score.precision)
                accumulated[k]["recall"].append(score.recall)
                accumulated[k]["f1"].append(score.f1)
        
        # Macro average
        macro_avg = {}
        for k, metrics in accumulated.items():
            n = len(metrics["precision"])
            macro_avg[k] = {
                "precision": sum(metrics["precision"]) / max(n, 1),
                "recall": sum(metrics["recall"]) / max(n, 1),
                "f1": sum(metrics["f1"]) / max(n, 1),
                "n_queries": n,
            }
        
        return EvaluationReport(
            per_query=per_query,
            macro_avg=macro_avg,
            k_values=k_values,
        )
```

---

### 7. Utility Modules (`src/utils/`)

#### 7.1 I/O (`io.py`)

```python
@dataclass
class Corpus:
    """Corpus with ID↔filename mappings"""
    documents: dict[int, str]           # { docID → raw text }
    docid_to_filename: dict[int, str]   # { docID → filename }
    filename_to_docid: dict[str, int]   # { filename → docID }

def load_corpus(directory: Path) -> Corpus:
    """Load all .txt files from directory"""
    files = sorted(directory.glob("*.txt"))
    
    documents = {}
    docid_to_filename = {}
    filename_to_docid = {}
    
    for doc_id, file in enumerate(files, start=1):
        content = read_text_file(file)
        documents[doc_id] = content
        docid_to_filename[doc_id] = file.name
        filename_to_docid[file.name] = doc_id
    
    return Corpus(
        documents=documents,
        docid_to_filename=docid_to_filename,
        filename_to_docid=filename_to_docid,
    )

def load_stopwords(path: Path) -> frozenset[str]:
    """Load stopword list (one per line)"""
    lines = read_lines(path, skip_empty=True)
    return frozenset(word.lower() for word in lines)

def save_json(data: dict | list, path: Path, indent: int = 2) -> None:
    """Save Python object as JSON"""
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)

def load_json(path: Path) -> dict | list:
    """Load JSON file"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
```

#### 7.2 Logging (`logger.py`)

```python
def setup_logging(
    level: str = "INFO",
    log_file: Path | None = None,
) -> None:
    """
    Configure root logger with console + optional file output.
    
    Format: timestamp | level | module | message
    """
    log_level = getattr(logging, level.upper(), logging.INFO)
    
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    
    # Clear existing handlers (safe for notebooks)
    if root_logger.handlers:
        root_logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # File handler (optional)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
```

---

### 8. Main Orchestrator (`main.py`)

**Pattern**: Facade + Orchestrator

```python
def main():
    """Execute complete IR pipeline"""
    
    # Setup logging
    setup_logging(
        level="DEBUG",
        log_file=default_config.paths.root / "logs" / "run.log",
    )
    
    k_values = [1, 5, 10, 20]
    
    # Step 1: Load
    train_corpus, test_corpus = step_load(default_config)
    
    # Step 2: Preprocess
    pipeline, train_result, test_result = step_preprocess(
        train_corpus, test_corpus
    )
    
    # Step 3: Vectorize
    train_keywords, test_keywords = step_vectorize(
        train_result, test_result
    )
    
    # Step 4: Index
    index = step_index(train_result, train_keywords)
    
    # Step 5: Retrieve
    retrieval_results = step_retrieve(
        index, test_keywords, k_values
    )
    
    # Step 6: Evaluate
    report = step_evaluate(
        retrieval_results, train_corpus, test_corpus, k_values
    )
    
    # Step 7: Save
    step_save(train_keywords, test_keywords, report)
```

Each `step_*` function:
- Calls appropriate module APIs
- Logs progress
- Returns results for next step
- No business logic, pure orchestration

---

## Design Patterns Summary

| Pattern | Components | Purpose |
|---------|-----------|---------|
| **Facade** | main.py, IRVectorizer, Retriever, Evaluator | Simplify complex subsystems |
| **Factory** | get_cleaner, get_tokenizer, get_indexer | Runtime strategy selection |
| **Strategy** | TFStrategy, ScoringStrategy, NormalizerBase | Algorithm variation |
| **Builder** | PipelineBuilder, VocabularyBuilder | Complex object construction |
| **Chain of Responsibility** | PreprocessingPipeline | Sequential processing |
| **Template Method** | NormalizerBase | Reusable algorithm structure |
| **Registry** | _*_REGISTRY dicts | Strategy lookup table |
| **Singleton** | default_config (module-level) | Single config instance |
| **Dataclass** | Config, results | Immutable typed data |

---

## Data Flow Diagram

```
Raw Docs
   ↓
Corpus {docID → text}
   ↓ step_load
Corpus → text items
   ↓ step_preprocess
PipelineResult {
   corpus: {docID → tokens},
   vocab_hint: {unique terms}
}
   ↓ step_vectorize
KeywordResult {
   keywords: {docID → top 10% terms},
   vocabulary: {terms + DF values},
   tfidf_matrix: sparse scores
}
   ↓ step_index
InvertedIndex {
   index: {term → postings},
   total_documents
}
   ↓ step_retrieve
RetrievalResults {
   query_id → ranking: [(docID, score), ...]
}
   ↓ step_evaluate
EvaluationReport {
   per_query: metrics,
   macro_avg: aggregated metrics
}
   ↓ step_save
Output Files:
   - vocabulary.json
   - inverted_index.txt / .json
   - evaluation_report.json
   - train/test_keywords.json
```

---

## Conclusion

This IR system demonstrates professional software engineering practices:

1. **Modularity**: Each module is independent and testable
2. **Extensibility**: New strategies/algorithms via factory pattern
3. **Maintainability**: Clear responsibilities, no hidden dependencies
4. **Robustness**: Guard clauses, graceful error handling
5. **Observability**: Comprehensive logging at all levels
6. **Performance**: Optimized algorithms with documented complexity
7. **Testing**: Each module testable in isolation

The design prioritizes **clarity** and **correctness** over clever code.

---

**Generated**: 2025-06-05  
**System**: Assignment 2 IR Pipeline  
**Version**: 1.0
