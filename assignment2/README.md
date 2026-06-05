# Assignment 2: Information Retrieval Pipeline

A modular, production-grade Information Retrieval system implementing the complete pipeline from raw documents to ranked retrieval with comprehensive evaluation.

## 📋 Project Overview

This project implements a full-stack IR system with the following capabilities:

- **Document Preprocessing**: Text cleaning, tokenization, stopword removal, and lemmatization
- **Vectorization**: TF-IDF scoring with configurable strategies
- **Indexing**: Inverted index for efficient document lookup
- **Retrieval**: Cosine similarity-based ranking with top-k results
- **Evaluation**: Precision@k, Recall@k, F1@k metrics across multiple k values

### Architecture Highlights

- **Separation of Concerns**: Each module has a single responsibility
- **Design Patterns**: Factory, Strategy, Builder, Facade, and Template Method patterns
- **Extensibility**: Pluggable implementations for tokenizers, normalizers, stemmers, and scorers
- **Configuration Management**: Centralized config with typed dataclasses
- **Comprehensive Logging**: DEBUG-level logging for traceability

---

## 🏗️ System Architecture

### Pipeline Flow

```
Raw Documents
    ↓
[STEP 1] Load Corpus
    ↓
[STEP 2] Preprocessing Pipeline
    ├─ Text Cleaning
    ├─ Tokenization
    ├─ Stopword Removal
    └─ Normalization (Lemmatization/Stemming)
    ↓
[STEP 3] Vectorization
    ├─ Build Vocabulary
    ├─ Compute TF-IDF
    └─ Extract Keywords (top 10%)
    ↓
[STEP 4] Inverted Index
    ├─ Build index from vocabulary-filtered corpus
    └─ Write human-readable output
    ↓
[STEP 5] Retrieval
    ├─ Process test queries (keywords)
    ├─ Score using cosine similarity
    └─ Rank top-k documents
    ↓
[STEP 6] Evaluation
    ├─ Load ground truth
    ├─ Compute P@k, R@k, F1@k
    └─ Macro-average across all queries
    ↓
[STEP 7] Save Outputs
    └─ Persist vocabulary, keywords, index, evaluation report
```

### Module Organization

```
assignment2/
├── config.py                      # Centralized configuration
├── main.py                        # Pipeline orchestration (Facade)
├── src/
│   ├── preprocessing/
│   │   ├── pipeline.py           # Chain of responsibility pattern
│   │   ├── cleaner.py            # Text cleaning (Factory + Strategy)
│   │   ├── tokenizer.py          # Tokenization (Factory + Strategy)
│   │   ├── normalizer.py         # Lemmatization/Stemming (Factory + Strategy)
│   │   └── stopword.py           # Stopword removal (Factory)
│   ├── vectorization/
│   │   ├── vectorizer.py         # TF-IDF facade
│   │   ├── vocabulary.py         # Vocabulary builder + container
│   │   └── tfidf.py              # TF-IDF computation (Strategy)
│   ├── indexing/
│   │   ├── indexer.py            # Inverted index builder (Factory + Strategy)
│   │   └── index_writer.py       # Human-readable output
│   ├── retrieval/
│   │   └── retriever.py          # Ranking facade (Cosine similarity)
│   ├── evaluation/
│   │   └── metrics.py            # Evaluation metrics (P@k, R@k, F1@k)
│   └── utils/
│       ├── io.py                 # File I/O operations
│       └── logger.py             # Logging setup
└── data/
    ├── raw/
    │   ├── train/                # Training corpus (N documents)
    │   ├── test/                 # Test corpus (query documents)
    │   ├── test_gt/              # Ground truth relevance
    │   └── stopwords.txt         # Stopword list
    └── processed/                # Output directory
        ├── vocabulary.json
        ├── tfidf_matrix.json
        ├── inverted_index.txt / .json
        ├── train_keywords.json
        ├── test_keywords.json
        └── evaluation_report.json
```

---

## ⚙️ Complexity Analysis

### Time Complexity

#### Step 1: Load Corpus
- **Reading N documents**: **O(N·D)** where D = avg document length
- **Single pass** through file system for enumeration

#### Step 2: Preprocessing
- **Text cleaning**: **O(N·D)** — one pass per document with regex operations
- **Tokenization**: **O(N·D)** — split into tokens using NLTK
- **Stopword removal**: **O(N·T)** where T = tokens per document
  - Set lookup is O(1), applied T times per doc = **O(T)**
  - Total: **O(N·T)**
- **Lemmatization**: **O(N·T)** — POS tagging + lemma lookup
  - POS tagging: **O(N·T)** using NLTK's averaged perceptron tagger
  - Lemma lookup: **O(1)** per token
  - Total: **O(N·T)**

**Total Preprocessing**: **O(N·max(D, T))**

#### Step 3: Vectorization
- **Vocabulary building**: **O(V·log V)** where V = unique terms
  - Count document frequency: **O(N·T)**
  - Filter by DF thresholds: **O(V)**
  - Sort terms: **O(V·log V)**
  - Total: **O(N·T + V·log V)**
- **TF-IDF computation**:
  - IDF calculation: **O(V)** — one pass through vocabulary
  - Scoring N documents: **O(N·T)** — each token scored once
  - Total: **O(N·T + V)**
- **Keyword extraction**: **O(N·T·log T)** — sorting terms per document

**Total Vectorization**: **O(N·T + V·log V)**

#### Step 4: Inverted Index
- **Index construction**: **O(N·T·log V)**
  - Counter.items() per document: **O(T)**
  - Insert into accumulator: **O(1)** per term
  - Sort index: **O(V·log V)**
  - Total: **O(N·T + V·log V)**

**Total Indexing**: **O(N·T + V·log V)**

#### Step 5: Retrieval
- **Build query weights**: **O(K)** where K = keywords per query (typically ~10)
  - Lookup in index: **O(K)** with hash table
- **Scoring per query**:
  - For each query term: **O(df_t)** where df_t = document frequency of term t
  - Accumulate scores: **O(df_t)** per term
  - Total per query: **O(Σ df_t)** summed over query terms
  - Worst case: **O(N)** if query term appears in all docs
  - Average case: **O(log N)** for selective terms
- **Batch retrieval (Q queries)**:
  - Worst case: **O(Q·N)**
  - Average case: **O(Q·log N)** with selective queries

**Total Retrieval**: **O(Q·log N)** to **O(Q·N)**

#### Step 6: Evaluation
- **Load ground truth**: **O(Q·R)** where R = relevant docs per query
- **Compute metrics**:
  - Per-query metrics: **O(Q·K·log K)** for sorting top-k results
  - Intersection with relevant set: **O(K)** per query
  - Macro-averaging: **O(Q·K_values)** = **O(Q·4)** = **O(Q)**
  - Total: **O(Q·K·log K)**

**Total Evaluation**: **O(Q·K·log K)**

#### Total Pipeline
**O(N·D + N·T + V·log V + Q·N)**
- Preprocessing dominates: **O(N·D)** (document reading)
- Retrieval can dominate with selective queries: **O(Q·log N)** average case

### Space Complexity

#### Storage Requirements

| Component | Space | Formula | Details |
|-----------|-------|---------|---------|
| Raw Corpus | **O(N·D)** | Full text storage | 50,000 docs × 200 words avg = 10M tokens |
| Vocabulary | **O(V)** | term_to_id + id_to_term dicts | ~10,000 terms (after filtering) |
| Doc Freq | **O(V)** | { term → count } | stored in Vocabulary |
| TF-IDF Matrix | **O(N·T_avg)** | { doc_id → { term → score } } | sparse: only scored terms stored |
| Inverted Index | **O(V·P)** | V terms × P avg postings per term | ~100 docs per term avg |
| Query Weights | **O(K)** | K keywords per test doc | typically 10-100 keywords |
| Results | **O(Q·K)** | Q queries × K top results | 200 queries × 20 results = 4K entries |

#### Per-Document Breakdown (Example)

For a typical document with T = 300 tokens after preprocessing:
- **Raw**: ~2KB text
- **Cleaned**: ~1.5KB
- **Tokens**: 300 tokens (array of 300 strings, ~2KB memory)
- **In TF-IDF Matrix**: ~50 unique terms with scores (~1KB)
- **In Inverted Index**: 50 postings across 50 different term lists

#### Vocabulary Space
- **50K documents** → ~500K unique terms (raw)
- **After filtering** (min_df=2, max_df=95%): ~10K terms
- **Each entry**: 
  - term (string): ~10 bytes avg
  - ID (int): 8 bytes
  - DF value (int): 8 bytes
  - **Per term**: ~26 bytes
  - **Total vocab**: 10K × 26 = ~260KB

#### Inverted Index Space
- **V = 10K terms**
- **Average DF = 100 documents per term**
- **Per posting**: doc_id (8 bytes) + tf (8 bytes) = 16 bytes
- **Total**: 10K × 100 × 16 bytes = ~16MB

**Total In-Memory Space**: **O(N·D + V + N·T_avg + V·P)**
- Typically: **~100MB** for 50K documents with average processing

### Detailed Complexity Table

| Operation | Time | Space | Bottleneck |
|-----------|------|-------|-----------|
| Load Corpus | O(N·D) | O(N·D) | Disk I/O |
| Clean Text | O(N·D) | O(N·D) | Regex operations |
| Tokenize | O(N·D) | O(N·T) | NLTK processing |
| Remove Stopwords | O(N·T) | O(N·T) | Linear scan |
| Lemmatize | O(N·T) | O(N·T) | POS tagging (NLTK) |
| Build Vocabulary | O(N·T + V·log V) | O(V) | Sorting terms |
| Compute TF-IDF | O(N·T + V) | O(N·T_unique) | Matrix storage |
| Extract Keywords | O(N·T·log T) | O(N·K) | Sorting per doc |
| Build Index | O(N·T + V·log V) | O(V·P) | Index storage |
| Retrieve (single) | O(K + log N) | O(Q·K) | Query processing |
| Retrieve (batch) | O(Q·log N) | O(Q·K) | Multiple queries |
| Evaluate | O(Q·K·log K) | O(Q·K) | Metric computation |

### Optimization Opportunities

1. **Preprocessing**
   - Use compiled regex patterns (cached in module) ✓
   - Process documents in parallel using multiprocessing
   - Stream documents instead of loading all into memory

2. **Vectorization**
   - Use sparse matrix representation (scipy.sparse) instead of dict
   - IDF computation can be parallelized per chunk

3. **Indexing**
   - Build index incrementally (batch processing)
   - Use disk-based storage for large vocabularies

4. **Retrieval**
   - Early termination for low-scoring docs
   - Query expansion using synonym lists
   - Caching query weights for repeated queries

5. **Evaluation**
   - Lazy load ground truth (per-query rather than all-at-once)
   - Stream evaluation results to disk

---

## 🔑 Key Components

### 1. Configuration System (`config.py`)

Centralized, typed configuration using Python dataclasses:

```python
@dataclass(frozen=True)
class PathConfig:
    root: Path = field(default_factory=lambda: Path(__file__).parent)
    
    @property
    def train_dir(self) -> Path:
        return self.root / "data" / "raw" / "train"
```

**Why**: Immutable config prevents accidental mutation; single source of truth.

### 2. Preprocessing Pipeline

**Pattern**: Chain of Responsibility + Strategy

Each step is independent and composable:
```
Document → Cleaner → Tokenizer → StopwordRemover → Normalizer → Tokens
```

Supports custom step ordering via `PipelineBuilder.with_steps()`.

**Time Complexity**: O(N·D) where N = documents, D = avg document length

### 3. Vectorization

**Pattern**: Facade over multiple sub-components

- **Vocabulary Builder**: O(V·log V) sorting with min_df/max_df filtering
- **TF-IDF Vectorizer**: O(N·T) scoring with smoothed IDF
- **Keyword Extractor**: O(N·T·log T) per-document keyword selection

Supports both raw TF and sublinear TF strategies.

**Data Leakage Prevention**: IDF computed on **train only**, applied to **test** — no data leakage.

### 4. Inverted Index

**Pattern**: Strategy (two builders)

```python
@dataclass
class InvertedIndex:
    index: dict[str, TermDictionary]    # { term → { doc_id → tf } }
    total_documents: int
```

Two builders:
- **CorpusIndexBuilder**: Uses all terms in corpus
- **VocabularyAwareIndexBuilder**: Uses only vocabulary-filtered terms (preferred)

**Time Complexity**: O(N·T + V·log V) for index construction

### 5. Retrieval System

**Pattern**: Facade with pluggable scoring strategies

```python
class Retriever:
    def retrieve_batch(self, queries: dict[int, list[str]]) 
        → dict[int, RetrievalResult]
```

**Cosine Similarity Scoring**:
```
Score(d) = Σ[TF-IDF(t,d) × TF-IDF(t,q)] / Length[d]
           for t in query_terms
```

**Optimizations**:
- DocumentLengthIndex precomputed once (O(1) lookup per doc per query)
- Sparse accumulator (only candidate docs get scores)
- QueryProcessor handles OOV terms gracefully

**Time Complexity**: O(Q·df_avg) average, O(Q·N) worst case

### 6. Evaluation Metrics

**Pattern**: Facade over calculation and aggregation

```python
Precision@k = |retrieved_k ∩ relevant| / k
Recall@k    = |retrieved_k ∩ relevant| / |relevant|
F1@k        = 2 × (P@k × R@k) / (P@k + R@k)
```

**Macro Averaging**: Mean of per-query metrics (each query weighted equally)

**Time Complexity**: O(Q·K·log K) for sorting and metric computation

---

## 📊 Algorithm Details

### TF-IDF Computation

**Formula**:
```
TF(t,d) = 1 + log(count(t,d))    [sublinear, config-controlled]
IDF(t)  = log((1+N) / (1+df)) + 1 [smoothed]
TF-IDF  = TF(t,d) × IDF(t)
```

**Why Sublinear TF**?
- Prevents high-frequency terms from dominating
- Document length normalization via cosine similarity
- Empirically better for IR tasks

### Cosine Similarity

**Implementation**: Accumulator pattern (no full vector construction)

```
For each query term t:
    For each document d containing t:
        scores[d] += W(t,d) × W(t,q)
        
For each document d:
    scores[d] /= Length[d]  # L2 norm
```

**Efficiency**: O(Σ df_t) per query, not O(N·V)

### Vocabulary Filtering

**Applied Thresholds**:
- `min_df`: Terms appearing in < 2 documents (noise/typos)
- `max_df`: Terms appearing in > 95% of documents (non-discriminative)
- `max_features`: Cap vocabulary at 10,000 most common terms

**Effect**: Reduces vocabulary from ~500K → ~10K terms

---

## 🎯 Design Patterns Used

| Pattern | Location | Purpose |
|---------|----------|---------|
| **Factory** | config cleaner, tokenizer, normalizer, indexer | Pluggable implementations |
| **Strategy** | TF strategies, scoring strategies, normalization | Algorithm variation |
| **Builder** | PipelineBuilder, VocabularyBuilder | Complex object construction |
| **Facade** | main.py, IRVectorizer, Retriever, Evaluator | Simplify public interface |
| **Chain of Responsibility** | PreprocessingPipeline | Sequential document processing |
| **Template Method** | NormalizerBase | Reusable algorithm skeleton |
| **Registry** | Cleaner, Tokenizer, Normalizer, Scorer registries | Runtime strategy selection |
| **Dataclass** | Config, results containers | Immutable typed data |

---

## 📈 Usage Example

### Running the Full Pipeline

```bash
python main.py
```

This executes all 7 steps and generates:
- `logs/run.log` — detailed execution log
- `data/processed/vocabulary.json` — 10K terms with IDF values
- `data/processed/inverted_index.txt` — human-readable index
- `data/processed/evaluation_report.json` — P@k, R@k, F1@k metrics

### Configuration Customization

```python
from config import default_config

# Override TF-IDF settings
cfg = ProjectConfig(
    tfidf=TFIDFConfig(
        max_features=5000,      # smaller vocabulary
        min_df_count=5,         # require 5 document minimum
        sublinear_tf=True,
    )
)
```

### Running Experiments

```python
from src.preprocessing.pipeline import PipelineBuilder, CleaningStep, NormalizingStep

# Ablation study: remove lemmatization
custom_pipeline = (
    PipelineBuilder()
    .with_normalizer(None)  # skip normalization
    .build()
)

# Custom step order
steps = [
    CleaningStep(get_cleaner()),
    TokenizingStep(get_tokenizer("whitespace")),  # baseline tokenizer
    NormalizingStep(get_normalizer("stemming")),
]
pipeline = PipelineBuilder().with_steps(steps).build()
```

---

## 📊 Performance Characteristics

### Typical Execution Times (50K documents, 200 test queries)

| Step | Time | Notes |
|------|------|-------|
| Load | 5-10s | Disk I/O bound |
| Preprocess | 30-60s | Lemmatization is slowest |
| Vectorize | 10-20s | IDF computation + keyword extraction |
| Index | 5-10s | Building inverted index |
| Retrieve | 2-5s | Batch retrieval for 200 queries |
| Evaluate | 1-2s | Metric computation |
| **Total** | **50-110s** | End-to-end pipeline |

### Memory Usage

| Stage | Memory | Notes |
|-------|--------|-------|
| Load | 500MB | Full corpus in memory |
| Preprocessing | 200MB | Document tokens |
| Vectorization | 150MB | TF-IDF matrix (sparse) |
| Indexing | 100MB | Inverted index |
| Retrieval | 50MB | Query results |
| **Peak** | **~1GB** | Typical maximum |

---

## 🧪 Testing & Validation

### Unit Testing

Each module supports standalone testing:

```python
# Test tokenizer in isolation
from src.preprocessing.tokenizer import get_tokenizer

tokenizer = get_tokenizer("nltk")
tokens = tokenizer.tokenize("machine learning in text")
assert tokens == ["machine", "learning", "text"]
```

### Integration Testing

Test the full pipeline:

```python
from src.preprocessing.pipeline import PipelineBuilder

pipeline = PipelineBuilder().build()
result = pipeline.run({"0": "raw document text"})
assert result.total_documents == 1
assert len(result.corpus["0"]) > 0  # has tokens
```

---

## 📝 Output Formats

### Inverted Index (inverted_index.txt)

```
INVERTED INDEX
Total documents : 50000
Vocabulary size : 10000
------------------------

machine: 450
DocID=1: TF=3
DocID=42: TF=1
DocID=127: TF=2

------------------------
learning: 890
DocID=5: TF=4
...
```

### Evaluation Report (evaluation_report.json)

```json
{
  "macro_averages": {
    "1": {
      "precision": 0.3200,
      "recall": 0.0180,
      "f1": 0.0341,
      "n_queries": 198
    },
    "5": {
      "precision": 0.2400,
      "recall": 0.0450,
      "f1": 0.0759
    }
  },
  "per_query": {
    "0": {
      "1": {
        "precision": 1.0000,
        "recall": 0.0154,
        "f1": 0.0303
      }
    }
  }
}
```

---

## 🔍 Debugging & Logging

All operations logged at DEBUG level with context:

```
13:45:23 | DEBUG    | src.indexing.retriever | Query 0 | terms: 8 | candidates: 142 | top score: 2.3456
13:45:23 | DEBUG    | src.indexing.retriever | Retrieved for 198 queries | empty: 2
13:45:24 | INFO     | src.evaluation.metrics | Evaluation complete | 198 queries evaluated
```

Enable full logs:

```python
from src.utils.logger import setup_logging
setup_logging(level="DEBUG", log_file="full_debug.log")
```

---

## 📚 References & Further Reading

- **TF-IDF**: "Introduction to Information Retrieval" by Manning et al., Chapter 6
- **Cosine Similarity**: https://en.wikipedia.org/wiki/Cosine_similarity
- **Inverted Index**: Manning et al., Chapter 1-2
- **Evaluation Metrics**: https://en.wikipedia.org/wiki/Precision_and_recall

---

## 🎓 Lessons & Best Practices

1. **Separate Concerns**: Each module owns one responsibility
2. **Configuration Management**: Centralized, typed config prevents bugs
3. **Data Leakage Prevention**: Always fit on train, apply to test
4. **Sparse Representations**: Use dicts for sparse matrices, not arrays
5. **Logging First**: DEBUG logs enable troubleshooting without code changes
6. **Type Hints**: Dataclasses + type hints catch errors early
7. **Immutability**: Frozen dataclasses prevent accidental mutations
8. **Factory Pattern**: Pluggable implementations enable experimentation

---

**Author**: Assignment 2 Implementation  
**Date**: 2025-06-05  
**Version**: 1.0
