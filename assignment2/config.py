"""
config.py — Central configuration for the IR project.

Design decisions:
- Uses @dataclass for typed, structured config (vs. a plain dict or scattered constants)
- Uses pathlib.Path everywhere (vs. os.path or raw strings)
- A single ProjectConfig instance is created at the bottom and imported by other modules
  so everyone shares the same config object (Singleton-like pattern via module caching)
"""

from dataclasses import dataclass, field
from pathlib import Path


# ─────────────────────────────────────────────
#  Path Config
# ─────────────────────────────────────────────

@dataclass(frozen=True)   # frozen=True → immutable after creation (no accidental mutation)
class PathConfig:
    """
    All filesystem paths in one place.
    """

    # This makes paths work regardless of where you run the script from.
    root: Path = field(default_factory=lambda: Path(__file__))

    @property
    def data_raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def data_processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def train_dir(self) -> Path:
        return self.data_raw / "train"

    @property
    def test_dir(self) -> Path:
        return self.data_raw / "test"

    @property
    def train_files(self) -> list[Path]:
        return sorted(self.train_dir.glob("*.txt"))

    @property
    def test_files(self) -> list[Path]:
        return sorted(self.test_dir.glob("*.txt"))

    @property
    def stopwords_file(self) -> Path:
        return self.root / "src" / "preprocessing" / "stopwords.txt"

    @property
    def vocab_output(self) -> Path:
        return self.data_processed / "vocabulary.json"

    @property
    def tfidf_output(self) -> Path:
        return self.data_processed / "tfidf_matrix.json"
    
    @property
    def corpus_map_output(self) -> Path:
        return self.data_processed / "corpus_map.json"


# ─────────────────────────────────────────────
#  Preprocessing Config
# ─────────────────────────────────────────────

@dataclass(frozen=True)
class PreprocessingConfig:
    """
    Controls what preprocessing steps are active.
    """
    lowercase: bool = True
    remove_punctuation: bool = True
    remove_numbers: bool = True
    remove_stopwords: bool = True
    apply_stemming: bool = True
    apply_lemmatization: bool = False   # off by default; lemmatization is heavy
    min_token_length: int = 2      # drop single-character tokens


# ─────────────────────────────────────────────
#  TF-IDF Config
# ─────────────────────────────────────────────

@dataclass(frozen=True)
class TFIDFConfig:
    """
    Parameters that control TF-IDF vectorization.
    Centralizing these avoids magic numbers buried in vectorizer code.
    """
    max_features: int = 10_000     # vocabulary size cap
    min_df_count: int = 2                # ignore terms appearing in fewer than N docs
    max_df_percent: float = 0.95           # ignore terms appearing in more than 95% of docs
    sublinear_tf: bool = True      # apply log normalization to TF: 1 + log(tf)
                                   # prevents very frequent terms from dominating


# ─────────────────────────────────────────────
#  Root Config — composes all sub-configs
# ─────────────────────────────────────────────

@dataclass(frozen=True)
class ProjectConfig:
    """
    Single entry point for all configuration.
    Other modules import this object — not the individual sub-configs.
    """
    paths: PathConfig = field(default_factory=PathConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    tfidf: TFIDFConfig = field(default_factory=TFIDFConfig)


# ─────────────────────────────────────────────
#  Module-level singleton
#  Import this object everywhere, not the class.
# ─────────────────────────────────────────────
config = ProjectConfig()


