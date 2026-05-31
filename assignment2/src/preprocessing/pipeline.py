"""
preprocessing/pipeline.py  (revised)

Chain of Responsibility Pattern:
- Each step is an independent handler
- Pipeline is a list of steps — order defined at build time
- Adding/removing/reordering steps = zero changes to existing classes
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from config import default_config, PreprocessingConfig
from src.preprocessing.cleaner import get_cleaner, CleanerBase
from src.preprocessing.tokenizer import TokenizerBase, get_tokenizer
from src.preprocessing.stopword import StopWordRemoverBase, get_stopword_remover
from src.preprocessing.normalizer import NormalizerBase, get_normalizer
from typing import Self

logger = logging.getLogger(__name__)


# ── Document container ────────────────────────────────────────────────────────

@dataclass
class Document:
    """
    Travels through the pipeline carrying its state at each stage.
    Each step reads its input from here and writes its output back here.

    Why not pass raw str/list between steps directly?
    - Steps would need to know what the previous step returned
    - You couldn't inspect intermediate state for debugging
    - Adding a step that needs both clean text AND tokens would be impossible

    With Document, every step has access to all previous state.
    """
    doc_id: int
    raw:    str
    clean:  str            = ""
    tokens: list[str]      = field(default_factory=list)
    is_empty: bool         = False    # flag: skip remaining steps if True


# ── Abstract step ─────────────────────────────────────────────────────────────

class PipelineStep(ABC):
    """
    Single handler in the chain.
    Each concrete step:
    - reads from document
    - writes back to document
    - never knows what step comes before or after it
    """

    @abstractmethod
    def process(self, document: Document) -> Document:
        """
        Transform the document in place.
        Returns the same document object for fluent chaining.
        """
        ...

    @property
    def name(self) -> str:
        return self.__class__.__name__


# ── Concrete steps ────────────────────────────────────────────────────────────

class CleaningStep(PipelineStep):
    def __init__(self, cleaner: CleanerBase):
        self._cleaner = cleaner

    def process(self, document: Document) -> Document:
        if document.is_empty:
            return document

        document.clean = self._cleaner.clean(document.raw)

        if not document.clean:
            logger.warning(f"Doc {document.doc_id} empty after cleaning")
            document.is_empty = True

        return document


class TokenizingStep(PipelineStep):
    def __init__(self, tokenizer: TokenizerBase):
        self._tokenizer = tokenizer

    def process(self, document: Document) -> Document:
        if document.is_empty:
            return document

        document.tokens = self._tokenizer.tokenize(document.clean)

        if not document.tokens:
            logger.warning(f"Doc {document.doc_id} empty after tokenization")
            document.is_empty = True

        return document


class StopwordStep(PipelineStep):
    def __init__(self, remover: StopWordRemoverBase):
        self._remover = remover

    def process(self, document: Document) -> Document:
        if document.is_empty:
            return document

        document.tokens = self._remover.remove_stopword(document.tokens)

        if not document.tokens:
            logger.warning(f"Doc {document.doc_id} empty after stopword removal")
            document.is_empty = True

        return document


class NormalizingStep(PipelineStep):
    def __init__(self, normalizer: NormalizerBase):
        self._normalizer = normalizer

    def process(self, document: Document) -> Document:
        if document.is_empty:
            return document

        document.tokens = self._normalizer.normalize(document.tokens)
        return document


# ── Pipeline result ───────────────────────────────────────────────────────────

@dataclass
class PipelineResult:
    corpus:     dict[int, list[str]]
    stats:      dict[str, int]
    vocab_hint: set[str]

    @property
    def total_documents(self) -> int:
        return len(self.corpus)

    @property
    def total_tokens(self) -> int:
        return sum(len(t) for t in self.corpus.values())

    @property
    def avg_tokens_per_doc(self) -> float:
        if not self.corpus:
            return 0.0
        return self.total_tokens / self.total_documents


# ── Pipeline ──────────────────────────────────────────────────────────────────

class PreprocessingPipeline:
    """
    Executes a list of PipelineStep handlers in order.

    The order is defined by whoever builds the pipeline — not here.
    This class has NO knowledge of what steps exist or what order makes sense.
    That's entirely the Builder's responsibility.

    GOOD — pipeline just runs whatever steps it's given:
        pipeline = PreprocessingPipeline(steps=[s1, s2, s3])

    BAD — pipeline knows about specific steps:
        def run(self):
            self._cleaner.clean()       ← knows CleaningStep exists
            self._tokenizer.tokenize()  ← order hardcoded here
    """

    def __init__(self, steps: list[PipelineStep]):
        if not steps:
            raise ValueError("Pipeline must have at least one step")

        self._steps = steps
        step_names  = [s.name for s in steps]
        logger.info(f"Pipeline ready | steps: {' → '.join(step_names)}")

    def run(self, corpus: dict[int, str]) -> PipelineResult:
        if not corpus:
            raise ValueError("Corpus is empty")

        logger.info(f"Pipeline started | {len(corpus)} documents")

        stats = {"total_docs": len(corpus), "empty_docs": 0}
        processed = {}

        for doc_id, raw_text in corpus.items():
            document = Document(doc_id=doc_id, raw=raw_text)

            # ── the chain ────────────────────────────────────────────
            for step in self._steps:
                document = step.process(document)
                if document.is_empty:
                    break
            # ─────────────────────────────────────────────────────────

            if document.is_empty:
                stats["empty_docs"] += 1

            processed[doc_id] = document.tokens

        vocab_hint = {t for tokens in processed.values() for t in tokens}

        logger.info(
            f"Pipeline complete | "
            f"unique terms: {len(vocab_hint)} | "
            f"empty docs: {stats['empty_docs']}"
        )

        return PipelineResult(corpus=processed, stats=stats, vocab_hint=vocab_hint)

    def run_single(self, text: str) -> list[str]:
        document = Document(doc_id=-1, raw=text)
        for step in self._steps:
            document = step.process(document)
            if document.is_empty:
                break
        return document.tokens


# ── Builder ───────────────────────────────────────────────────────────────────

class PipelineBuilder:
    """
    Defines step order — the only place in the codebase that does.

    The default order is the standard IR preprocessing order.
    But you can override it completely with .with_steps() for experiments.

    GOOD — want to skip stopword removal for an experiment?
        pipeline = (
            PipelineBuilder()
            .with_steps([
                CleaningStep(TextCleaner()),
                TokenizingStep(get_tokenizer("nltk")),
                NormalizingStep(get_normalizer("stemming")),
                # StopwordStep omitted entirely
            ])
            .build()
        )

    No existing class was modified. OCP respected.
    """

    def __init__(self):
        self._custom_steps: list[PipelineStep] | None = None
        self._cleaner_strategy: str | None = None
        self._tokenizer_strategy: str | None = None
        self._normalizer_strategy: str | None = None
        self._stopword_remover_strategy: str | None = None

    def with_cleaner(self, strategy: str | None) -> Self:
        self._cleaner_strategy = strategy
        return self
    
    def with_tokenizer(self, strategy: str | None) -> Self:
        self._tokenizer_strategy = strategy
        return self

    def with_normalizer(self, strategy: str | None) -> Self:
        self._normalizer_strategy = strategy
        return self

    def with_stopword_remover(self, strategy: str | None) -> Self:
        self._stopword_remover_strategy = strategy
        return self

    def with_steps(self, steps: list[PipelineStep]) -> Self:
        """
        Fully override the default step order.
        Use for experiments, ablation studies, or custom pipelines.
        """
        self._custom_steps = steps
        return self

    def build(self) -> PreprocessingPipeline:
        # custom steps take full priority — builder is just a pass-through
        if self._custom_steps is not None:
            return PreprocessingPipeline(steps=self._custom_steps)

        # default IR preprocessing order
        steps: list[PipelineStep] = []
        if self._cleaner_strategy:
            steps.append(CleaningStep(get_cleaner(self._cleaner_strategy)))
        else:
            steps.append(CleaningStep(get_cleaner()))

        if self._tokenizer_strategy:
            steps.append(TokenizingStep(get_tokenizer(self._tokenizer_strategy)))
        else:
            steps.append(TokenizingStep(get_tokenizer()))
        
        if self._stopword_remover_strategy:
            steps.append(StopwordStep(get_stopword_remover(self._stopword_remover_strategy)))
        else:
            steps.append(StopwordStep(get_stopword_remover()))

        normalizer = get_normalizer(self._normalizer_strategy)
        if normalizer is not None:
            steps.append(NormalizingStep(normalizer))

        return PreprocessingPipeline(steps=steps)
    
#     steps.append(CleaningStep(get_cleaner(self._cleaner_strategy if self._cleaner_strategy else pass)))

# how can i do it pythonic? xD