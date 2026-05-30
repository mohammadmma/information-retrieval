"""
preprocessing/cleaner.py

Responsibility: transform raw text into a clean, normalized string.
Output of cleaner → input of tokenizer (still a string, not tokens yet).

Design:
- Each cleaning step is a private method → Single Responsibility
- Steps are orchestrated by one public method: clean()
- Which steps run is controlled by PreprocessingConfig → Open/Closed Principle
  (add a new step by adding a config flag, not by modifying clean())
- No state is stored between calls → all methods are pure functions
"""

import re
import unicodedata
import logging
from config import default_config, CleanerConfig
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

class Cleaner(ABC):
    """An interface for all the Cleaner classes which is going to use in pipeline."""

    @abstractmethod
    def clean(self, text: str) -> str:
        pass


class TextCleaner(Cleaner):
    """
    Cleans a raw document string step by step.
    """

    _URL_PATTERN     = re.compile(r'https?://\S+|www\.\S+')
    _EMAIL_PATTERN   = re.compile(r'\S+@\S+\.\S+')
    _HTML_PATTERN    = re.compile(r'<[^>]+>')
    _PUNCT_PATTERN   = re.compile(r'[^\w\s]')  # anything not word-char or whitespace
    _NUMBER_PATTERN  = re.compile(r'\b\d+\b')
    _SPACE_PATTERN   = re.compile(r'\s+')

    def __init__(self, cfg: CleanerConfig = default_config.preprocessing.cleaner_cfg):
        if not isinstance(cfg, CleanerConfig):
            raise TypeError(f"Expected CleanerConfig, got {type(cfg).__name__}")
        self._cfg = cfg

    # ── public interface ────────────────────────────────────────────

    def clean(self, text: str) -> str:
        """
        Apply all enabled cleaning steps in the correct order.
        This is the only method the pipeline calls.

        Args:
            text: raw document string

        Returns:
            cleaned string (still one string — tokenizer splits it later)
        """
        if not isinstance(text, str):
            raise TypeError(f"Expected str, got {type(text).__name__}")

        if not text.strip():
            logger.warning("Received empty or whitespace-only document")
            return ""

        text = self._fix_encoding(text)
        text = self._remove_urls(text)
        text = self._remove_emails(text)
        text = self._remove_html(text)

        if self._cfg.lowercase:
            text = self._to_lowercase(text)

        if self._cfg.remove_punctuation:
            text = self._remove_punctuation(text)

        if self._cfg.remove_numbers:
            text = self._remove_numbers(text)

        text = self._normalize_whitespace(text)

        return text

    # ── private steps ───────────────────────────────────────────────

    def _fix_encoding(self, text: str) -> str:
        """
        Two-step encoding fix:

        Step 1 — unicodedata.normalize("NFKC"):
            Converts visually identical but technically different unicode
            characters to a canonical form.
            Example: "ﬁ" (single ligature char) → "fi" (two chars)
            Example: "２" (fullwidth digit) → "2" (standard digit)

        Step 2 — encode/decode with errors="ignore":
            Silently drops characters that cannot be represented.
            Handles the garbled unicode you see when encoding is wrong
            (e.g., "â€™" instead of "'").
        """
        text = unicodedata.normalize("NFKC", text)
        text = text.encode("utf-8", errors="ignore").decode("utf-8")
        return text

    def _to_lowercase(self, text: str) -> str:
        return text.lower()

    def _remove_urls(self, text: str) -> str:
        return self._URL_PATTERN.sub(" ", text)

    def _remove_emails(self, text: str) -> str:
        return self._EMAIL_PATTERN.sub(" ", text)

    def _remove_html(self, text: str) -> str:
        return self._HTML_PATTERN.sub(" ", text)

    def _remove_punctuation(self, text: str) -> str:
        """
        Replaces punctuation with a space, not empty string.

        BAD:  "state-of-the-art" → re.sub(r'[^\w\s]', '', text) → "stateoftheart"
        GOOD: "state-of-the-art" → re.sub(r'[^\w\s]', ' ', text) → "state of the art"

        Replacing with '' merges surrounding words — silent vocabulary corruption.
        """
        return self._PUNCT_PATTERN.sub(" ", text)

    def _remove_numbers(self, text: str) -> str:
        """
        Removes standalone numbers only.
        \b = word boundary → "20" is removed but "b2b" is kept.

        Whether to remove numbers is debatable in IR:
        - News/legal docs: numbers often meaningful ("section 42", "2024")
        - Reviews/general: standalone numbers rarely meaningful
        Controlled via config.preprocessing.remove_numbers
        """
        return self._NUMBER_PATTERN.sub(" ", text)

    def _normalize_whitespace(self, text: str) -> str:
        """
        Always the last step.
        All previous steps replace things with " " — this collapses
        multiple spaces, tabs, newlines into a single space.
        """
        return self._SPACE_PATTERN.sub(" ", text).strip()