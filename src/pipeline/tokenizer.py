"""Shared tokenizer for both intent classification and NER models."""

from pathlib import Path
from typing import Optional

from transformers import AutoTokenizer


class SharedTokenizer:
    """
    Shared tokenizer wrapper for TinyBERT/DistilBERT models.
    Uses the same tokenizer for both intent classification and NER.
    """

    _instance: Optional["SharedTokenizer"] = None
    _tokenizer = None

    # Default model for tokenizer
    DEFAULT_MODEL = "prajjwal1/bert-tiny"

    def __new__(cls, model_name: Optional[str] = None):
        """Singleton pattern for shared tokenizer instance."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, model_name: Optional[str] = None):
        if self._initialized:
            return

        self.model_name = model_name or self.DEFAULT_MODEL
        self._load_tokenizer()
        self._initialized = True

    def _load_tokenizer(self):
        """Load tokenizer from HuggingFace or local path."""
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                use_fast=True,
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load tokenizer from {self.model_name}: {e}")

    @property
    def tokenizer(self):
        """Get the underlying tokenizer."""
        return self._tokenizer

    def tokenize(
        self,
        text: str,
        max_length: int = 128,
        padding: str = "max_length",
        truncation: bool = True,
        return_tensors: Optional[str] = None,
    ) -> dict:
        """
        Tokenize input text for model inference.

        Args:
            text: Input text to tokenize
            max_length: Maximum sequence length
            padding: Padding strategy
            truncation: Whether to truncate
            return_tensors: Return type ('pt', 'np', or None for lists)

        Returns:
            Dictionary with input_ids, attention_mask, etc.
        """
        return self._tokenizer(
            text,
            max_length=max_length,
            padding=padding,
            truncation=truncation,
            return_tensors=return_tensors,
        )

    def tokenize_for_ner(
        self,
        text: str,
        max_length: int = 128,
    ) -> dict:
        """
        Tokenize input for NER with word-to-token alignment.

        Args:
            text: Input text
            max_length: Maximum sequence length

        Returns:
            Dictionary with tokens, input_ids, word_ids for alignment
        """
        # Split into words first
        words = text.split()

        # Tokenize with word alignment
        encoding = self._tokenizer(
            words,
            is_split_into_words=True,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors=None,
        )

        # Get word IDs for token-to-word alignment
        word_ids = encoding.word_ids()

        return {
            "words": words,
            "input_ids": encoding["input_ids"],
            "attention_mask": encoding["attention_mask"],
            "word_ids": word_ids,
        }

    def decode(self, token_ids: list) -> str:
        """Decode token IDs back to text."""
        return self._tokenizer.decode(token_ids, skip_special_tokens=True)

    def get_vocab_size(self) -> int:
        """Get vocabulary size."""
        return len(self._tokenizer)

    @classmethod
    def reset(cls):
        """Reset singleton instance (for testing)."""
        cls._instance = None
        cls._tokenizer = None
