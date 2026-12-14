"""Phase 3 Bonus (+5 Marks): Non-MTP Prompt Lookup / N-Gram Speculative Decoding."""

from .prompt_lookup import (
    PromptLookupDecoder,
    find_ngram_draft,
    standard_greedy_decode,
)

__all__ = [
    "PromptLookupDecoder",
    "find_ngram_draft",
    "standard_greedy_decode",
]
