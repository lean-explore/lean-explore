"""Count tokens offline for estimates and spend reservations.

The default counter is the Qwen3 tokenizer of production's embedding model,
read from the local Hugging Face cache without network access. It is a proxy:
the billing tokenizers of the generation and grading models differ from it,
typically by up to about 20% on Lean and LaTeX text, in either direction. The
pilot records real usage, and ``analyze`` reports the ratio of recorded to
estimated prompt tokens so that later estimates can be rescaled. Without the
cached tokenizer, a fixed 3.2 characters per token is used, with a larger
error.
"""

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

DEFAULT_TOKENIZER = "Qwen/Qwen3-Embedding-0.6B"
CHARACTERS_PER_TOKEN = 3.2


@dataclass
class TokenCounter:
    """A named token counter that remembers counts of repeated texts."""

    name: str
    _count: Callable[[str], int]
    _cache: dict[str, int] = field(default_factory=dict)

    def __call__(self, text: str) -> int:
        """Return the number of tokens of ``text``."""
        if text not in self._cache:
            self._cache[text] = self._count(text)
        return self._cache[text]


def character_counter() -> TokenCounter:
    """Count 3.2 characters as one token."""
    return TokenCounter(
        f"{CHARACTERS_PER_TOKEN} characters per token",
        lambda text: math.ceil(len(text) / CHARACTERS_PER_TOKEN),
    )


def load_counter(name: str | None = DEFAULT_TOKENIZER) -> TokenCounter:
    """Load a cached Hugging Face tokenizer, or fall back to characters.

    Args:
        name: Repository of the tokenizer, ``chars`` or None for the
            character rule.

    Returns:
        A counter. Nothing is downloaded: a tokenizer missing from the local
        cache falls back to the character rule, with a warning.
    """
    if not name or name == "chars":
        return character_counter()
    try:
        from huggingface_hub import try_to_load_from_cache
        from tokenizers import Tokenizer

        path = try_to_load_from_cache(name, "tokenizer.json")
        if not isinstance(path, str):
            raise FileNotFoundError(f"{name} is not in the local cache")
        tokenizer = Tokenizer.from_file(path)
    except (ImportError, OSError) as error:
        logger.warning(
            "Tokenizer %s unavailable (%s); counting characters", name, error
        )
        return character_counter()
    return TokenCounter(
        name, lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)
    )
