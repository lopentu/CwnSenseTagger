"""Raw text to segmented, POS-tagged sentences.

The default preprocessor uses `ckip-transformers
<https://github.com/ckiplab/ckip-transformers>`_, installed with
``pip install "CwnSenseTagger[ckip]"``. Any callable with the
:class:`Preprocessor` signature can be used instead.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .types import Token

__all__ = ["CkipPreprocessor", "Preprocessor", "split_sentences"]

# A sentence ends with a run of sentence-final punctuation (full- or half-width),
# followed by any closing quotation marks or brackets, which stay attached. A straight
# quote (" or ') directly after sentence-final punctuation is treated as closing.
_SENTENCE = re.compile(r"[^。！？!?；;]*[。！？!?；;]+[」』”’）)\]〉》\"']*|[^。！？!?；;]+$")


class Preprocessor(Protocol):
    """Converts raw sentences into lists of ``(word, pos)`` tokens, one per sentence."""

    def __call__(self, sentences: Sequence[str]) -> list[list[Token]]: ...


def split_sentences(text: str) -> list[str]:
    """Split text into sentences at line breaks and sentence-final punctuation."""
    return [
        part.strip()
        for line in text.splitlines()
        for part in _SENTENCE.findall(line)
        if part.strip()
    ]


class CkipPreprocessor:
    """CKIP word segmentation and POS tagging (ASBC tag set).

    Args:
        model: CKIP model name, e.g. ``"bert-base"`` (default) or ``"albert-tiny"``.
        device: ``-1`` for CPU or a CUDA device index.
        segmenter: Optional pre-built segmenter, mainly for testing.
        pos_tagger: Optional pre-built POS tagger, mainly for testing.
    """

    def __init__(
        self,
        model: str = "bert-base",
        device: int = -1,
        *,
        segmenter: Any = None,
        pos_tagger: Any = None,
    ) -> None:
        if segmenter is None or pos_tagger is None:
            try:
                from ckip_transformers.nlp import (  # noqa: PLC0415
                    CkipPosTagger,
                    CkipWordSegmenter,
                )
            except ImportError as err:
                raise ImportError(
                    "Tagging raw text needs CKIP word segmentation: "
                    'pip install "CwnSenseTagger[ckip]"'
                ) from err
            segmenter = segmenter or CkipWordSegmenter(model=model, device=device)
            pos_tagger = pos_tagger or CkipPosTagger(model=model, device=device)
        self.segmenter = segmenter
        self.pos_tagger = pos_tagger

    def __call__(self, sentences: Sequence[str]) -> list[list[Token]]:
        if not sentences:
            return []
        words: list[list[str]] = self.segmenter(list(sentences), show_progress=False)
        tags: list[list[str]] = self.pos_tagger(words, show_progress=False)
        return [list(zip(ws, ps, strict=True)) for ws, ps in zip(words, tags, strict=True)]
