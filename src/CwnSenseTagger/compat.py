"""Compatibility shims for the CwnSenseTagger 0.1.x API."""

from __future__ import annotations

import warnings
from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .model import DottedWsdTagger
    from .types import Token

__all__ = ["senseTag", "senseTag_batched"]


@cache
def _default_tagger() -> DottedWsdTagger:
    from .model import DottedWsdTagger  # noqa: PLC0415

    return DottedWsdTagger()


def senseTag(  # noqa: N802 - 0.1.x public name
    data: Sequence[Sequence[Token]],
    batch_size: int = 8,
    *,
    tagger: DottedWsdTagger | None = None,
) -> list[list[list[str]]]:
    """Tag sentences in the 0.1.x output format.

    .. deprecated:: 1.0
        Use :meth:`CwnSenseTagger.DottedWsdTagger.tag_tokens` instead.

    For each sentence, returns one ``[word, pos, sense_id, definition]`` list per
    token. ``sense_id`` and ``definition`` are empty strings when there is no
    prediction. For regular polysemy predictions, which are new in 1.0,
    ``sense_id`` is ``"RP:<type>"`` and ``definition`` is the Chinese gloss of the
    type class.
    """
    warnings.warn(
        "senseTag() is part of the CwnSenseTagger 0.1.x API and will be removed in 2.0. "
        "Use DottedWsdTagger().tag_tokens() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    if tagger is None:
        tagger = _default_tagger()
    predictions = tagger.predict_sentences(data)

    out: list[list[list[str]]] = []
    for sentence, sent_preds in zip(data, predictions, strict=True):
        rows: list[list[str]] = []
        for (word, pos), pred in zip(sentence, sent_preds, strict=True):
            if pred is None:
                rows.append([word, pos, "", ""])
            elif pred.is_rp:
                rows.append([word, pos, f"RP:{pred.pred_class}", pred.definition])
            else:
                rows.append([word, pos, pred.pred_class, pred.definition])
        out.append(rows)
    del batch_size  # candidates are now batched across sentences automatically
    return out


senseTag_batched = senseTag  # noqa: N816 - 0.1.x public name
