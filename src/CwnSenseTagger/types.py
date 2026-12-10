from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeAlias, TypedDict

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt
    import torch

TokenId: TypeAlias = int
ExampleId: TypeAlias = int

Word: TypeAlias = str
Pos: TypeAlias = str
Token: TypeAlias = tuple[Word, Pos]
"""A segmented word and its ASBC/CKIP part-of-speech tag, e.g. ``("哈佛", "Nb")``."""

TaggedToken: TypeAlias = tuple[Word, Pos, str]
"""A :data:`Token` with its predicted sense appended (empty string if none)."""


class SenseLookup(Hashable, Protocol):
    """What the tagger needs from a CWN graph: the senses of the lemmas spelled ``word``.

    A ``CwnGraph.CwnImage`` satisfies it. Each sense must have the ``id``, ``pos`` and
    ``definition`` attributes and the ``all_examples()`` method of ``CwnGraph``'s
    ``CwnSense``. Candidate senses are cached per graph object, so it must be hashable.
    """

    def find_all_senses(self, word: str, /) -> Sequence[Any]: ...


class WsdInstanceForInference(TypedDict):
    example_id: ExampleId
    example_type: Literal["wsd"]
    target_word: str
    probe: str
    sense_id: str
    target_pos: str | None
    cwn_pos: str
    simplified_pos: str | None
    sense_def: str
    sense_refex: str  # reference example


class RpInstanceForInference(TypedDict):
    example_id: ExampleId
    example_type: Literal["rp"]
    target_word: str
    probe: str
    typeclass_en: str
    typeclass_zh: str
    typeclass_gloss_zh: str


# Backwards-compatible alias for the original (misspelled) name.
RpInsanceForInference = RpInstanceForInference

InstanceForInference: TypeAlias = WsdInstanceForInference | RpInstanceForInference


@dataclass
class DottedWsdModelOutput:
    loss: torch.Tensor | None
    logits: torch.Tensor
    example_ids: npt.NDArray[Any] | torch.Tensor | None
    labels: npt.NDArray[Any] | torch.Tensor | None
