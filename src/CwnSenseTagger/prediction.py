from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .types import InstanceForInference

__all__ = ["ExamplePrediction", "InstancePredictions", "TaggedWord", "softmax"]


def softmax(logits: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Numerically stable softmax over a 1-D array of candidate scores."""
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"Expected a 1-D array of logits, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"Logits must be finite, got {x.tolist()}")
    z = np.exp(x - x.max())
    probs: npt.NDArray[np.float64] = z / z.sum()
    return probs


@dataclass
class ExamplePrediction:
    """The chosen candidate for one target word, with its probability.

    ``prob`` is relative to the other candidates for the same target (a softmax
    across candidates), not a calibrated probability of correctness.
    """

    prob: float
    instance: InstanceForInference

    def __repr__(self) -> str:
        return f"<ExamplePrediction: {self.prediction()}>"

    @property
    def is_rp(self) -> bool:
        """Whether this is a regular-polysemy (dot type) prediction."""
        return self.instance["example_type"] == "rp"

    @property
    def pred_class(self) -> str:
        """The CWN sense id (WSD) or the English type class (RP)."""
        inst = self.instance
        if inst["example_type"] == "rp":
            return inst["typeclass_en"]
        return inst["sense_id"]

    @property
    def definition(self) -> str:
        """The CWN sense definition (WSD) or the Chinese type-class gloss (RP)."""
        inst = self.instance
        if inst["example_type"] == "rp":
            return inst["typeclass_gloss_zh"]
        return inst["sense_def"]

    def prediction(self) -> str:
        """Return a readable summary, such as ``"[05229101] 比喻...。 (0.9876)"``."""
        if self.is_rp:
            return f"[RP:{self.pred_class}] {self.definition} ({self.prob:.4f})"
        return f"[{self.pred_class}] {self.definition} ({self.prob:.4f})"


class InstancePredictions:
    """All candidate predictions for one target word, in input order.

    For a regular-polysemy example with three candidate classes (organization,
    location, human) this holds three :class:`ExamplePrediction` objects.
    """

    def __init__(
        self,
        probs: npt.ArrayLike,
        instances: Sequence[InstanceForInference],
    ) -> None:
        self.probs: npt.NDArray[np.float64] = np.asarray(probs, dtype=np.float64)
        if len(self.probs) != len(instances):
            raise ValueError(
                f"Got {len(self.probs)} probabilities for {len(instances)} candidate instances"
            )
        self.ex_preds = [
            ExamplePrediction(float(prob_x), inst_x)
            for prob_x, inst_x in zip(self.probs, instances, strict=True)
        ]

    def __repr__(self) -> str:
        return f"<InstancePredictions: {len(self.probs)} class(es)>"

    def __len__(self) -> int:
        return len(self.ex_preds)

    def predictions(self) -> list[str]:
        return [pred_x.prediction() for pred_x in self.ex_preds]

    def top(self) -> ExamplePrediction:
        return self.top_k()[0]

    def top_k(self, k: int = 1) -> list[ExamplePrediction]:
        """The ``k`` most probable candidates, highest first (ties keep input order)."""
        sorted_idxs = np.argsort(-self.probs, kind="stable")
        return [self.ex_preds[i] for i in sorted_idxs[:k]]


@dataclass(frozen=True)
class TaggedWord:
    """A word in a tagged sentence and its prediction (``None`` if it has no candidates)."""

    word: str
    pos: str
    prediction: ExamplePrediction | None

    @property
    def sense_id(self) -> str | None:
        """CWN sense id, ``"RP:<type>"`` for a dot-type prediction, or ``None``."""
        if self.prediction is None:
            return None
        if self.prediction.is_rp:
            return f"RP:{self.prediction.pred_class}"
        return self.prediction.pred_class

    @property
    def definition(self) -> str | None:
        return None if self.prediction is None else self.prediction.definition

    @property
    def prob(self) -> float | None:
        return None if self.prediction is None else self.prediction.prob

    @property
    def is_rp(self) -> bool:
        return self.prediction is not None and self.prediction.is_rp

    def to_dict(self) -> dict[str, Any]:
        """Return the word, POS, sense ID, definition, probability and RP flag as a dict."""
        return {
            "word": self.word,
            "pos": self.pos,
            "sense_id": self.sense_id,
            "definition": self.definition,
            "prob": None if self.prob is None else round(self.prob, 6),
            "is_rp": self.is_rp,
        }
