"""CwnSenseTagger: Chinese Wordnet word sense disambiguation with regular-polysemy detection.

Example::

    from CwnSenseTagger import DottedWsdTagger

    tagger = DottedWsdTagger()
    tagger.tag_tokens([[("他", "Nh"), ("打", "VC"), ("電話", "Na")]])

Importing this package does not load torch, transformers or CwnGraph. They are
loaded when a name that requires them is first used.
"""

from __future__ import annotations

import logging
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

from .constants import DEFAULT_CWN_IMAGE, DEFAULT_MODEL_ID
from .errors import NoCandidatesError
from .types import SenseLookup, TaggedToken, Token

if TYPE_CHECKING:
    from .compat import senseTag, senseTag_batched
    from .model import DottedWsdTagger
    from .prediction import ExamplePrediction, InstancePredictions, TaggedWord
    from .text import CkipPreprocessor

try:
    __version__ = version("CwnSenseTagger")
except PackageNotFoundError:  # pragma: no cover - running from an uninstalled checkout
    __version__ = "0.0.0"

logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = [
    "DEFAULT_CWN_IMAGE",
    "DEFAULT_MODEL_ID",
    "CkipPreprocessor",
    "DottedWsdTagger",
    "ExamplePrediction",
    "InstancePredictions",
    "NoCandidatesError",
    "SenseLookup",
    "TaggedToken",
    "TaggedWord",
    "Token",
    "__version__",
    "senseTag",
    "senseTag_batched",
]

_LAZY: dict[str, str] = {
    "DottedWsdTagger": ".model",
    "ExamplePrediction": ".prediction",
    "InstancePredictions": ".prediction",
    "TaggedWord": ".prediction",
    "CkipPreprocessor": ".text",
    "senseTag": ".compat",
    "senseTag_batched": ".compat",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        value = getattr(import_module(_LAZY[name], __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
