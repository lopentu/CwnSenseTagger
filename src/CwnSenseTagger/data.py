"""Dataset and collator used at inference time.

This module depends only on torch and transformers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypedDict

import torch
from torch.utils.data import Dataset

if TYPE_CHECKING:
    from collections.abc import Sequence

    from transformers import BatchEncoding, PreTrainedTokenizerBase

    from .types import InstanceForInference


class ContextCandidatePair(TypedDict):
    example_id: int
    context: str
    candidate: str
    label: int | None


class DottedWsdDataset(Dataset[ContextCandidatePair]):
    """Turns WSD/RP inference instances into ``context``/``candidate`` text pairs."""

    def __init__(self, instances: Sequence[InstanceForInference]) -> None:
        self.instances = instances

    def __len__(self) -> int:
        return len(self.instances)

    def __getitem__(self, idx: int) -> ContextCandidatePair:
        inst_x = self.instances[idx]
        if inst_x["example_type"] == "wsd":
            candidate = "{},{},{}".format(
                inst_x["target_word"], inst_x["sense_def"], inst_x["sense_refex"]
            )
        elif inst_x["example_type"] == "rp":
            candidate = "{},{},{}".format(
                inst_x["target_word"], inst_x["typeclass_zh"], inst_x["typeclass_gloss_zh"]
            )
        else:
            raise ValueError(f"Unknown example_type: {inst_x['example_type']!r}")

        return {
            "example_id": inst_x["example_id"],
            "context": inst_x["probe"],
            "candidate": candidate,
            "label": None,
        }


class DataCollatorForDottedWsd:
    """Tokenizes ``(context, candidate)`` pairs into a padded batch."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        remove_token_type_ids: bool = False,
        padding: bool = True,
        max_length: int = 320,
        pad_to_multiple_of: int = 8,
    ) -> None:
        self.tokenizer = tokenizer
        self.padding = padding
        self.max_length = max_length
        self.pad_to_multiple_of = pad_to_multiple_of
        self.remove_token_type_ids = remove_token_type_ids

    def __call__(self, examples: Sequence[Any]) -> BatchEncoding:
        labels = [ex["label"] for ex in examples]
        contexts = [ex["context"] for ex in examples]
        candidates = [ex["candidate"] for ex in examples]
        batch: BatchEncoding = self.tokenizer(
            contexts,
            candidates,
            padding=self.padding,
            pad_to_multiple_of=self.pad_to_multiple_of,
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt",
        )
        batch["example_ids"] = torch.tensor(
            [ex["example_id"] for ex in examples], dtype=torch.int32
        )
        if labels[0] is not None:
            batch["labels"] = torch.tensor(labels)  # BCE
        if self.remove_token_type_ids:
            batch.pop("token_type_ids", None)

        return batch
