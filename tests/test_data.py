from typing import Any

import pytest
import torch
from transformers import PreTrainedTokenizerBase

from CwnSenseTagger.data import DataCollatorForDottedWsd, DottedWsdDataset

WSD: dict[str, Any] = {
    "example_id": 3,
    "example_type": "wsd",
    "target_word": "打",
    "probe": "他<打>電話",
    "sense_def": "使用通訊工具聯絡。",
    "sense_refex": "我等一下<打>電話給你。",
}
RP: dict[str, Any] = {
    "example_id": 4,
    "example_type": "rp",
    "target_word": "哈佛",
    "probe": "去<哈佛>",
    "typeclass_zh": "地點",
    "typeclass_gloss_zh": "所在的地方。",
}


def test_dataset_builds_candidate_strings() -> None:
    ds = DottedWsdDataset([WSD, RP])  # type: ignore[list-item]
    assert len(ds) == 2
    assert ds[0] == {
        "example_id": 3,
        "context": "他<打>電話",
        "candidate": "打,使用通訊工具聯絡。,我等一下<打>電話給你。",
        "label": None,
    }
    assert ds[1]["candidate"] == "哈佛,地點,所在的地方。"


def test_dataset_unknown_type_is_value_error() -> None:
    # Regression: 0.x raised KeyError('ex_type') while building the message.
    ds = DottedWsdDataset([{**WSD, "example_type": "xyz"}])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="xyz"):
        ds[0]


def test_collator(tokenizer: PreTrainedTokenizerBase) -> None:
    ds = DottedWsdDataset([WSD, RP])  # type: ignore[list-item]
    batch = DataCollatorForDottedWsd(tokenizer)([ds[0], ds[1]])
    assert set(batch) == {"input_ids", "attention_mask", "token_type_ids", "example_ids"}
    assert batch["example_ids"].tolist() == [3, 4]
    assert batch["example_ids"].dtype == torch.int32
    assert batch["input_ids"].shape[1] % 8 == 0


def test_collator_labels_and_token_type_removal(tokenizer: PreTrainedTokenizerBase) -> None:
    examples = [{"example_id": 1, "context": "他", "candidate": "打", "label": 1}]
    batch = DataCollatorForDottedWsd(tokenizer, remove_token_type_ids=True)(examples)
    assert "token_type_ids" not in batch
    assert batch["labels"].tolist() == [1]
