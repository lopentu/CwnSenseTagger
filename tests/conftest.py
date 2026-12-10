"""Offline fixtures: a fake Chinese Wordnet and a tiny randomly initialised BERT.

Nothing here touches the network, so the default test run works in CI and on
air-gapped machines. Tests that need the real model are marked ``network``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest
import torch
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    BertModel,
    PreTrainedTokenizerBase,
    PreTrainedTokenizerFast,
)

from CwnSenseTagger.model import DottedWsdTagger, load_gloss_dict
from CwnSenseTagger.preprocessing import clear_candidate_cache

if TYPE_CHECKING:
    from collections.abc import Iterator


@dataclass(frozen=True)
class FakeSense:
    id: str
    pos: str
    definition: str
    examples: tuple[str, ...]

    def all_examples(self) -> list[str]:
        return list(self.examples)


class FakeCwn:
    """Implements the one CwnImage method the tagger uses."""

    def __init__(self, lexicon: dict[str, list[FakeSense]]) -> None:
        self.lexicon = lexicon

    def find_all_senses(self, word: str) -> list[FakeSense]:
        return list(self.lexicon.get(word, []))


LEXICON: dict[str, list[FakeSense]] = {
    "打": [
        FakeSense("06000101", "VC", "用手或器具撞擊物體。", ("他<打>了我一下。",)),
        FakeSense("06000102", "VC", "使用通訊工具聯絡。", ("我等一下<打>電話給你。", "")),
        FakeSense("06000103", "VC", "沒有例句的詞義。", ("", "  ")),
        FakeSense("06000104", "Nf", "計算十二個單位的量詞。", ("買一<打>雞蛋。",)),
    ],
    "電話": [FakeSense("06000201", "Na", "傳遞聲音的通訊設備。", ("<電話>響了。",))],
}

SENTENCES: list[list[tuple[str, str]]] = [
    [
        ("他", "Nh"),
        ("打", "VC"),
        ("電話", "Na"),
        ("給", "P"),
        ("哈佛", "Nb"),
        ("。", "PERIODCATEGORY"),
    ],
    # 台大/Nc has no CWN senses, so it needs the model (RP) in the second sentence too.
    [
        ("我", "Nh"),
        ("在", "P"),
        ("台大", "Nc"),
        ("買", "VC"),
        ("一", "Neu"),
        ("打", "Nf"),
        ("雞蛋", "Na"),
    ],
]

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]


def _all_text() -> str:
    parts: list[str] = []
    for senses in LEXICON.values():
        for s in senses:
            parts += [s.definition, *s.examples]
    for entry in load_gloss_dict().values():
        parts += list(entry.values())
    parts += [w for sent in SENTENCES for w, _ in sent]
    return "".join(parts) + "<>,0123456789"


@pytest.fixture(autouse=True)
def _clear_candidate_cache() -> Iterator[None]:
    clear_candidate_cache()
    yield
    clear_candidate_cache()


@pytest.fixture(scope="session")
def tokenizer() -> PreTrainedTokenizerBase:
    """A character-level BERT-style tokenizer built in memory.

    Built from ``tokenizers`` primitives because ``BertTokenizerFast(vocab_file=...)``
    silently ignores the vocabulary in transformers 5.
    """
    vocab_list = SPECIAL_TOKENS + sorted(set(_all_text()) - {" "})
    vocab = {tok: i for i, tok in enumerate(vocab_list)}
    backend = Tokenizer(models.WordPiece(vocab=vocab, unk_token="[UNK]"))
    backend.normalizer = normalizers.BertNormalizer(lowercase=False)
    backend.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        model_input_names=["input_ids", "token_type_ids", "attention_mask"],  # like BERT
    )
    # Guard against the fixture silently degrading to an all-[UNK] tokenizer.
    assert len(tok) == len(vocab_list)
    ids = tok("他打電話", "哈佛")["input_ids"]
    assert tok.unk_token_id not in ids, tok.convert_ids_to_tokens(ids)
    return tok


@pytest.fixture(scope="session")
def bert_config(tokenizer: PreTrainedTokenizerBase) -> BertConfig:
    return BertConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=512,
        num_labels=2,
    )


@pytest.fixture
def classifier(bert_config: BertConfig) -> BertForSequenceClassification:
    torch.manual_seed(0)
    return BertForSequenceClassification(bert_config).eval()


@pytest.fixture
def base_model(bert_config: BertConfig) -> BertModel:
    torch.manual_seed(0)
    return BertModel(bert_config).eval()


@pytest.fixture
def fake_cwn() -> FakeCwn:
    return FakeCwn(LEXICON)


@pytest.fixture
def tagger(
    classifier: BertForSequenceClassification,
    tokenizer: PreTrainedTokenizerBase,
    fake_cwn: FakeCwn,
) -> DottedWsdTagger:
    return DottedWsdTagger(model=classifier, tokenizer=tokenizer, cwn=fake_cwn, device="cpu")
