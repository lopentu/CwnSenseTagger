import sys
from typing import ClassVar

import pytest
import torch

from CwnSenseTagger.model import DottedWsdTagger
from CwnSenseTagger.prediction import TaggedWord
from CwnSenseTagger.text import CkipPreprocessor, split_sentences


class FakeSegmenter:
    """Character-level 'segmentation' that keeps known words together."""

    words = ("電話", "哈佛", "台大")

    def __call__(self, sentences: list[str], show_progress: bool = False) -> list[list[str]]:  # noqa: ARG002
        out = []
        for s in sentences:
            toks, i = [], 0
            while i < len(s):
                w = next((w for w in self.words if s.startswith(w, i)), s[i])
                toks.append(w)
                i += len(w)
            out.append(toks)
        return out


class FakePosTagger:
    tags: ClassVar[dict[str, str]] = {
        "打": "VC",
        "電話": "Na",
        "哈佛": "Nb",
        "台大": "Nc",
        "他": "Nh",
        "。": "PERIODCATEGORY",
    }

    def __call__(self, words: list[list[str]], show_progress: bool = False) -> list[list[str]]:  # noqa: ARG002
        return [[self.tags.get(w, "Na") for w in ws] for ws in words]


@pytest.fixture
def ckip() -> CkipPreprocessor:
    return CkipPreprocessor(segmenter=FakeSegmenter(), pos_tagger=FakePosTagger())


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("他打電話。我去哈佛！好嗎？", ["他打電話。", "我去哈佛！", "好嗎？"]),
        ("真的！？下雨了。", ["真的！？", "下雨了。"]),  # stacked punctuation stays together
        ("他說：「好！」我走了。", ["他說：「好！」", "我走了。"]),  # closing quote stays attached
        ('他說："好！"我走了。', ['他說："好！"', "我走了。"]),  # straight closing quote too
        ("第一行\n\n第二行", ["第一行", "第二行"]),
        ("  ", []),
        ("沒有句號", ["沒有句號"]),
    ],
)
def test_split_sentences(text: str, expected: list[str]) -> None:
    assert split_sentences(text) == expected


def test_ckip_preprocessor_pairs_words_and_tags(ckip: CkipPreprocessor) -> None:
    assert ckip(["他打電話。"]) == [
        [("他", "Nh"), ("打", "VC"), ("電話", "Na"), ("。", "PERIODCATEGORY")]
    ]
    assert ckip([]) == []


def test_ckip_preprocessor_missing_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "ckip_transformers", None)
    monkeypatch.setitem(sys.modules, "ckip_transformers.nlp", None)
    with pytest.raises(ImportError, match=r"CwnSenseTagger\[ckip\]"):
        CkipPreprocessor()


def test_tag_text(tagger: DottedWsdTagger, ckip: CkipPreprocessor) -> None:
    tagged = tagger.tag_text("他打電話。他去哈佛。", preprocessor=ckip)
    assert [[w.word for w in s] for s in tagged] == [
        ["他", "打", "電話", "。"],
        ["他", "去", "哈佛", "。"],
    ]
    phone = tagged[0][2]
    assert phone.sense_id == "06000201"
    assert phone.prob == pytest.approx(1.0)
    harvard = tagged[1][2]
    assert harvard.is_rp
    assert harvard.sense_id is not None
    assert harvard.sense_id.startswith("RP:")


def test_tag_text_empty_does_not_load_ckip(
    tagger: DottedWsdTagger, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail() -> None:
        raise AssertionError("CKIP should not be created for empty input")

    monkeypatch.setattr(tagger, "_default_preprocessor", fail)
    assert tagger.tag_text("") == []
    assert tagger.tag_text(["  ", "\n"]) == []


@pytest.mark.parametrize(("device", "expected"), [("cpu", -1), ("meta", -1), ("cuda:1", 1)])
def test_ckip_device_follows_tagger(tagger: DottedWsdTagger, device: str, expected: int) -> None:
    tagger.device = torch.device(device)
    assert tagger._ckip_device() == expected


def test_ckip_device_unindexed_cuda_uses_current_device(
    tagger: DottedWsdTagger, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    tagger.device = torch.device("cuda")
    assert tagger._ckip_device() == 3


def test_tag_text_accepts_many_texts(tagger: DottedWsdTagger, ckip: CkipPreprocessor) -> None:
    assert len(tagger.tag_text(["他打電話。", "他去台大。"], preprocessor=ckip)) == 2


def test_tag_text_default_preprocessor_is_cached(
    tagger: DottedWsdTagger, ckip: CkipPreprocessor, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = []

    def fake_ckip(*_a: object, **_k: object) -> CkipPreprocessor:
        built.append(1)
        return ckip

    monkeypatch.setattr("CwnSenseTagger.text.CkipPreprocessor", fake_ckip)
    tagger.tag_text("他打電話。")
    tagger.tag_text("他打電話。")
    assert built == [1]


def test_tagged_word_without_prediction() -> None:
    w = TaggedWord("他", "Nh", None)
    assert w.to_dict() == {
        "word": "他",
        "pos": "Nh",
        "sense_id": None,
        "definition": None,
        "prob": None,
        "is_rp": False,
    }
