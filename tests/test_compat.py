import pytest

from CwnSenseTagger import senseTag, senseTag_batched
from CwnSenseTagger.model import DottedWsdTagger

from .conftest import SENTENCES


def test_sense_tag_shim_returns_0x_format(tagger: DottedWsdTagger) -> None:
    with pytest.warns(DeprecationWarning, match="0.1.x API"):
        out = senseTag(SENTENCES, tagger=tagger)

    assert [len(s) for s in out] == [len(s) for s in SENTENCES]
    rows = {(r[0], r[1]): r for sent in out for r in sent}
    assert rows["他", "Nh"] == ["他", "Nh", "", ""]
    assert rows["電話", "Na"] == ["電話", "Na", "06000201", "傳遞聲音的通訊設備。"]
    assert rows["哈佛", "Nb"][2].startswith("RP:")


def test_sense_tag_batched_is_an_alias() -> None:
    assert senseTag_batched is senseTag
