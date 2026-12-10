"""End-to-end tests against the released default model and the real CWN image.

Deselected by default; run with ``uv run pytest -m network``. The first run
downloads the model (~400 MB) and the CWN image.
"""

import pytest

from CwnSenseTagger import DEFAULT_MODEL_ID, DottedWsdTagger

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def real_tagger() -> DottedWsdTagger:
    return DottedWsdTagger(DEFAULT_MODEL_ID)


def test_wsd_tag_phone_call(real_tagger: DottedWsdTagger) -> None:
    top, all_preds = real_tagger.wsd_tag("他<打>電話給我", hint="VC")
    assert len(all_preds) > 1
    assert "電話" in top.definition or "通訊" in top.definition


def test_rp_tag_proper_noun(real_tagger: DottedWsdTagger) -> None:
    # A company's share price refers to the organization; going there to work, the place.
    top, _ = real_tagger.rp_tag("他最近為了<谷歌>的股價煩惱", hint="organization*location")
    assert top.pred_class == "organization"
    top, _ = real_tagger.dotted_tag("我去<谷歌>上班")
    assert top.pred_class == "location"


def test_issue_1_shumu_does_not_crash(real_tagger: DottedWsdTagger) -> None:
    """https://github.com/lopentu/CwnSenseTagger/issues/1: 數目 raised IndexError in 0.1.x."""
    sentence = [("這", "Nep"), ("個", "Nf"), ("數目", "Na"), ("很", "Dfa"), ("大", "VH")]
    tagged = real_tagger.sense_tag([sentence])
    assert len(tagged[0]) == len(sentence)


def test_tag_text_with_ckip(real_tagger: DottedWsdTagger) -> None:
    pytest.importorskip("ckip_transformers")
    tagged = real_tagger.tag_text("他打電話到谷歌找朋友。")
    words = {w.word: w for w in tagged[0]}
    assert words["谷歌"].is_rp
    assert words["朋友"].sense_id == "03031601"
