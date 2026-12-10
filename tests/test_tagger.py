import numpy as np
import pytest

from CwnSenseTagger import NoCandidatesError
from CwnSenseTagger.model import DottedWsdTagger

from .conftest import SENTENCES


def test_sense_tag_output_shape_and_kinds(tagger: DottedWsdTagger) -> None:
    tagged = tagger.sense_tag(SENTENCES)
    assert [len(s) for s in tagged] == [len(s) for s in SENTENCES]
    by_word = {(w, p): pred for sent in tagged for w, p, pred in sent}

    assert by_word["他", "Nh"] == ""  # no CWN senses, not a proper noun
    assert by_word["打", "VC"].startswith(("[06000101]", "[06000102]"))
    # A single candidate sense is returned with probability 1 without running the model.
    assert by_word["電話", "Na"] == "[06000201] 傳遞聲音的通訊設備。 (1.0000)"
    # Nb with no CWN senses falls back to regular-polysemy detection.
    assert by_word["哈佛", "Nb"].startswith("[RP:")
    # POS filters candidates: 打/Nf only has the classifier sense.
    assert by_word["打", "Nf"].startswith("[06000104]")


def test_predict_sentences_structured(tagger: DottedWsdTagger) -> None:
    first = tagger.predict_sentences(SENTENCES)[0]
    assert first[0] is None
    assert first[1] is not None
    assert first[1].pred_class in {"06000101", "06000102"}
    assert first[4] is not None
    assert first[4].is_rp


def test_batching_across_sentences_matches_one_at_a_time(tagger: DottedWsdTagger) -> None:
    # Both fixture sentences contain words that need the model (打/VC, 哈佛, 台大).
    together = tagger.predict_sentences(SENTENCES)
    separately = [tagger.predict_sentences([s])[0] for s in SENTENCES]
    for sent_a, sent_b in zip(together, separately, strict=True):
        for a, b in zip(sent_a, sent_b, strict=True):
            assert (a is None) == (b is None)
            if a is not None and b is not None:
                assert a.pred_class == b.pred_class
                assert a.prob == pytest.approx(b.prob, abs=1e-5)


def test_predict_is_batch_size_invariant(tagger: DottedWsdTagger) -> None:
    instances = tagger.generate_rp_instances("他去<哈佛>", 1)
    np.testing.assert_allclose(
        tagger.predict(instances, batch_size=1),
        tagger.predict(instances, batch_size=16),
        rtol=1e-5,
        atol=1e-5,
    )


def test_predict_returns_scores_in_input_order(tagger: DottedWsdTagger) -> None:
    # predict() scores pairs longest first; each score must still land on its own pair.
    instances = tagger.generate_rp_instances("他去<哈佛>", 1) + tagger.generate_rp_instances(
        "很長的一句話，我們今天一起去<台大>上課", 2
    )
    lengths = [len(x["probe"]) + len(x["typeclass_gloss_zh"]) for x in instances]
    assert lengths != sorted(lengths, reverse=True)  # the test needs an unsorted input
    one_by_one = [tagger.predict([x], batch_size=1)[0] for x in instances]
    np.testing.assert_allclose(
        tagger.predict(instances, batch_size=3), one_by_one, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        tagger.predict(instances[::-1], batch_size=3), one_by_one[::-1], rtol=1e-5, atol=1e-5
    )


def test_predict_empty(tagger: DottedWsdTagger) -> None:
    assert tagger.predict([]).shape == (0,)
    assert tagger.decode_examples([], np.empty(0)) == ({}, {})


def test_decode_examples_length_mismatch(tagger: DottedWsdTagger) -> None:
    instances = tagger.generate_rp_instances("他去<哈佛>", 1)
    with pytest.raises(ValueError, match="one per instance"):
        tagger.decode_examples(instances, np.zeros(len(instances) - 1))


def test_sense_tag_per_sentence(tagger: DottedWsdTagger) -> None:
    assert tagger.sense_tag_per_sentence(SENTENCES[0]) == tagger.sense_tag([SENTENCES[0]])[0]


def test_sense_tag_accepts_lists_as_tokens(tagger: DottedWsdTagger) -> None:
    # The 0.x README passed tokens as ["word", "pos"] lists.
    tagged = tagger.sense_tag([[["電話", "Na"]]])  # type: ignore[list-item]
    assert tagged == [[("電話", "Na", "[06000201] 傳遞聲音的通訊設備。 (1.0000)")]]


def test_sense_tag_empty_inputs(tagger: DottedWsdTagger) -> None:
    assert tagger.sense_tag([]) == []
    assert tagger.sense_tag([[]]) == [[]]


def test_sense_tag_skips_empty_words(tagger: DottedWsdTagger) -> None:
    assert tagger.sense_tag([[("", "Nb"), ("電話", "Na")]])[0][0] == ("", "Nb", "")


def test_sense_tag_tolerates_angle_brackets_in_text(tagger: DottedWsdTagger) -> None:
    sentence = [("<", "PARENTHESISCATEGORY"), ("電話", "Na"), (">", "PARENTHESISCATEGORY")]
    assert tagger.sense_tag([sentence])[0][1][2].startswith("[06000201]")


def test_sense_tag_rejects_single_sentence(tagger: DottedWsdTagger) -> None:
    with pytest.raises(TypeError, match="single sentence"):
        tagger.sense_tag(SENTENCES[0])  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [["他打電話"], [[("他",)]], [[("他", 1)]]])
def test_sense_tag_rejects_malformed(tagger: DottedWsdTagger, bad: object) -> None:
    with pytest.raises(TypeError):
        tagger.sense_tag(bad)  # type: ignore[arg-type]


def test_wsd_tag(tagger: DottedWsdTagger) -> None:
    top, all_preds = tagger.wsd_tag("他<打>電話")
    assert len(all_preds) == 3  # every 打 sense that has an example
    assert top is all_preds.top()
    assert sum(p.prob for p in all_preds.ex_preds) == pytest.approx(1.0)


def test_wsd_tag_with_pos_hint(tagger: DottedWsdTagger) -> None:
    _, all_preds = tagger.wsd_tag("他<打>電話", hint="VC")
    assert {p.pred_class for p in all_preds.ex_preds} == {"06000101", "06000102"}


def test_wsd_tag_no_candidates(tagger: DottedWsdTagger) -> None:
    with pytest.raises(NoCandidatesError):
        tagger.wsd_tag("我去<哈佛>")


def test_dotted_tag_non_proper_noun_hint_does_not_fall_back(tagger: DottedWsdTagger) -> None:
    with pytest.raises(NoCandidatesError):
        tagger.dotted_tag("我去<哈佛>", hint="VC")


def test_rp_tag_with_dot_object_hint(tagger: DottedWsdTagger) -> None:
    top, all_preds = tagger.rp_tag("我去<哈佛>", hint="location*organization")
    assert {p.pred_class for p in all_preds.ex_preds} == {"location", "organization"}
    assert top.is_rp


def test_rp_tag_without_hint_uses_every_type_class(tagger: DottedWsdTagger) -> None:
    _, all_preds = tagger.rp_tag("我去<哈佛>")
    assert len(all_preds) == len(tagger.gloss_dict)


def test_rp_tag_unknown_hint(tagger: DottedWsdTagger) -> None:
    with pytest.raises(NoCandidatesError):
        tagger.rp_tag("我去<哈佛>", hint="not-a-type")


@pytest.mark.parametrize(
    ("text", "hint", "expect_rp"),
    [
        ("他<打>電話", None, False),  # has CWN senses -> WSD
        ("我去<哈佛>", None, True),  # no CWN senses -> RP fallback
        ("我去<哈佛>", "location*organization", True),
        ("他<打>電話", "VC", False),
        ("我去<哈佛>", "Nb", True),  # proper-noun POS hint still falls back to RP
        ("我去<台大>", "Nc", True),
    ],
)
def test_dotted_tag(tagger: DottedWsdTagger, text: str, hint: str | None, expect_rp: bool) -> None:
    top, _ = tagger.dotted_tag(text, hint)
    assert top.is_rp is expect_rp
