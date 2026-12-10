from typing import Any

import pytest

from CwnSenseTagger.preprocessing import (
    find_candidate_senses,
    get_target_word,
    is_pos_matched,
    make_input_text,
    simplify_pos,
)

from .conftest import FakeCwn


def test_make_input_text_marks_one_token() -> None:
    sentence = [("他", "Nh"), ("打", "VC"), ("電話", "Na")]
    assert make_input_text(1, sentence) == "他<打>電話"
    assert make_input_text(2, sentence) == "他打<電話>"


def test_get_target_word() -> None:
    assert get_target_word("他<打>電話") == "打"


@pytest.mark.parametrize("text", ["他打電話", "<>打電話"])
def test_get_target_word_requires_a_target(text: str) -> None:
    with pytest.raises(ValueError, match="No <marked> target"):
        get_target_word(text)


def test_get_target_word_allows_repeated_target() -> None:
    # 4% of the paper's WSD test examples mark the same word twice.
    assert get_target_word("一<條>魚和一<條>河") == "條"


def test_get_target_word_rejects_different_targets() -> None:
    with pytest.raises(ValueError, match="different ones"):
        get_target_word("<千>拜託、<萬>拜託")


@pytest.mark.parametrize(
    ("in_pos", "ref_pos", "expected"),
    [
        ("V", "VA", True),  # substring match
        ("Na", "Nc", True),  # both map to N
        ("Na", "VC", False),
        ("Nb", "Na", False),  # Nb is its own class
    ],
)
def test_is_pos_matched(in_pos: str, ref_pos: str, expected: bool) -> None:
    assert is_pos_matched(in_pos, ref_pos) is expected


@pytest.mark.parametrize(
    ("pos", "expected"),
    [("VA", "V"), ("Na", "N"), ("VH,nom", "V"), ("nom", "OTHER"), ("ZZZ", "OTHER")],
)
def test_simplify_pos(pos: str, expected: str) -> None:
    assert simplify_pos(pos) == expected


def test_find_candidate_senses_filters_pos_and_missing_examples(fake_cwn: FakeCwn) -> None:
    ids = [s.id for s in find_candidate_senses(fake_cwn, "打", "VC")]
    # 06000103 has only blank examples; 06000104 is Nf.
    assert ids == ["06000101", "06000102"]


def test_find_candidate_senses_without_pos_keeps_all_with_examples(fake_cwn: FakeCwn) -> None:
    ids = [s.id for s in find_candidate_senses(fake_cwn, "打", None)]
    assert ids == ["06000101", "06000102", "06000104"]


def test_find_candidate_senses_unknown_word(fake_cwn: FakeCwn) -> None:
    assert find_candidate_senses(fake_cwn, "哈佛", "Nb") == []


def _tiny_image() -> Any:
    from CwnGraph import CwnImage  # noqa: PLC0415

    lemmas = {"l1": "打", "l2": "打\n", "l3": "打開", "l4": "C++", "l5": "1.5", "l6": "打"}
    nodes: dict[str, dict[str, Any]] = {
        k: {"node_type": "lemma", "lemma": v} for k, v in lemmas.items()
    }
    edges: dict[tuple[str, str], dict[str, str]] = {}
    for i, lemma_id in enumerate(lemmas):
        sense_id = f"s{i}"
        nodes[sense_id] = {"node_type": "sense", "def": f"def {i}", "examples": [f"<x>{i}"]}
        edges[(lemma_id, sense_id)] = {"edge_type": "has_sense"}
    return CwnImage(nodes, edges, {})


# The lemmas of _tiny_image() are 打, 打\n, 打開, C++, 1.5 and 打, with senses s0 to s5. A word
# finds the lemmas spelled ``word`` or ``word + "\\n"``, as CwnGraph 0.4 did with ``^word$``,
# whatever the installed CwnGraph version.
@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("打", ["s0", "s1", "s5"]),
        ("打開", ["s2"]),
        ("C++", ["s3"]),
        ("1.5", ["s4"]),
        ("1x5", []),
        ("不在", []),
        ("打\n", ["s1"]),
        ("(", []),
        ("*", []),
        ("a|b", []),
    ],
)
def test_indexed_lookup_matches_words_literally(word: str, expected: list[str]) -> None:
    from CwnSenseTagger.preprocessing import _all_senses  # noqa: PLC0415

    assert [s.id for s in _all_senses(_tiny_image(), word)] == expected


class _NoWeakReferences:
    """Stands in for the WeakKeyDictionary when a graph cannot be weakly referenced."""

    def get(self, key: object) -> None:  # noqa: ARG002
        raise TypeError("cannot create weak reference")


@pytest.mark.parametrize(("word", "expected"), [("打", ["s0", "s1", "s5"]), ("C++", ["s3"])])
def test_lookup_without_weak_references(
    word: str, expected: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from CwnSenseTagger import preprocessing  # noqa: PLC0415

    monkeypatch.setattr(preprocessing, "_LEMMA_INDEX", _NoWeakReferences())
    assert [s.id for s in preprocessing._all_senses(_tiny_image(), word)] == expected


def test_words_with_regex_characters_do_not_raise() -> None:
    from CwnSenseTagger.preprocessing import _all_senses  # noqa: PLC0415

    cwn = _tiny_image()
    assert _all_senses(cwn, "(") == []
    assert [s.id for s in _all_senses(cwn, "C++")] == ["s3"]
    assert [s.id for s in _all_senses(cwn, "1.5")] == ["s4"]
    assert _all_senses(cwn, "1x5") == []


def test_indexed_lookup_sees_changes_after_clearing_the_cache() -> None:
    from CwnSenseTagger.preprocessing import (  # noqa: PLC0415
        _all_senses,
        clear_candidate_cache,
    )

    cwn = _tiny_image()
    assert [s.id for s in _all_senses(cwn, "打開")] == ["s2"]
    cwn.V["l3"]["lemma"] = "擊"
    clear_candidate_cache()
    assert [s.id for s in _all_senses(cwn, "擊")] == [s.id for s in cwn.find_all_senses("擊")]
    assert [s.id for s in _all_senses(cwn, "打開")] == []


def test_subclass_lookup_override_is_respected() -> None:
    from CwnGraph import CwnImage  # noqa: PLC0415

    from CwnSenseTagger.preprocessing import _all_senses  # noqa: PLC0415

    class NoSenses(CwnImage):  # type: ignore[misc]  # CwnGraph is untyped
        def find_all_senses(self, lemma: str) -> list[Any]:  # noqa: ARG002
            return []

    base = _tiny_image()
    assert _all_senses(NoSenses(base.V, base.E, {}), "打") == []
