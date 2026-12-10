from __future__ import annotations

import re
import weakref
from functools import lru_cache
from itertools import chain
from typing import TYPE_CHECKING, Any

from .cwn_pos_map import cwn_pos_map
from .types import Pos, Token, Word

if TYPE_CHECKING:
    from collections.abc import Iterable

    from CwnGraph import CwnImage

__all__ = [
    "Pos",
    "Token",
    "Word",
    "clear_candidate_cache",
    "find_candidate_senses",
    "get_target_word",
    "is_pos_matched",
    "make_input_text",
    "simplify_pos",
]

_TARGET_RE = re.compile(r"<(.+?)>")


def is_pos_matched(in_pos: str, ref_pos: str) -> bool:
    """Whether an input POS tag is compatible with a CWN sense's POS tag.

    Matches when ``in_pos`` is a substring of ``ref_pos`` (``"V"`` in ``"VA"``) or
    both map to the same coarse class in :data:`cwn_pos_map`. Unknown tags map to
    ``"OTHER"``; this is the behaviour the released checkpoints were evaluated with.
    """
    if in_pos in ref_pos:
        return True
    return cwn_pos_map.get(in_pos, "OTHER") == cwn_pos_map.get(ref_pos, "OTHER")


def simplify_pos(pos: str) -> str:
    try:
        return cwn_pos_map[pos]
    except KeyError:
        poses = [x.strip(" ") for x in pos.split(",") if x.lower() != "nom"]
        if poses:
            return cwn_pos_map.get(poses[0], "OTHER")
        return "OTHER"


def make_input_text(tok_idx: int, sentence: list[Token]) -> str:
    """Join a segmented sentence and mark the token at ``tok_idx`` as ``<word>``."""
    words = [x[0] for x in sentence]
    words[tok_idx] = f"<{words[tok_idx]}>"
    return "".join(words)


def get_target_word(input_text: str) -> Word:
    """Return the ``<marked>`` target word in ``input_text``.

    The same word may be marked more than once (``"<條>…<條>"``), as in the paper's
    test data; marking two different words is ambiguous and rejected.

    Raises:
        ValueError: if there is no marked target, or different words are marked.
    """
    targets = _TARGET_RE.findall(input_text)
    if not targets:
        raise ValueError(f"No <marked> target word in input text: {input_text!r}")
    if len(set(targets)) > 1:
        raise ValueError(f"Expected one <marked> target word, found different ones: {targets}")
    return str(targets[0])


def _has_example(sense: Any) -> bool:
    return any(x.strip() for x in sense.all_examples())


# graph -> (number of nodes when built, lemma string -> lemma node IDs)
_LEMMA_INDEX: weakref.WeakKeyDictionary[Any, tuple[int, dict[str, list[str]]]] = (
    weakref.WeakKeyDictionary()
)


def _lemma_index(cwn: Any) -> dict[str, list[str]]:
    """Map each lemma string to its lemma node IDs, in the graph's node order.

    Built once per graph, and again if its number of nodes changes; after editing nodes in
    place, call :func:`clear_candidate_cache`. ``CwnImage.find_all_senses(w)`` matches lemmas
    with the regular expression ``^w$``, which for a ``w`` without special characters or
    newlines matches exactly ``w`` and ``w`` followed by one newline; the index reproduces both.
    """
    try:
        cached = _LEMMA_INDEX.get(cwn)
    except TypeError:  # the graph object cannot be weakly referenced: build without caching
        return _build_lemma_index(cwn)
    if cached is not None and cached[0] == len(cwn.V):
        return cached[1]
    index = _build_lemma_index(cwn)
    _LEMMA_INDEX[cwn] = (len(cwn.V), index)
    return index


def _build_lemma_index(cwn: Any) -> dict[str, list[str]]:
    index: dict[str, list[str]] = {}
    for node_id, data in cwn.V.items():
        if data.get("node_type") == "lemma":
            index.setdefault(data["lemma"].removesuffix("\n"), []).append(node_id)
    return index


def _uses_cwngraph_lookup(cwn: Any) -> bool:
    """Whether ``cwn`` finds senses with CwnGraph's own, unmodified lookup methods."""
    try:
        from CwnGraph.cwn_graph_utils import CwnGraphUtils  # noqa: PLC0415 - imported lazily
    except ImportError:
        return False
    cls = type(cwn)
    return (
        isinstance(cwn, CwnGraphUtils)
        and isinstance(getattr(cwn, "V", None), dict)
        and cls.find_all_senses is CwnGraphUtils.find_all_senses
        and cls.find_lemma is CwnGraphUtils.find_lemma
    )


def _all_senses(cwn: Any, word: str) -> list[Any]:
    """The CWN senses of the lemmas ``word`` and ``word + "\\n"``, in the graph's node order.

    These are the lemmas that CwnGraph 0.4's ``find_all_senses(w)`` matched with the regular
    expression ``^w$`` for a word without special characters, and the lookup the paper's
    results were produced with. That lookup scanned every lemma node (about 15 ms per call)
    and raised an error for words such as ``(`` or ``*``; CwnGraph 0.5 and later match the
    word exactly instead, without the ``word + "\\n"`` lemmas. To give the same candidates
    with every CwnGraph version, graphs that use CwnGraph's own lookup are served from a
    lemma index here, and every word is matched literally. Other graph objects (such as
    subclasses that override the lookup) are asked directly.
    """
    if not _uses_cwngraph_lookup(cwn):
        return list(cwn.find_all_senses(word))
    from CwnGraph.cwn_types import CwnLemma  # noqa: PLC0415 - CwnGraph is imported lazily

    if "\n" in word:  # rare; the index cannot hold these keys, so scan the lemmas
        wanted = (word, word + "\n")
        ids: Iterable[str] = (
            node_id
            for node_id, data in cwn.V.items()
            if data.get("node_type") == "lemma" and data["lemma"] in wanted
        )
    else:
        ids = _lemma_index(cwn).get(word, ())
    return list(chain.from_iterable(CwnLemma(v, cwn).senses for v in ids))


def clear_candidate_cache() -> None:
    """Forget cached candidate senses and lemma indexes.

    CWN images are treated as read-only. Call this after changing a graph's nodes or edges
    in place, so that later lookups see the change.
    """
    find_candidate_senses.cache_clear()
    _LEMMA_INDEX.clear()


@lru_cache(maxsize=1 << 18)
def find_candidate_senses(cwn: CwnImage, target_word: str, target_pos: Pos | None) -> list[Any]:
    """Find candidate CWN senses for ``target_word``.

    Only senses that have at least one example sentence are returned. When
    ``target_pos`` is given, senses whose POS is incompatible
    (see :func:`is_pos_matched`) are dropped.
    """
    senses = _all_senses(cwn, target_word)
    if target_pos:
        return [s for s in senses if is_pos_matched(target_pos, s.pos) and _has_example(s)]
    return [s for s in senses if _has_example(s)]
