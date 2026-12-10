"""Constants shared by the public API.

This module must not import torch, transformers or CwnGraph, so that importing
``CwnSenseTagger`` remains fast and does not access the network.
"""

from typing import Final

DEFAULT_MODEL_ID: Final = "lopentu/google-bert-bert-base-chinese-DottedWSD"
"""Checkpoint loaded by :class:`~dotted_wsd.DottedWsdTagger` when none is given.

Chosen from Chen, Lian & Hsieh (2026): best average RPD accuracy (.869), WSD
by-instance accuracy (.861) within .003 of the 30x larger Llama-3.2-3B, and the
best accuracy on the large-scale ASBC all-words tagging task (94.5%).
"""

DEFAULT_CWN_IMAGE: Final = "v.2022.08.01"
"""Chinese Wordnet image the released checkpoints were trained and evaluated with."""

RP_POS_TAGS: Final = frozenset({"Nb", "Nc"})
"""POS tags (proper nouns, place nouns) that fall back to regular polysemy detection."""
