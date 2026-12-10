"""``cwn-sense-tagger`` command-line interface.

Examples::

    cwn-sense-tagger "他打電話到谷歌找朋友。"            # raw text (needs [ckip])
    echo "他/Nh 打/VC 電話/Na" | cwn-sense-tagger --pretokenized
    cwn-sense-tagger --format jsonl < corpus.txt > senses.jsonl
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from typing import TYPE_CHECKING, TextIO

from . import __version__
from .constants import DEFAULT_MODEL_ID

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .model import DottedWsdTagger
    from .prediction import TaggedWord
    from .types import Token

__all__ = ["main"]

FORMATS = ("table", "tsv", "jsonl")
TSV_FIELDS = ("sentence", "word", "pos", "sense_id", "definition", "prob")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cwn-sense-tagger",
        description=(
            "Tag Chinese text with Chinese Wordnet senses and regular polysemy (dot) types. "
            "Text is read from the arguments or, if none are given, from standard input, "
            "one text per line."
        ),
    )
    parser.add_argument("text", nargs="*", help="text to tag (default: standard input)")
    parser.add_argument(
        "--pretokenized",
        action="store_true",
        help="treat input as segmented text: one sentence per line, as space-separated "
        '"word/POS" tokens (CKIP is not required)',
    )
    parser.add_argument(
        "--format", choices=FORMATS, default="table", help="output format (default: table)"
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL_ID, help="Hugging Face model ID or local path"
    )
    parser.add_argument("--revision", default=None, help="model revision: branch, tag or commit")
    parser.add_argument(
        "--device",
        default=None,
        help='device, such as "cpu" or "cuda:0" (default: CUDA if available)',
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="context-candidate pairs per forward pass (default: 32)",
    )
    parser.add_argument(
        "--precision",
        choices=("auto", "fp32", "bf16"),
        default="auto",
        help="numeric precision: bf16 on a supporting GPU and fp32 elsewhere (auto, the "
        "default), or forced; use fp32 to reproduce the paper's predictions exactly",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def parse_pretokenized(line: str) -> list[Token]:
    """Parse ``"他/Nh 打/VC"`` into ``[("他", "Nh"), ("打", "VC")]``."""
    tokens: list[Token] = []
    for item in line.split():
        word, sep, pos = item.rpartition("/")
        if not sep or not word or not pos:
            raise ValueError(f'Expected "word/POS", got {item!r}')
        tokens.append((word, pos))
    return tokens


def build_tagger(args: argparse.Namespace) -> DottedWsdTagger:
    from .model import DottedWsdTagger  # noqa: PLC0415 - keep --help and --version fast

    return DottedWsdTagger(
        args.model,
        device=args.device,
        revision=args.revision,
        batch_size=args.batch_size,
        precision=args.precision,
    )


def write(sentences: Sequence[Sequence[TaggedWord]], fmt: str, out: TextIO) -> None:
    if fmt == "jsonl":
        for sent in sentences:
            words = [w.to_dict() for w in sent]
            out.write(json.dumps({"words": words}, ensure_ascii=False) + "\n")
        return
    if fmt == "tsv":
        out.write("\t".join(TSV_FIELDS) + "\n")
    for sent_i, sent in enumerate(sentences):
        for w in sent:
            row = w.to_dict()
            if fmt == "tsv":
                values = [sent_i, *(row[k] for k in TSV_FIELDS[1:])]
                out.write("\t".join("" if v is None else str(v) for v in values) + "\n")
            else:
                prob = "" if w.prob is None else f"{w.prob:.4f}"
                out.write(f"{w.word}\t{w.pos}\t{w.sense_id or ''}\t{w.definition or ''}\t{prob}\n")
        if fmt == "table":
            out.write("\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    texts = list(args.text) or list(sys.stdin)
    lines = [line for text in texts for line in text.splitlines() if line.strip()]
    out = sys.stdout
    if not lines:
        write([], args.format, out)
        return 0

    try:
        # Libraries such as CwnGraph print download progress to stdout; keep it off
        # the data stream so that jsonl and tsv output stay parseable.
        with contextlib.redirect_stdout(sys.stderr):
            tokens = [parse_pretokenized(line) for line in lines] if args.pretokenized else None
            tagger = build_tagger(args)
            tagged = tagger.tag_tokens(tokens) if tokens is not None else tagger.tag_text(lines)
    except (ImportError, OSError, RuntimeError, ValueError) as err:
        parser.exit(2, f"cwn-sense-tagger: error: {err}\n")

    write(tagged, args.format, out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
