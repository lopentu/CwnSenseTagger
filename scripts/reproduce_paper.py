"""Reproduce the WSD by-example accuracy of Chen, Lian & Hsieh (2026), Table 7.

The script runs the tagger on the paper's by-example WSD test set (9,152 examples),
with and without POS hints, using the same procedure as the paper's ``dwsd_eval.py``.
For each example, ``wsd_tag`` is applied to the marked sentence and the top candidate
is compared with the gold CWN sense ID.

The test set (``wsd_examples.csv``) is distributed with the paper's data rather than
with this package, because its sentences are taken from the Academia Sinica Balanced
Corpus.

Run it from a checkout, so that it tests the code in the working tree:

    uv run python scripts/reproduce_paper.py path/to/wsd_examples.csv
    uv run python scripts/reproduce_paper.py wsd_examples.csv \\
        --model lopentu/ckiplab-bert-base-chinese-DottedWSD

Expected by-example accuracy (POS hint / no POS hint):
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

from CwnSenseTagger import DEFAULT_MODEL_ID, DottedWsdTagger, NoCandidatesError

# By-example accuracy, with and without POS hints, from the paper's saved evaluation
# outputs (Table 7 and Figures 1-2 report these rounded to three decimals).
EXPECTED: dict[str, tuple[float, float]] = {
    "lopentu/google-bert-bert-base-chinese-DottedWSD": (0.8189, 0.8139),
    "lopentu/ckiplab-bert-base-chinese-DottedWSD": (0.8089, 0.7984),
    "lopentu/MoritzLaurer-mDeBERTa-v3-base-xnli-multilingual-nli-2mil7-DottedWSD": (0.7971, 0.7790),
    "lopentu/MoritzLaurer-mDeBERTa-v3-base-mnli-xnli-DottedWSD": (0.7971, 0.7732),
    "lopentu/microsoft-deberta-v3-large-DottedWSD": (0.7878, 0.7623),
    "lopentu/IDEA-CCNL-Erlangshen-DeBERTa-v2-97M-Chinese-DottedWSD": (0.7439, 0.7122),
    "lopentu/microsoft-mdeberta-v3-base-DottedWSD": (0.7218, 0.6864),
    "lopentu/microsoft-deberta-v3-base-DottedWSD": (0.7078, 0.6593),
    "lopentu/yentinglin-bert-base-zhtw-DottedWSD": (0.6106, 0.5214),
    "lopentu/microsoft-deberta-v3-small-DottedWSD": (0.5798, 0.5046),
}
__doc__ = (__doc__ or "") + "\n".join(
    f"    {m.removeprefix('lopentu/')}: {p:.3f} / {n:.3f}" for m, (p, n) in EXPECTED.items()
)
TOLERANCE = 0.0015  # a few examples out of 9,152


def evaluate(tagger: DottedWsdTagger, rows: list[dict[str, str]], use_pos_hint: bool) -> float:
    correct = 0
    for i, row in enumerate(rows, 1):
        try:
            hint = row["test_pos"] if use_pos_hint else None
            top, _ = tagger.wsd_tag(row["test_sentence"], hint=hint)
            correct += top.pred_class == row["test_sense_id"]
        except (NoCandidatesError, ValueError):
            pass  # counted as wrong, like the paper's sentinel prediction
        if i % 1000 == 0:
            print(f"  {i}/{len(rows)}", file=sys.stderr, flush=True)
    return correct / len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("examples", type=Path, help="wsd_examples.csv from the paper's data")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None, help="only the first N examples")
    args = parser.parse_args()

    with args.examples.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))[: args.limit]
    # float32, as in the paper; the package default (bfloat16 on a GPU) differs on near-ties.
    tagger = DottedWsdTagger(
        args.model, device=args.device, batch_size=args.batch_size, precision="fp32"
    )

    results = {}
    for use_hint, label in ((True, "POS hint"), (False, "no POS hint")):
        start = time.time()
        results[use_hint] = evaluate(tagger, rows, use_hint)
        print(f"{label:12s} accuracy = {results[use_hint]:.4f}  ({time.time() - start:.0f}s)")

    expected = EXPECTED.get(args.model)
    if expected is None or args.limit is not None:
        return 0
    ok = all(abs(results[h] - e) <= TOLERANCE for h, e in zip((True, False), expected, strict=True))
    print(f"paper: {expected[0]:.4f} / {expected[1]:.4f}  ->  {'MATCH' if ok else 'DIFFERS'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
