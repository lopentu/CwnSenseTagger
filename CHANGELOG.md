# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `SenseLookup`, the protocol that the `cwn` argument of `DottedWsdTagger` accepts: a
  `CwnImage` or any hashable object with `find_all_senses(word)`. Before, the argument was
  annotated as `CwnImage` only, although other objects were already supported; with
  CwnGraph 0.6, which is typed, type checkers rejected them.

### Fixed

- Candidate senses are the same with CwnGraph 0.5 and later, whose `find_all_senses()`
  matches words literally. Words containing a newline, and graph objects that cannot be
  weakly referenced, were looked up through `find_all_senses()` with a regular-expression
  escaped word, which these versions do not match; both are now looked up in the lemma index
  or the lemma nodes directly. The tests no longer depend on the installed CwnGraph version.

## [1.0.0] - 2026-12-10

This release replaces the original tagger with the dotted WSD models of Chen, Lian & Hsieh
(2026), *Natural Language Processing* 32(4), <https://doi.org/10.1017/nlp.2026.10033>.

### Added

- `DottedWsdTagger`: CWN word sense disambiguation with regular-polysemy (dot type)
  detection for proper nouns (`Nb`/`Nc`), ported from
  [`lopentu/dotted-wsd-public`](https://github.com/lopentu/dotted-wsd-public).
- Support for the released encoder `lopentu/*-DottedWSD` checkpoints on the Hugging Face Hub.
  The default is `lopentu/google-bert-bert-base-chinese-DottedWSD`.
- `tag_text()`, which tags raw text. The text is split into sentences, which are segmented
  and POS-tagged with CKIP (`pip install "CwnSenseTagger[ckip]"`) or a user-supplied callable.
- The `cwn-sense-tagger` command-line tool (also `python -m CwnSenseTagger`), with `table`,
  `tsv` and `jsonl` output and raw or `--pretokenized` input.
- `TaggedWord` results with `sense_id`, `definition`, `prob`, `is_rp` and `to_dict()`,
  returned by `tag_text()` and `tag_tokens()`.
- `predict_sentences()`, which returns structured per-token results. Candidates are scored in
  batches across sentences.
- The `device`, `revision`, `batch_size`, `precision` and `cwn` options. By default the
  tagger computes in bfloat16 on a CUDA GPU that supports it (about three times faster) and
  in float32 elsewhere; `precision="fp32"` reproduces the paper's predictions exactly.
- `NoCandidatesError`, raised when a target word has no candidate senses or types.
- Type annotations (`py.typed`), an offline test suite, CI on Python 3.11–3.14 (Linux, macOS,
  Windows), and releases through PyPI trusted publishing with attestations.

### Changed

- **Breaking:** Python 3.11 or later and torch 2.6 or later are required.
- **Breaking:** `senseTag()` and `senseTag_batched()` now use the 1.0 models and are
  deprecated. For proper nouns resolved by RPD, `sense_id` is `"RP:<type>"`.
- Importing `CwnSenseTagger` no longer imports torch, transformers or CwnGraph.
- Tagging is faster. Candidate senses are found through an index of the CWN lemmas instead
  of a regular-expression scan of every lemma, and pairs are scored in batches of similar
  length. Results are unchanged; on 600 ASBC sentences, throughput rose from 10 to 28
  sentences per second on an RTX A5000.
- Logging uses the standard `logging` module.

### Fixed

- Sentences containing 「數目」 and similar words no longer cause an error
  ([#1](https://github.com/lopentu/CwnSenseTagger/issues/1)).
- Words containing regular-expression characters, such as `(`, `*` or `+`, no longer raise
  `re.error`; their senses are looked up by exact spelling (before, CwnGraph treated the word
  as a pattern, so that `1.5` also matched `1x5`).
- The following issues in `dwsd-beta` and the paper code are fixed:
  - The softmax over candidates is numerically stable.
  - Classifier heads with a single output are supported.
  - The fallback model handles batches of one.
  - Padding no longer changes the fallback model's scores.
  - Models passed to the tagger are moved to its device.
  - State dicts saved on a GPU load on a CPU.
  - `InstancePredictions.predictions()` returns strings.
  - Input that marks two different `<target>` words raises an error instead of using the
    first one.

### Removed

- The 0.1.x model, CWN graph utilities and Google Drive download code.
- The `dwsd-beta/` folder, `get_wsd.py` and `dwsd.ipynb` (see `examples/`).

## [0.1.6] - 2021-04-03

This is the last release of the original BERT tagger. To install it, run
`pip install "CwnSenseTagger<1"`.

[Unreleased]: https://github.com/lopentu/CwnSenseTagger/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/lopentu/CwnSenseTagger/releases/tag/v1.0.0
[0.1.6]: https://pypi.org/project/CwnSenseTagger/0.1.6/
