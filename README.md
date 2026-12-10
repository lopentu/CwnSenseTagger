[![PyPI](https://img.shields.io/pypi/v/CwnSenseTagger)](https://pypi.org/project/CwnSenseTagger/)
[![CI](https://github.com/lopentu/CwnSenseTagger/actions/workflows/ci.yml/badge.svg)](https://github.com/lopentu/CwnSenseTagger/actions/workflows/ci.yml)
[![Python](https://img.shields.io/pypi/pyversions/CwnSenseTagger)](https://pypi.org/project/CwnSenseTagger/)
[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/paper-NLP%202026-b31b1b.svg)](https://doi.org/10.1017/nlp.2026.10033)

# CwnSenseTagger

CwnSenseTagger assigns [Chinese Wordnet (CWN)](https://lopentu.github.io/CwnWeb/) senses to
words in Taiwan Mandarin text (word sense disambiguation, WSD). For proper nouns, it also
performs regular polysemy detection (RPD), which determines whether a name such as 哈佛 refers
to a location, an organization, its members, or another type.

Version 1.0 is based on the dotted WSD models of
[Chen, Lian & Hsieh (2026)](https://doi.org/10.1017/nlp.2026.10033) and replaces the 0.1.x
tagger. See [Upgrading from 0.1.x](#upgrading-from-01x).

## Installation

CwnSenseTagger is published on [PyPI](https://pypi.org/project/CwnSenseTagger/)
([release history](https://pypi.org/project/CwnSenseTagger/#history)).

```bash
pip install "CwnSenseTagger[ckip]"   # with CKIP segmentation, to tag raw text
pip install CwnSenseTagger           # if your text is already segmented and POS-tagged
```

CwnSenseTagger requires Python 3.11 or later. For GPU inference, first install the
[PyTorch build](https://pytorch.org/get-started/locally/) for your CUDA version. With uv, use
`uv add` in place of `pip install`.

## Quick start

```python
from CwnSenseTagger import DottedWsdTagger

tagger = DottedWsdTagger()  # downloads the default model and the CWN image on first use

for word in tagger.tag_text("他打電話到谷歌找朋友。")[0]:
    print(word.word, word.pos, word.sense_id, word.definition, word.prob)
# 他     Nh   05238501     代指自己和對方以外的第三人。       0.6887
# 打電話 VB   06674601     利用電話裝置與人通話。             1.0
# 到     P    04000705     引介位移的終點。                   0.9457
# 谷歌   Nb   RP:location  所在的地方。                       0.9249
# 找     VC   06558903     和後述對象連繫以進行特定活動。     0.9659
# 朋友   Na   03031601     互相熟識或有交情的人。             1.0
# 。     PERIODCATEGORY   None   None   None
```

`tag_text` splits the text into sentences, segments and POS-tags them with
[CKIP](https://github.com/ckiplab/ckip-transformers), and returns one list of `TaggedWord`
objects per sentence. `sense_id` is a CWN sense ID, or `RP:<type>` when a proper noun is
resolved by regular polysemy detection. In the example, 谷歌 (Google) has no CWN entry, so it
is assigned a dot type instead of a sense. Words without candidates have `sense_id=None`.

The probability is relative to the other candidates for the same word (a softmax over the
candidates); it is not a calibrated confidence score. `word.to_dict()` returns a dictionary
suitable for JSON serialization.

### Command line

```console
$ cwn-sense-tagger "他打電話到谷歌找朋友。"
他      Nh      05238501        代指自己和對方以外的第三人。    0.6887
打電話  VB      06674601        利用電話裝置與人通話。          1.0000
...
$ cwn-sense-tagger --format jsonl < corpus.txt > senses.jsonl     # one line of input per text
$ echo "他/Nh 打/VC 電話/Na" | cwn-sense-tagger --pretokenized      # already segmented
```

The output format is `table` (default), `tsv` or `jsonl`. Other options are `--model`,
`--device`, `--revision`, `--batch-size` and `--precision`; run `cwn-sense-tagger --help` for details. The
tool can also be run as `python -m CwnSenseTagger`.

### Segmented input

Sentences that are already segmented and POS-tagged (ASBC/CKIP tag set) can be passed
directly, without CKIP:

```python
sentences = [[("他", "Nh"), ("打", "VC"), ("電話", "Na"), ("到", "P"), ("谷歌", "Nb")]]

tagger.tag_tokens(sentences)  # list of TaggedWord per sentence
tagger.sense_tag(sentences)  # (word, pos, "[sense_id] definition (prob)") tuples
tagger.predict_sentences(sentences)  # ExamplePrediction or None per token
```

### Tagging one word

Mark the target word with `<...>`:

```python
top, candidates = tagger.wsd_tag("他<打>電話給我", hint="VC")  # hint: optional POS filter
print(top.prediction())
print(candidates.top_k(3))

top, _ = tagger.rp_tag("他最近為了<谷歌>的股價煩惱", hint="organization*location")  # dot-type hint
top, _ = tagger.dotted_tag("我去<谷歌>上班")  # WSD, falling back to RPD if CWN has no senses
```

`wsd_tag`, `rp_tag` and `dotted_tag` raise `CwnSenseTagger.NoCandidatesError` when the
target word has no candidate senses or types.

### Options

```python
DottedWsdTagger(
    "lopentu/ckiplab-bert-base-chinese-DottedWSD",  # any released checkpoint, or a local path
    device="cuda:1",  # default: CUDA if available, else CPU
    revision="main",  # pin a model revision (branch, tag or commit)
    batch_size=64,  # candidate pairs per forward pass
    precision="auto",  # bf16 on a supporting GPU, else fp32; "fp32" or "bf16" to force one
)
```

With the default `precision="auto"`, the tagger computes in bfloat16 on a CUDA GPU that
supports it, which is about three times faster than float32. On the paper's WSD test set
(9,152 examples) it changes 0.2–0.3% of predictions, all between nearly tied senses, and
accuracy by at most 0.04 percentage points (0.8188 and 0.8135 instead of 0.8189 and 0.8139,
with and without the POS hint). Use `precision="fp32"` (CLI: `--precision fp32`) to reproduce
the paper's predictions exactly.

## Models

All checkpoints are available on the Hugging Face Hub under
[`lopentu`](https://huggingface.co/lopentu). Accuracies are from Chen, Lian & Hsieh (2026),
Tables 7 and 8, on the held-out WSD and RPD test sets.

| Checkpoint (`lopentu/…-DottedWSD`) | Type | WSD (by instance) | RPD (avg.) |
|---|---|---|---|
| **`google-bert-bert-base-chinese`** (default) | encoder | .861 | **.869** |
| `ckiplab-bert-base-chinese` | encoder | .850 | .861 |
| `MoritzLaurer-mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` | encoder | .840 | .850 |
| `microsoft-deberta-v3-large` | encoder | .829 | .858 |
| `IDEA-CCNL-Erlangshen-DeBERTa-v2-97M-Chinese` | encoder | .791 | .837 |
| `yentinglin-bert-base-zhtw` | encoder | .656 | .765 |
| `meta-llama-Llama-3.2-3B` | decoder | **.864** | .828 |
| `gemma-2-2b` | decoder | .845 | .845 |
| `SmolLM-Chinese-180M` | decoder | .770 | .841 |

The default model has the highest RPD accuracy, and its WSD accuracy is within .003 of
Llama-3.2-3B, a model 30 times larger. In the paper's large-scale tagging of the Academia
Sinica Balanced Corpus, it also achieved the highest accuracy (94.5%), with one-eighth of the
carbon emissions of Llama-3.2-3B.

The encoder checkpoints are supported by `DottedWsdTagger` as shown above. The decoder
checkpoints have not been tested with version 1.0. They were trained with customized
tokenizers (see `tokenizers/` in the paper's code), and the Gemma and Llama repositories also
contain LoRA adapters. To use them or to reproduce their published results, use
[`lopentu/dotted-wsd-public`](https://github.com/lopentu/dotted-wsd-public).

## Downloads, caching and offline use

On first use, the tagger downloads the following:

- the model, through Hugging Face (cached in `~/.cache/huggingface`; see `HF_HOME`);
- the CWN image `v.2022.08.01`, the version used to evaluate the models, through
  [CwnGraph](https://github.com/lopentu/CwnGraph) (cached in `~/.cwn_graph`);
- with `tag_text`, the CKIP models.

Later runs use the cached files and do not require network access. Setting `HF_HUB_OFFLINE=1`
prevents Hugging Face from contacting the Hub; it does not affect CwnGraph, which downloads
only when its cache is missing. To avoid the CWN download, pass a loaded image:
`DottedWsdTagger(cwn=CwnImage.load(...))`.

Importing `CwnSenseTagger` does not load torch, transformers or CwnGraph. They are loaded when
first needed.

## Upgrading from 0.1.x

Version 0.1.x (2020–2021) used a single BERT model downloaded from Google Drive and did not
perform regular polysemy detection. Its entry point is still available and issues a
`DeprecationWarning`:

```python
from CwnSenseTagger import senseTag

senseTag(sentences)  # [[word, pos, sense_id, definition], ...] per sentence
```

`senseTag` now uses the 1.0 models. For proper nouns resolved by RPD, `sense_id` is
`"RP:<type>"`. The function will be removed in version 2.0; use
`DottedWsdTagger().tag_tokens()` instead. To keep using the 0.1.x models, install
`CwnSenseTagger<1`.

The `dwsd-beta/` folder added in 2024 (imported with `from dotted_wsd import DottedWsdTagger`
after editing `sys.path`) has been replaced by this package, which keeps the same method names.

## Development

```bash
git clone https://github.com/lopentu/CwnSenseTagger
cd CwnSenseTagger
uv sync                       # creates .venv with the dev tools
uv run pytest                 # offline tests (fake CWN + tiny random BERT)
uv run pytest -m network      # end-to-end tests with the real model and CWN image
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

The release procedure is described in [RELEASING.md](RELEASING.md), and changes are listed in
[CHANGELOG.md](CHANGELOG.md).

## Citation

If you use CwnSenseTagger in your work, please cite:

```bibtex
@article{Chen_Lian_Hsieh_2026,
  title   = {Balancing accuracy and efficiency: Evaluating encoder- and decoder-based models for word sense disambiguation and regular polysemy detection},
  author  = {Chen, Pin-Er and Lian, Da-Chen and Hsieh, Shu-Kai},
  journal = {Natural Language Processing},
  volume  = {32},
  number  = {4},
  pages   = {451--469},
  year    = {2026},
  doi     = {10.1017/nlp.2026.10033}
}
```

## License

The code is released under [GPL-3.0-only](LICENSE). The model checkpoints and the CWN data
are not covered by this license. Each is subject to the license of its source, as stated on its
model card or in CwnGraph.

## Acknowledgements

We thank Po-Wen Chen (b05902117@ntu.edu.tw) and Yu-Yu Wu (b06902104@ntu.edu.tw) for
contributions in developing the original 0.1.x model.
