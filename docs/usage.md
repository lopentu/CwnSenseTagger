# Usage

## Raw text

```python
from CwnSenseTagger import DottedWsdTagger

tagger = DottedWsdTagger()
sentences = tagger.tag_text("他打電話到谷歌找朋友。這家公司在台北也有辦公室。")
```

`tag_text` accepts a string or a list of strings. It splits the input into sentences at line
breaks and sentence-final punctuation (。！？；), segments and POS-tags the sentences with
[CKIP](https://github.com/ckiplab/ckip-transformers), and returns one list of
[`TaggedWord`][CwnSenseTagger.prediction.TaggedWord] objects per sentence. Each `TaggedWord`
has the following attributes:

| Attribute | Meaning |
|---|---|
| `word`, `pos` | the segmented word and its ASBC/CKIP POS tag |
| `sense_id` | CWN sense ID; `RP:<type>` for a regular polysemy prediction; `None` if the word has no candidates |
| `definition` | CWN definition, or the Chinese gloss of the dot type |
| `prob` | probability relative to the other candidates for the same word |
| `is_rp` | whether the prediction is a dot type |
| `to_dict()` | the attributes above as a dictionary suitable for JSON serialization |

CKIP requires the `[ckip]` extra. To use a different segmenter, pass a callable that maps a list
of sentences to lists of `(word, pos)` pairs: `tag_text(text, preprocessor=my_segmenter)`.

## How words are tagged

A word is disambiguated among its CWN senses that have at least one example sentence and a
compatible part of speech. If only one sense qualifies, it is assigned with probability 1 and
the model is not run. Proper nouns (`Nb`, `Nc`) that are not in CWN are classified into
regular polysemy types, such as `location` or `organization`. All other words receive no
prediction.

## Segmented input

Text that is already segmented and POS-tagged can be passed directly, without CKIP:

```python
sentences = [[("他", "Nh"), ("打", "VC"), ("電話", "Na"), ("到", "P"), ("谷歌", "Nb")]]

tagger.tag_tokens(sentences)  # list of TaggedWord per sentence
tagger.sense_tag(sentences)  # (word, pos, "[sense_id] definition (prob)") tuples
tagger.predict_sentences(sentences)  # ExamplePrediction or None per token
```

Candidates from all sentences in a call are scored in shared batches, so passing many
sentences per call is faster than calling the tagger once per sentence.

## One word at a time

Mark the target with `<...>`:

```python
top, candidates = tagger.wsd_tag("他<打>電話給我", hint="VC")  # hint: optional POS filter
print(top.prediction())  # [05229179] 利用電話裝置與人通話。 (0.9002)
print(candidates.top_k(3))

top, _ = tagger.rp_tag("他最近為了<谷歌>的股價煩惱", hint="organization*location")
top, _ = tagger.dotted_tag("我去<谷歌>上班")  # WSD, falling back to RPD
```

These methods raise [`NoCandidatesError`][CwnSenseTagger.errors.NoCandidatesError] when the
target word has no candidate senses or types.

## Options

```python
DottedWsdTagger(
    "lopentu/ckiplab-bert-base-chinese-DottedWSD",  # a released checkpoint or a local path
    device="cuda:1",  # default: CUDA if available, else CPU
    revision="main",  # pin a model revision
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

## Downloads and offline use

On first use, the tagger downloads the model through Hugging Face (cached in
`~/.cache/huggingface`; see `HF_HOME`) and the CWN image `v.2022.08.01` through
[CwnGraph](https://github.com/lopentu/CwnGraph) (cached in `~/.cwn_graph`). CKIP downloads its
models the first time `tag_text` is called. Later runs use the cached files and do not
require network access. Setting `HF_HUB_OFFLINE=1` prevents Hugging Face from contacting the
Hub; it does not affect CwnGraph, which downloads only when its cache is missing.

Importing `CwnSenseTagger` does not load torch, transformers or CwnGraph. They are loaded when
first needed.
