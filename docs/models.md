# Models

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

To verify the default model against the paper, see
[`scripts/reproduce_paper.py`](https://github.com/lopentu/CwnSenseTagger/blob/master/scripts/reproduce_paper.py).
