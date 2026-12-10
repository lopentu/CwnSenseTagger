# Upgrading from 0.1.x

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
