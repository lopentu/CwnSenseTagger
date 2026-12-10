# CwnSenseTagger

CwnSenseTagger assigns [Chinese Wordnet (CWN)](https://lopentu.github.io/CwnWeb/) senses to
words in Taiwan Mandarin text (word sense disambiguation, WSD). For proper nouns, it also
performs regular polysemy detection (RPD), which determines whether a name refers to a
location, an organization, its members, or another type.

Install it from [PyPI](https://pypi.org/project/CwnSenseTagger/):

```bash
pip install "CwnSenseTagger[ckip]"
```

```python
from CwnSenseTagger import DottedWsdTagger

tagger = DottedWsdTagger()
for word in tagger.tag_text("他打電話到谷歌找朋友。")[0]:
    print(word.word, word.sense_id, word.definition, word.prob)
```

```text
他      05238501     代指自己和對方以外的第三人。     0.6887
打電話  06674601     利用電話裝置與人通話。           1.0
到      04000705     引介位移的終點。                 0.9457
谷歌    RP:location  所在的地方。                     0.9249
找      06558903     和後述對象連繫以進行特定活動。   0.9659
朋友    03031601     互相熟識或有交情的人。           1.0
。      None         None                             None
```

The documentation covers the following topics:

- [Usage](usage.md): raw text, segmented input, single words, options and offline use.
- [Command line](cli.md): the `cwn-sense-tagger` tool for files and pipelines.
- [Models](models.md): the released checkpoints and their accuracy.
- [API reference](api.md).

CwnSenseTagger 1.0 is based on the models of Chen, Lian & Hsieh (2026),
[*Balancing accuracy and efficiency: Evaluating encoder- and decoder-based models for word sense
disambiguation and regular polysemy detection*](https://doi.org/10.1017/nlp.2026.10033),
Natural Language Processing 32(4), 451–469. Please cite it if you use this package.
