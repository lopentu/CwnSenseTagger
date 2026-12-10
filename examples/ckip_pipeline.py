"""Tag raw text and export the result as a pandas DataFrame.

pip install "CwnSenseTagger[ckip]" pandas
python examples/ckip_pipeline.py "他打電話到谷歌找朋友。這家公司在台北也有辦公室。"
"""

from __future__ import annotations

import sys

import pandas as pd

from CwnSenseTagger import DottedWsdTagger


def tag_texts(texts: list[str]) -> pd.DataFrame:
    tagger = DottedWsdTagger()
    rows = [
        {"sentence": sent_i, **word.to_dict()}
        for sent_i, sentence in enumerate(tagger.tag_text(texts))
        for word in sentence
    ]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    texts = sys.argv[1:] or ["他打電話到谷歌找朋友。"]
    print(tag_texts(texts).to_string(index=False))
