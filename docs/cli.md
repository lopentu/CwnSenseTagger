# Command line

The `cwn-sense-tagger` command, also available as `python -m CwnSenseTagger`, tags text given
as arguments or on standard input.

```console
$ cwn-sense-tagger "他打電話到谷歌找朋友。"
他      Nh      05238501        代指自己和對方以外的第三人。    0.6887
打電話  VB      06674601        利用電話裝置與人通話。          1.0000
到      P       04000705        引介位移的終點。                0.9457
谷歌    Nb      RP:location     所在的地方。                    0.9249
找      VC      06558903        和後述對象連繫以進行特定活動。  0.9659
朋友    Na      03031601        互相熟識或有交情的人。          1.0000
。      PERIODCATEGORY
```

## Input

By default, each argument or each line of standard input is treated as raw text. Raw text
requires the `[ckip]` extra.

With `--pretokenized`, each line is one sentence of space-separated `word/POS` tokens, such as
`他/Nh 打/VC 電話/Na`. CKIP is not required in this mode.

## Output

| `--format` | Output |
|---|---|
| `table` (default) | word, POS, sense ID, definition and probability, with a blank line between sentences |
| `tsv` | the same columns with a header row and a sentence index, for spreadsheets and pandas |
| `jsonl` | one JSON object per sentence: `{"words": [{"word", "pos", "sense_id", "definition", "prob", "is_rp"}, ...]}` |

```console
$ cwn-sense-tagger --format jsonl < corpus.txt > senses.jsonl
```

## Options

```text
--model MODEL         model id or local path (default: lopentu/google-bert-bert-base-chinese-DottedWSD)
--revision REVISION   model revision to pin
--device DEVICE       e.g. "cpu", "cuda:0" (default: auto)
--batch-size N        pairs per forward pass (default: 32)
--precision P         auto (bf16 on a supporting GPU, else fp32), fp32 or bf16 (default: auto)
--version
```

Errors, such as malformed `--pretokenized` input or a missing `[ckip]` extra, cause the command
to exit with status 2.
