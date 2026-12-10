import argparse
import io
import json
import subprocess
import sys

import pytest
import torch

from CwnSenseTagger import cli
from CwnSenseTagger.model import DottedWsdTagger

# The autouse fixture below replaces cli.build_tagger; keep the real one for its own test.
REAL_BUILD_TAGGER = cli.build_tagger


@pytest.fixture(autouse=True)
def _use_fixture_tagger(monkeypatch: pytest.MonkeyPatch, tagger: DottedWsdTagger) -> None:
    monkeypatch.setattr(cli, "build_tagger", lambda _args: tagger)


def test_parse_pretokenized() -> None:
    assert cli.parse_pretokenized("他/Nh  打/VC 1/2/Neu") == [
        ("他", "Nh"),
        ("打", "VC"),
        ("1/2", "Neu"),
    ]


@pytest.mark.parametrize("bad", ["他", "他/", "/Nh"])
def test_parse_pretokenized_rejects_malformed(bad: str) -> None:
    with pytest.raises(ValueError, match="word/POS"):
        cli.parse_pretokenized(bad)


def test_pretokenized_table_from_stdin(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO("他/Nh 電話/Na\n\n我/Nh 哈佛/Nb\n"))
    assert cli.main(["--pretokenized"]) == 0
    blocks = capsys.readouterr().out.strip().split("\n\n")
    assert len(blocks) == 2  # blank lines in the input are skipped
    assert blocks[0].splitlines()[1] == "電話\tNa\t06000201\t傳遞聲音的通訊設備。\t1.0000"
    assert blocks[1].splitlines()[1].split("\t")[2].startswith("RP:")


def test_jsonl(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--pretokenized", "--format", "jsonl", "他/Nh 電話/Na"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["words"][1]["sense_id"] == "06000201"
    assert record["words"][0]["sense_id"] is None


def test_tsv(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--pretokenized", "--format", "tsv", "他/Nh 電話/Na"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "sentence\tword\tpos\tsense_id\tdefinition\tprob"
    assert lines[2].startswith("0\t電話\tNa\t06000201\t")


def test_bad_input_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--pretokenized", "他"])
    assert exc.value.code == 2
    assert "word/POS" in capsys.readouterr().err


def test_raw_text_without_ckip_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "ckip_transformers", None)
    monkeypatch.setitem(sys.modules, "ckip_transformers.nlp", None)
    with pytest.raises(SystemExit) as exc:
        cli.main(["他打電話。"])
    assert exc.value.code == 2
    assert "CwnSenseTagger[ckip]" in capsys.readouterr().err


def test_empty_input_does_not_load_the_tagger(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(_args: object) -> None:
        raise AssertionError("the tagger should not be built for empty input")

    monkeypatch.setattr(cli, "build_tagger", fail)
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n  \n"))
    assert cli.main(["--format", "jsonl"]) == 0
    assert capsys.readouterr().out == ""


def test_multiline_argument_is_split_into_sentences(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--pretokenized", "--format", "jsonl", "他/Nh 電話/Na\n我/Nh 哈佛/Nb"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 2


def test_library_stdout_does_not_corrupt_output(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tagger: DottedWsdTagger
) -> None:
    def noisy_build(_args: object) -> DottedWsdTagger:
        print("Downloading CWN image...")  # noqa: T201 - what CwnGraph does on a cold cache
        return tagger

    monkeypatch.setattr(cli, "build_tagger", noisy_build)
    assert cli.main(["--pretokenized", "--format", "jsonl", "他/Nh 電話/Na"]) == 0
    captured = capsys.readouterr()
    json.loads(captured.out)  # stdout is pure JSONL
    assert "Downloading" in captured.err


def test_invalid_device_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def bad_device(_args: object) -> None:
        torch.device("nonsense")

    monkeypatch.setattr(cli, "build_tagger", bad_device)
    with pytest.raises(SystemExit) as exc:
        cli.main(["--pretokenized", "他/Nh"])
    assert exc.value.code == 2
    assert "nonsense" in capsys.readouterr().err


def test_unavailable_cuda_exits_2(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tagger: DottedWsdTagger,
) -> None:
    def build(args: argparse.Namespace) -> DottedWsdTagger:
        return DottedWsdTagger(
            model=tagger.model, tokenizer=tagger.tokenizer, cwn=tagger.cwn, device=args.device
        )

    monkeypatch.setattr(cli, "build_tagger", build)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as exc:
        cli.main(["--pretokenized", "--device", "cuda:0", "他/Nh"])
    assert exc.value.code == 2
    assert "CUDA is not available" in capsys.readouterr().err


def test_precision_flag_reaches_the_tagger(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    class Recorder:
        def __init__(self, *_args: object, **kwargs: object) -> None:
            seen.update(kwargs)

    monkeypatch.setattr("CwnSenseTagger.model.DottedWsdTagger", Recorder)
    args = cli._parser().parse_args(["--precision", "fp32", "x"])
    REAL_BUILD_TAGGER(args)
    assert seen["precision"] == "fp32"
    assert cli._parser().parse_args(["x"]).precision == "auto"


def test_version_and_help_run_as_module() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "CwnSenseTagger", "--version"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert out.startswith("cwn-sense-tagger 1.")
    help_text = subprocess.run(
        [sys.executable, "-m", "CwnSenseTagger", "--help"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "--pretokenized" in help_text
