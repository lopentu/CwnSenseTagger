from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    BertModel,
    PreTrainedTokenizerBase,
)

from CwnSenseTagger import model as model_mod
from CwnSenseTagger.model import DottedWsd, DottedWsdHf, DottedWsdTagger, _binary_scores

from .conftest import FakeCwn


@pytest.mark.parametrize(
    ("logits", "expected"),
    [
        (torch.tensor([1.0, 2.0]), [1.0, 2.0]),
        (torch.tensor([[0.0, 1.0], [5.0, 3.0]]), [1.0, 3.0]),
        (torch.tensor([[1.0], [2.0]]), [1.0, 2.0]),
    ],
)
def test_binary_scores(logits: torch.Tensor, expected: list[float]) -> None:
    assert _binary_scores(logits).tolist() == expected


def test_binary_scores_rejects_multiclass() -> None:
    with pytest.raises(ValueError, match="1 or 2 outputs"):
        _binary_scores(torch.zeros(2, 3))


def _encode(
    tokenizer: PreTrainedTokenizerBase, pairs: list[tuple[str, str]]
) -> dict[str, torch.Tensor]:
    ctx, cand = zip(*pairs, strict=True)
    return dict(tokenizer(list(ctx), list(cand), padding=True, return_tensors="pt"))


def test_fallback_model_singleton_batch(
    base_model: BertModel, tokenizer: PreTrainedTokenizerBase
) -> None:
    # Regression: an unrestricted squeeze() turned a batch of one into a 0-d tensor.
    model = DottedWsd(base_model).eval()
    out = model(**_encode(tokenizer, [("他<打>電話", "打,聯絡")]))
    assert out.logits.shape == (1,)


def test_fallback_model_ignores_padding(
    base_model: BertModel, tokenizer: PreTrainedTokenizerBase
) -> None:
    model = DottedWsd(base_model).eval()
    short = ("他<打>電話", "打,聯絡")
    long = ("我等一下<打>電話給你。", "打,使用通訊工具聯絡。,我等一下<打>電話給你。")
    with torch.no_grad():
        alone = model(**_encode(tokenizer, [short])).logits
        padded = model(**_encode(tokenizer, [short, long])).logits
    torch.testing.assert_close(alone[0], padded[0])


def test_fallback_model_loss(base_model: BertModel, tokenizer: PreTrainedTokenizerBase) -> None:
    out = DottedWsd(base_model)(**_encode(tokenizer, [("他", "打")]), labels=torch.tensor([1]))
    assert out.loss is not None
    assert out.loss.ndim == 0


def test_hf_wrapper_single_label_head(
    bert_config: BertConfig, tokenizer: PreTrainedTokenizerBase
) -> None:
    config = BertConfig(
        vocab_size=bert_config.vocab_size,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        num_labels=1,
    )
    head = BertForSequenceClassification(config).eval()
    inputs = _encode(tokenizer, [("他", "打"), ("我", "買")])
    assert head(**inputs).logits.shape == (2, 1)  # really a one-output head
    out = DottedWsdHf(head)(example_ids=torch.tensor([1, 2]), **inputs)
    assert out.logits.shape == (2,)


def test_fallback_model_half_precision_backbone(
    base_model: BertModel, tokenizer: PreTrainedTokenizerBase
) -> None:
    base_model.to(dtype=torch.bfloat16)
    model = DottedWsd(base_model).eval()
    out = model(**_encode(tokenizer, [("他<打>電話", "打,聯絡")]))
    assert out.logits.shape == (1,)


def test_is_transformers_classifier_handles_missing_architectures(
    tagger: DottedWsdTagger,
) -> None:
    assert not tagger.is_transformers_classifier(BertConfig())
    assert tagger.is_transformers_classifier(
        BertConfig(architectures=["BertForSequenceClassification"])
    )


def test_load_model_from_local_classifier(
    tmp_path: Path, classifier: BertForSequenceClassification, tagger: DottedWsdTagger
) -> None:
    classifier.save_pretrained(tmp_path)
    loaded = tagger.load_model(str(tmp_path))
    assert isinstance(loaded, DottedWsdHf)


def test_load_model_fallback_requires_state_dict(
    tmp_path: Path, base_model: BertModel, tagger: DottedWsdTagger
) -> None:
    base_model.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="pretrained_model_path"):
        tagger.load_model(str(tmp_path))


def test_load_model_fallback_with_state_dict(
    tmp_path: Path, base_model: BertModel, tagger: DottedWsdTagger
) -> None:
    base_model.save_pretrained(tmp_path / "base")
    trained = DottedWsd(base_model)
    torch.nn.init.constant_(trained.classifier.weight, 0.5)
    torch.save(trained.state_dict(), tmp_path / "dotted.pt")

    loaded = tagger.load_model(str(tmp_path / "base"), str(tmp_path / "dotted.pt"))
    assert isinstance(loaded, DottedWsd)
    torch.testing.assert_close(loaded.classifier.weight, trained.classifier.weight)


def test_load_tokenizer_falls_back_to_eos(
    monkeypatch: pytest.MonkeyPatch, tagger: DottedWsdTagger
) -> None:
    stub = SimpleNamespace(pad_token=None, eos_token="</s>")
    monkeypatch.setattr(
        model_mod, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *_a, **_k: stub)
    )
    assert tagger.load_tokenizer("any").pad_token == "</s>"


def test_load_tokenizer_without_pad_or_eos(
    monkeypatch: pytest.MonkeyPatch, tagger: DottedWsdTagger
) -> None:
    stub = SimpleNamespace(pad_token=None, eos_token=None)
    monkeypatch.setattr(
        model_mod, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *_a, **_k: stub)
    )
    with pytest.raises(ValueError, match="neither a pad_token nor an eos_token"):
        tagger.load_tokenizer("any")


def test_pad_token_id_is_synced_to_model(
    bert_config: BertConfig, tokenizer: PreTrainedTokenizerBase, fake_cwn: FakeCwn
) -> None:
    config = BertConfig(**{**bert_config.to_dict(), "pad_token_id": None})
    model = BertForSequenceClassification(config)
    tagger = DottedWsdTagger(model=model, tokenizer=tokenizer, cwn=fake_cwn, device="cpu")
    assert model.config.pad_token_id == tokenizer.pad_token_id
    assert isinstance(tagger.model, DottedWsdHf)


def test_injected_model_is_moved_to_device_and_eval(
    classifier: BertForSequenceClassification,
    tokenizer: PreTrainedTokenizerBase,
    fake_cwn: FakeCwn,
) -> None:
    classifier.train()
    # "meta" is available on every machine and differs from where the model starts.
    tagger = DottedWsdTagger(model=classifier, tokenizer=tokenizer, cwn=fake_cwn, device="meta")
    assert tagger.device == torch.device("meta")
    assert not tagger.model.training
    assert next(tagger.model.parameters()).device == torch.device("meta")


def test_rejects_bad_batch_size(
    classifier: BertForSequenceClassification,
    tokenizer: PreTrainedTokenizerBase,
    fake_cwn: FakeCwn,
) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        DottedWsdTagger(model=classifier, tokenizer=tokenizer, cwn=fake_cwn, batch_size=0)


def test_unavailable_cuda_device_raises(
    monkeypatch: pytest.MonkeyPatch,
    classifier: BertForSequenceClassification,
    tokenizer: PreTrainedTokenizerBase,
    fake_cwn: FakeCwn,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        DottedWsdTagger(model=classifier, tokenizer=tokenizer, cwn=fake_cwn, device="cuda:0")


def test_precision_auto_is_fp32_on_cpu(
    classifier: BertForSequenceClassification, tokenizer: PreTrainedTokenizerBase, fake_cwn: FakeCwn
) -> None:
    tagger = DottedWsdTagger(model=classifier, tokenizer=tokenizer, cwn=fake_cwn, device="cpu")
    assert tagger.precision == "fp32"


def test_precision_auto_checks_the_selected_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    import contextlib  # noqa: PLC0415

    current = {"device": 0}

    @contextlib.contextmanager
    def select(device: torch.device) -> Any:
        previous, current["device"] = current["device"], device.index
        yield
        current["device"] = previous

    monkeypatch.setattr(torch.cuda, "device", select)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: current["device"] == 1)
    assert model_mod._resolve_precision("auto", torch.device("cuda", 1)) == "bf16"
    assert model_mod._resolve_precision("auto", torch.device("cuda", 0)) == "fp32"


def test_precision_rejects_unknown_values_and_devices() -> None:
    with pytest.raises(ValueError, match="precision must be one of"):
        model_mod._resolve_precision("fp16", torch.device("cpu"))
    with pytest.raises(ValueError, match="bf16 is supported on CUDA and CPU"):
        model_mod._resolve_precision("bf16", torch.device("mps"))


def test_bf16_scores_are_close_to_fp32(
    classifier: BertForSequenceClassification, tokenizer: PreTrainedTokenizerBase, fake_cwn: FakeCwn
) -> None:
    fp32 = DottedWsdTagger(
        model=classifier, tokenizer=tokenizer, cwn=fake_cwn, device="cpu", precision="fp32"
    )
    bf16 = DottedWsdTagger(
        model=classifier, tokenizer=tokenizer, cwn=fake_cwn, device="cpu", precision="bf16"
    )
    instances = fp32.generate_rp_instances("他去<哈佛>", 1)
    a, b = fp32.predict(instances), bf16.predict(instances)
    assert b.dtype == np.float64
    np.testing.assert_allclose(a, b, atol=0.05)


@pytest.mark.parametrize(
    ("weights", "precision", "expected_weights", "autocast"),
    [
        (torch.float32, "fp32", torch.float32, False),
        (torch.float16, "fp32", torch.float32, False),
        (torch.bfloat16, "fp32", torch.float32, False),
        (torch.float32, "bf16", torch.float32, True),
        (torch.bfloat16, "bf16", torch.bfloat16, False),
        (torch.float16, "bf16", torch.float32, True),
    ],
)
def test_precision_reconciles_model_weights(
    classifier: BertForSequenceClassification,
    tokenizer: PreTrainedTokenizerBase,
    fake_cwn: FakeCwn,
    weights: torch.dtype,
    precision: str,
    expected_weights: torch.dtype,
    autocast: bool,
) -> None:
    tagger = DottedWsdTagger(
        model=classifier.to(dtype=weights),
        tokenizer=tokenizer,
        cwn=fake_cwn,
        device="cpu",
        precision=precision,  # type: ignore[arg-type]
    )
    assert model_mod._weight_dtypes(tagger.model) == {expected_weights}
    assert tagger._autocast is autocast
    scores = tagger.predict(tagger.generate_rp_instances("他去<哈佛>", 1))
    assert np.isfinite(scores).all()


def test_mixed_weight_dtypes_are_made_uniform(
    classifier: BertForSequenceClassification, tokenizer: PreTrainedTokenizerBase, fake_cwn: FakeCwn
) -> None:
    classifier.classifier.half()
    for precision in ("fp32", "bf16"):
        tagger = DottedWsdTagger(
            model=classifier,
            tokenizer=tokenizer,
            cwn=fake_cwn,
            device="cpu",
            precision=precision,
        )
        assert model_mod._weight_dtypes(tagger.model) == {torch.float32}
        assert np.isfinite(tagger.predict(tagger.generate_rp_instances("他去<哈佛>", 1))).all()


def test_fp32_ignores_an_outer_autocast(
    classifier: BertForSequenceClassification, tokenizer: PreTrainedTokenizerBase, fake_cwn: FakeCwn
) -> None:
    tagger = DottedWsdTagger(
        model=classifier, tokenizer=tokenizer, cwn=fake_cwn, device="cpu", precision="fp32"
    )
    instances = tagger.generate_rp_instances("他去<哈佛>", 1)
    expected = tagger.predict(instances)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        np.testing.assert_array_equal(tagger.predict(instances), expected)
