import numpy as np
import pytest

from CwnSenseTagger.prediction import ExamplePrediction, InstancePredictions, softmax
from CwnSenseTagger.types import RpInstanceForInference, WsdInstanceForInference


def _wsd(sense_id: str, definition: str = "定義。") -> WsdInstanceForInference:
    return WsdInstanceForInference(
        example_id=1,
        example_type="wsd",
        target_word="打",
        probe="他<打>電話",
        sense_id=sense_id,
        target_pos="VC",
        cwn_pos="VC",
        simplified_pos="VC",
        sense_def=definition,
        sense_refex="例句。",
    )


def _rp(type_en: str) -> RpInstanceForInference:
    return RpInstanceForInference(
        example_id=1,
        example_type="rp",
        target_word="哈佛",
        probe="去<哈佛>",
        typeclass_en=type_en,
        typeclass_zh="地點",
        typeclass_gloss_zh="所在的地方。",
    )


def test_softmax_sums_to_one() -> None:
    probs = softmax([0.0, 1.0, 2.0])
    assert probs.sum() == pytest.approx(1.0)
    assert np.all(np.diff(probs) > 0)


def test_softmax_is_numerically_stable() -> None:
    probs = softmax([1000.0, 1001.0])
    assert np.all(np.isfinite(probs))
    assert probs[1] == pytest.approx(1 / (1 + np.exp(-1)))


@pytest.mark.parametrize("bad", [[np.nan, 1.0], [np.inf, 1.0]])
def test_softmax_rejects_non_finite(bad: list[float]) -> None:
    with pytest.raises(ValueError, match="finite"):
        softmax(bad)


def test_softmax_rejects_2d() -> None:
    with pytest.raises(ValueError, match="1-D"):
        softmax([[1.0, 2.0]])


def test_instance_predictions_top_k_and_strings() -> None:
    preds = InstancePredictions([0.2, 0.7, 0.1], [_wsd("a"), _wsd("b"), _wsd("c")])
    assert len(preds) == 3
    assert preds.top().pred_class == "b"
    assert [p.pred_class for p in preds.top_k(2)] == ["b", "a"]
    # Regression: 0.x returned bound methods instead of strings.
    assert all(isinstance(s, str) for s in preds.predictions())


def test_instance_predictions_length_mismatch() -> None:
    with pytest.raises(ValueError, match="2 probabilities for 1"):
        InstancePredictions([0.5, 0.5], [_wsd("a")])


def test_example_prediction_wsd() -> None:
    pred = ExamplePrediction(0.98765, _wsd("06000102", "使用通訊工具聯絡。"))
    assert not pred.is_rp
    assert pred.pred_class == "06000102"
    assert pred.definition == "使用通訊工具聯絡。"
    assert pred.prediction() == "[06000102] 使用通訊工具聯絡。 (0.9877)"


def test_example_prediction_rp() -> None:
    pred = ExamplePrediction(0.5, _rp("location"))
    assert pred.is_rp
    assert pred.pred_class == "location"
    assert pred.prediction() == "[RP:location] 所在的地方。 (0.5000)"
