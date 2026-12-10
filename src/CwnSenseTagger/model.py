"""Models and the :class:`DottedWsdTagger` inference API.

Ported from ``lopentu/dotted-wsd-public`` (``src/dotted_wsd/tagger/model.py`` at
commit 64bfa47), which accompanies Chen, Lian & Hsieh (2026).
"""

from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import Sequence
from functools import cache
from importlib.resources import files
from itertools import chain
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import numpy as np
import numpy.typing as npt
import torch
import transformers
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from .constants import DEFAULT_CWN_IMAGE, DEFAULT_MODEL_ID, RP_POS_TAGS
from .data import DataCollatorForDottedWsd, DottedWsdDataset
from .errors import NoCandidatesError
from .prediction import ExamplePrediction, InstancePredictions, TaggedWord, softmax
from .preprocessing import find_candidate_senses, get_target_word, make_input_text
from .types import (
    DottedWsdModelOutput,
    ExampleId,
    InstanceForInference,
    RpInstanceForInference,
    SenseLookup,
    TaggedToken,
    Token,
    WsdInstanceForInference,
)

if TYPE_CHECKING:
    from CwnGraph import CwnImage

    from .text import Preprocessor

__all__ = [
    "DataParallelModelWrapper",
    "DottedWsd",
    "DottedWsdHf",
    "DottedWsdTagger",
    "GlossEntry",
    "load_gloss_dict",
]

logger = logging.getLogger(__name__)

GlossEntry: TypeAlias = dict[str, str]
DeviceLike: TypeAlias = str | torch.device

_MATRIX = 2
_TWO_LABELS = 2
_TOKEN_FIELDS = 2  # (word, pos)


@cache
def load_gloss_dict() -> dict[str, GlossEntry]:
    """The regular-polysemy type classes and their Chinese glosses."""
    text = files(__package__).joinpath("glossdict.json").read_text(encoding="utf-8")
    gloss_dict: dict[str, GlossEntry] = json.loads(text)
    return gloss_dict


def _dtype_auto() -> dict[str, Any]:
    """``from_pretrained`` kwarg for loading weights in their stored dtype.

    transformers 4.56 renamed ``torch_dtype`` to ``dtype``.
    """
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": "auto"} if (major, minor) >= (4, 56) else {"torch_dtype": "auto"}


def _binary_scores(logits: torch.Tensor) -> torch.Tensor:
    """Reduce classifier logits to one score per (context, candidate) pair.

    Two-label heads use the positive-class logit, as in the published evaluation.
    """
    if logits.ndim == 1:
        return logits
    if logits.ndim == _MATRIX and logits.shape[1] == _TWO_LABELS:
        return logits[:, 1]
    if logits.ndim == _MATRIX and logits.shape[1] == 1:
        return logits[:, 0]
    raise ValueError(
        f"Expected a binary classifier head with 1 or 2 outputs, got logits of shape "
        f"{tuple(logits.shape)}"
    )


class DataParallelModelWrapper(nn.Module):
    def __init__(self, model: nn.Module, remove_token_type_ids: bool = False) -> None:
        super().__init__()
        self.model = model
        self.remove_token_type_ids = remove_token_type_ids

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        self.model.eval()
        if self.remove_token_type_ids:
            kwargs.pop("token_type_ids", None)
        with torch.no_grad():
            out = self.model(**kwargs)
        return {"eval_loss": out.loss, "logits": _binary_scores(out.logits)}


class DottedWsd(nn.Module):
    """A base encoder with masked mean pooling and a single-logit classification head.

    Used only for custom local state dicts. The released ``lopentu/*-DottedWSD``
    checkpoints are sequence classifiers and are loaded with :class:`DottedWsdHf`.
    """

    def __init__(
        self, model_or_model_id: str | PreTrainedModel, *, revision: str | None = None
    ) -> None:
        super().__init__()
        if isinstance(model_or_model_id, str):
            self.model = AutoModel.from_pretrained(
                model_or_model_id, revision=revision, **_dtype_auto()
            )
        else:
            self.model = model_or_model_id
        config = self.model.config
        self.dropout = nn.Dropout(getattr(config, "hidden_dropout_prob", 0.1))
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.loss_func = nn.BCEWithLogitsLoss()

    def forward(
        self,
        input_ids: torch.Tensor,
        example_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> DottedWsdModelOutput:
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        outputs = self.model(
            input_ids=input_ids, attention_mask=attention_mask, return_dict=True, **kwargs
        )

        hidden = outputs.last_hidden_state
        if attention_mask is None:
            pooled = hidden.mean(dim=1)
        else:
            # Exclude padding so a candidate's score does not depend on batch composition.
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        pooled = pooled.to(self.classifier.weight.dtype)  # fp16/bf16 backbone, fp32 head
        logits = self.classifier(self.dropout(pooled)).squeeze(-1)

        loss = self.loss_func(logits, labels.to(logits.dtype)) if labels is not None else None
        return DottedWsdModelOutput(
            loss=loss, logits=logits, example_ids=example_ids, labels=labels
        )


class DottedWsdHf(nn.Module):
    """Wraps a Hugging Face ``*ForSequenceClassification`` model."""

    def __init__(
        self,
        model_or_model_id: str | PreTrainedModel,
        remove_token_type_ids: bool = False,
        *,
        revision: str | None = None,
    ) -> None:
        super().__init__()
        if isinstance(model_or_model_id, str):
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_or_model_id, revision=revision, **_dtype_auto()
            )
        else:
            self.model = model_or_model_id
        self.remove_token_type_ids = remove_token_type_ids

    def forward(
        self, example_ids: torch.Tensor | None = None, **kwargs: Any
    ) -> DottedWsdModelOutput:
        if self.remove_token_type_ids:
            kwargs.pop("token_type_ids", None)
        outputs = self.model(return_dict=True, **kwargs)
        return DottedWsdModelOutput(
            loss=outputs.loss,
            logits=_binary_scores(outputs.logits),
            example_ids=example_ids,
            labels=kwargs.get("labels"),
        )


def _resolve_device(device: DeviceLike | None, use_gpu: bool) -> torch.device:
    if device is not None:
        resolved = torch.device(device)
        if resolved.type == "cuda" and not torch.cuda.is_available():
            msg = f"Device {resolved} was requested, but CUDA is not available. Use device='cpu'."
            raise RuntimeError(msg)
        return resolved
    return torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")


Precision: TypeAlias = Literal["auto", "fp32", "bf16"]
_PRECISIONS = ("auto", "fp32", "bf16")


def _resolve_precision(precision: str, device: torch.device) -> Literal["fp32", "bf16"]:
    if precision not in _PRECISIONS:
        raise ValueError(f"precision must be one of {_PRECISIONS}, got {precision!r}")
    if precision == "auto":
        if device.type != "cuda":
            return "fp32"
        with torch.cuda.device(device):  # check the selected GPU, not the current one
            return "bf16" if torch.cuda.is_bf16_supported() else "fp32"
    if precision == "bf16" and device.type not in {"cuda", "cpu"}:
        raise ValueError(f"bf16 is supported on CUDA and CPU devices, not {device.type!r}")
    return "bf16" if precision == "bf16" else "fp32"


def _weight_dtypes(model: nn.Module) -> set[torch.dtype]:
    """The dtypes of the model's floating-point parameters and buffers."""
    tensors = chain(model.parameters(), model.buffers())
    return {t.dtype for t in tensors if t.is_floating_point()} or {torch.float32}


def _load_cwn(version: str) -> CwnImage:
    # Imported lazily: importing CwnGraph creates ~/.cwn_graph and may download a manifest.
    from CwnGraph import CwnImage  # noqa: PLC0415

    return CwnImage.load(version)


def _is_token(obj: object) -> bool:
    return (
        isinstance(obj, Sequence)
        and not isinstance(obj, str)
        and len(obj) == _TOKEN_FIELDS
        and all(isinstance(x, str) for x in obj)
    )


def _validate_sentence(sentence: object) -> None:
    if isinstance(sentence, str) or not isinstance(sentence, Sequence):
        raise TypeError(
            "Each sentence must be a list of (word, pos) pairs, "
            f"got {type(sentence).__name__}: {sentence!r:.80}"
        )
    for tok in sentence:
        if not _is_token(tok):
            raise TypeError(f"Expected a (word, pos) pair of strings, got {tok!r:.80}")


class DottedWsdTagger:
    """Chinese Wordnet sense tagger with regular-polysemy (dot type) detection.

    Args:
        model_id: Hugging Face model id or local path. Defaults to
            :data:`~CwnSenseTagger.DEFAULT_MODEL_ID`.
        model: An already-loaded model. A bare ``PreTrainedModel`` is wrapped in
            :class:`DottedWsdHf`.
        tokenizer: An already-loaded tokenizer.
        pretrained_model_path: Local state dict for :class:`DottedWsd`, required only
            when ``model_id`` is not a sequence-classification checkpoint.
        data_collator: Custom collator.
        remove_token_type_ids: Drop ``token_type_ids`` from model inputs.
        use_gpu: Use CUDA when available. Ignored if ``device`` is given.
        cwn_image_ver: CwnGraph image to load (downloaded on first use).
        cwn: An already-loaded ``CwnImage``, or another object with ``find_all_senses``
            (:class:`SenseLookup`); skips loading ``cwn_image_ver``.
        device: Explicit device, e.g. ``"cpu"``, ``"cuda:1"`` or ``"mps"``.
        revision: Model repository revision (branch, tag or commit) to pin.
        batch_size: Candidate pairs scored per forward pass.
        precision: ``"auto"`` (the default) uses bfloat16 on a CUDA GPU that supports it and
            float32 elsewhere; ``"fp32"`` and ``"bf16"`` force one. ``"fp32"`` casts a model
            given in another dtype to float32. On the paper's WSD test set,
            bfloat16 scores within 0.05 percentage points of float32 and is about three times
            faster on a GPU; use ``"fp32"`` to reproduce the paper's predictions exactly.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        model: nn.Module | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
        pretrained_model_path: str | None = None,
        data_collator: DataCollatorForDottedWsd | None = None,
        remove_token_type_ids: bool = False,
        use_gpu: bool = True,
        cwn_image_ver: str = DEFAULT_CWN_IMAGE,
        *,
        cwn: SenseLookup | None = None,
        device: DeviceLike | None = None,
        revision: str | None = None,
        batch_size: int = 16,
        precision: Precision = "auto",
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self.device = _resolve_device(device, use_gpu)
        self.batch_size = batch_size
        self.precision = _resolve_precision(precision, self.device)
        self._preprocessor: Preprocessor | None = None
        self.cwn = cwn if cwn is not None else _load_cwn(cwn_image_ver)
        self.gloss_dict = load_gloss_dict()
        self.tokenizer = (
            tokenizer if tokenizer is not None else self.load_tokenizer(model_id, revision)
        )
        if model is None:
            model = self.load_model(model_id, pretrained_model_path, revision=revision)
        elif isinstance(model, PreTrainedModel):
            model = DottedWsdHf(model)
        # fp32 computes in float32. bf16 computes in bfloat16: float32 weights run under
        # autocast, bfloat16 weights as they are. Other weight dtypes (e.g. float16) are cast
        # to float32 first, since autocast to bfloat16 does not accept them on every device.
        # Mixed dtypes (e.g. a float16 head on a float32 encoder) are made uniform the same way.
        # This happens before the move to the device, which may not accept every dtype.
        weights = _weight_dtypes(model)
        uniform_bf16 = self.precision == "bf16" and weights == {torch.bfloat16}
        if weights != {torch.float32} and not uniform_bf16:
            model = model.float()
        self.model = model.to(self.device).eval()
        self._autocast = self.precision == "bf16" and not uniform_bf16
        self._sync_pad_token()
        self.data_collator = (
            data_collator
            if data_collator is not None
            else DataCollatorForDottedWsd(
                self.tokenizer, remove_token_type_ids=remove_token_type_ids
            )
        )

    # ------------------------------------------------------------------ loading

    def is_transformers_classifier(self, config: PretrainedConfig) -> bool:
        architectures = getattr(config, "architectures", None) or []
        return any(a.endswith("ForSequenceClassification") for a in architectures)

    def load_gloss_dict(self) -> dict[str, GlossEntry]:
        return load_gloss_dict()

    def load_tokenizer(self, model_id: str, revision: str | None = None) -> PreTrainedTokenizerBase:
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        if tokenizer.pad_token is None:
            if tokenizer.eos_token is None:
                raise ValueError(
                    f"Tokenizer for {model_id!r} has neither a pad_token nor an eos_token"
                )
            logger.warning(
                "Tokenizer has no pad_token; using eos_token (%s) for batched inference",
                tokenizer.eos_token,
            )
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    def load_model(
        self,
        model_id: str,
        pretrained_model_path: str | None = None,
        *,
        revision: str | None = None,
    ) -> DottedWsd | DottedWsdHf:
        config = AutoConfig.from_pretrained(model_id, revision=revision)
        if self.is_transformers_classifier(config):
            return DottedWsdHf(model_id, revision=revision)
        if pretrained_model_path is None:
            raise ValueError(
                f"{model_id!r} is not a sequence-classification checkpoint; pass "
                "pretrained_model_path with a DottedWsd state dict"
            )
        model = DottedWsd(model_id, revision=revision)
        state_dict = torch.load(pretrained_model_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        return model

    def _sync_pad_token(self) -> None:
        """Decoder classifiers need ``config.pad_token_id`` to locate the last token."""
        inner = getattr(self.model, "model", None)
        config = getattr(inner, "config", None)
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if (
            config is not None
            and getattr(config, "pad_token_id", None) is None
            and pad_id is not None
        ):
            config.pad_token_id = pad_id

    # ----------------------------------------------------------------- tagging

    def predict_sentences(
        self, sentences: Sequence[Sequence[Token]], show_progress: bool = False
    ) -> list[list[ExamplePrediction | None]]:
        """Disambiguate every token of the given segmented, POS-tagged sentences.

        Returns one entry per input token: the top :class:`ExamplePrediction`, or
        ``None`` if the token has no CWN sense candidates and is not an ``Nb`` or
        ``Nc`` proper noun eligible for regular polysemy detection. Candidates from
        all sentences are scored in shared batches.
        """
        if sentences and _is_token(sentences[0]):
            raise TypeError(
                "Expected a list of sentences, got a single sentence; "
                "wrap it in a list or use sense_tag_per_sentence()"
            )
        for sentence in sentences:
            _validate_sentence(sentence)

        results: list[list[ExamplePrediction | None]] = [
            [None] * len(sentence) for sentence in sentences
        ]
        locations: dict[ExampleId, tuple[int, int]] = {}
        pending: list[InstanceForInference] = []

        for sent_i, sentence in enumerate(sentences):
            tokens = [(str(w), str(p)) for w, p in sentence]
            for tok_i, (word, pos) in enumerate(tokens):
                if not word:
                    continue
                example_id = len(locations)
                locations[example_id] = (sent_i, tok_i)
                input_text = make_input_text(tok_i, tokens)
                instances: list[InstanceForInference] = list(
                    self.generate_wsd_instances(input_text, example_id, pos, target_word=word)
                )
                if not instances and pos in RP_POS_TAGS:
                    instances.extend(
                        self.generate_rp_instances(input_text, example_id, target_word=word)
                    )
                if len(instances) == 1:
                    results[sent_i][tok_i] = ExamplePrediction(1.0, instances[0])
                else:
                    pending.extend(instances)

        logits = self.predict(pending, show_progress=show_progress)
        predictions, _ = self.decode_examples(pending, logits)
        for example_id, pred in predictions.items():
            sent_i, tok_i = locations[example_id]
            results[sent_i][tok_i] = pred
        return results

    def sense_tag(
        self, sentences: Sequence[Sequence[Token]], show_progress: bool = False
    ) -> list[list[TaggedToken]]:
        """Return the results of :meth:`predict_sentences` as ``(word, pos, prediction)``.

        ``prediction`` is ``"[sense_id] definition (prob)"`` for WSD,
        ``"[RP:type] gloss (prob)"`` for regular polysemy, or ``""``.
        """
        predictions = self.predict_sentences(sentences, show_progress=show_progress)
        return [
            [
                (str(word), str(pos), pred.prediction() if pred is not None else "")
                for (word, pos), pred in zip(sentence, sent_preds, strict=True)
            ]
            for sentence, sent_preds in zip(sentences, predictions, strict=True)
        ]

    def sense_tag_per_sentence(
        self, sentence: Sequence[Token], show_progress: bool = False
    ) -> list[TaggedToken]:
        return self.sense_tag([sentence], show_progress=show_progress)[0]

    def tag_tokens(
        self, sentences: Sequence[Sequence[Token]], show_progress: bool = False
    ) -> list[list[TaggedWord]]:
        """Return the results of :meth:`predict_sentences` as :class:`TaggedWord` objects."""
        predictions = self.predict_sentences(sentences, show_progress=show_progress)
        return [
            [
                TaggedWord(str(word), str(pos), pred)
                for (word, pos), pred in zip(sentence, sent_preds, strict=True)
            ]
            for sentence, sent_preds in zip(sentences, predictions, strict=True)
        ]

    def tag_text(
        self,
        text: str | Sequence[str],
        *,
        preprocessor: Preprocessor | None = None,
        show_progress: bool = False,
    ) -> list[list[TaggedWord]]:
        """Segment, POS-tag and sense-tag raw text.

        ``text`` is split into sentences at line breaks and sentence-final
        punctuation, and one list of :class:`TaggedWord` objects is returned per
        sentence. The default preprocessor is CKIP (``pip install
        "CwnSenseTagger[ckip]"``). It is created on first use, on the tagger's CUDA
        device if the tagger uses CUDA and on the CPU otherwise.
        """
        from .text import split_sentences  # noqa: PLC0415

        texts = [text] if isinstance(text, str) else list(text)
        sentences = [s for t in texts for s in split_sentences(t)]
        if not sentences:
            return []
        if preprocessor is None:
            preprocessor = self._default_preprocessor()
        return self.tag_tokens(preprocessor(sentences), show_progress=show_progress)

    def _ckip_device(self) -> int:
        """CKIP device index matching the tagger: a CUDA index, or -1 for the CPU."""
        if self.device.type != "cuda":
            return -1
        # torch's stubs type ``index`` as int, but it is None for a bare "cuda" device.
        index: int | None = self.device.index
        return index if index is not None else torch.cuda.current_device()

    def _default_preprocessor(self) -> Preprocessor:
        if self._preprocessor is None:
            from .text import CkipPreprocessor  # noqa: PLC0415

            self._preprocessor = CkipPreprocessor(device=self._ckip_device())
        return self._preprocessor

    def _tag_single(
        self, instances: Sequence[InstanceForInference], input_text: str
    ) -> tuple[ExamplePrediction, InstancePredictions]:
        if not instances:
            raise NoCandidatesError(f"No candidates for the marked target in {input_text!r}")
        logits = self.predict(instances)
        predictions, by_example = self.decode_examples(instances, logits)
        ex_id = instances[0]["example_id"]
        return predictions[ex_id], by_example[ex_id]

    def wsd_tag(
        self, input_text: str, hint: str | None = None
    ) -> tuple[ExamplePrediction, InstancePredictions]:
        """Disambiguate the ``<marked>`` word in ``input_text`` against CWN senses.

        ``hint`` is an optional POS tag (e.g. ``"VC"``) that filters candidates.

        Raises:
            NoCandidatesError: if CWN has no candidate senses.
        """
        return self._tag_single(self.generate_wsd_instances(input_text, 1, hint), input_text)

    def rp_tag(
        self, input_text: str, hint: str | None = None
    ) -> tuple[ExamplePrediction, InstancePredictions]:
        """Classify the dot type of the ``<marked>`` proper noun.

        ``hint`` is an optional dot object such as ``"location*organization"``
        limiting the candidate classes.

        Raises:
            NoCandidatesError: if ``hint`` names no known type class.
        """
        return self._tag_single(self.generate_rp_instances(input_text, 1, hint), input_text)

    def dotted_tag(
        self, input_text: str, hint: str | None = None
    ) -> tuple[ExamplePrediction, InstancePredictions]:
        """Disambiguate the ``<marked>`` word, using RP detection if CWN has no senses.

        A ``hint`` containing ``*`` is a dot object and selects RP detection;
        any other ``hint`` is a POS tag and selects WSD. As in
        :meth:`predict_sentences`, RP detection is used as the fallback when there is
        no hint or when the hint is a proper-noun tag (``Nb`` or ``Nc``).
        """
        instances: Sequence[InstanceForInference]
        if hint is not None and "*" in hint:
            instances = self.generate_rp_instances(input_text, 1, hint)
        else:
            instances = self.generate_wsd_instances(input_text, 1, hint)
            if not instances and (hint is None or hint in RP_POS_TAGS):
                instances = self.generate_rp_instances(input_text, 1)
        return self._tag_single(instances, input_text)

    # --------------------------------------------------------------- instances

    def generate_wsd_instances(
        self,
        input_text: str,
        ex_id: int,
        target_pos: str | None = None,
        *,
        target_word: str | None = None,
    ) -> list[WsdInstanceForInference]:
        if target_word is None:
            target_word = get_target_word(input_text)
        candid_senses = find_candidate_senses(self.cwn, target_word, target_pos)

        instances: list[WsdInstanceForInference] = []
        for sense_x in candid_senses:
            avail_examples = [x for x in sense_x.all_examples() if x.strip()]
            instances.append(
                WsdInstanceForInference(
                    example_id=ex_id,
                    example_type="wsd",
                    target_word=target_word,
                    probe=input_text,
                    sense_id=sense_x.id,
                    target_pos=target_pos,
                    cwn_pos=sense_x.pos,
                    simplified_pos=target_pos,
                    sense_def=sense_x.definition,
                    # The first example sentence is the sense's reference example.
                    sense_refex=avail_examples[0],
                )
            )
        return instances

    def generate_rp_instances(
        self,
        input_text: str,
        ex_id: int,
        rp_type: str | None = None,
        *,
        target_word: str | None = None,
    ) -> list[RpInstanceForInference]:
        if target_word is None:
            target_word = get_target_word(input_text)

        if rp_type:
            # A dot object such as "location*organization" limits the candidates.
            candid_types = [
                (x, self.gloss_dict[x]) for x in rp_type.split("*") if x in self.gloss_dict
            ]
        else:
            candid_types = list(self.gloss_dict.items())

        return [
            RpInstanceForInference(
                example_id=ex_id,
                example_type="rp",
                target_word=target_word,
                probe=input_text,
                typeclass_en=type_en,
                typeclass_zh=gloss["zh_trans"],
                typeclass_gloss_zh=gloss["zh_gloss"],
            )
            for type_en, gloss in candid_types
        ]

    # --------------------------------------------------------------- inference

    def predict(
        self,
        instances: Sequence[InstanceForInference],
        batch_size: int | None = None,
        show_progress: bool = False,
    ) -> npt.NDArray[np.float64]:
        """Score each (context, candidate) pair, returning one logit per instance."""
        if not instances:
            return np.empty(0, dtype=np.float64)
        # Score pairs longest first, so that each batch holds pairs of similar length and
        # little of it is padding; the scores are put back in input order below.
        dataset = DottedWsdDataset(instances)
        order = sorted(
            range(len(instances)),
            key=lambda i: len(dataset[i]["context"]) + len(dataset[i]["candidate"]),
            reverse=True,
        )
        loader = DataLoader(
            DottedWsdDataset([instances[i] for i in order]),
            batch_size=batch_size or self.batch_size,
            shuffle=False,
            collate_fn=self.data_collator,
        )

        all_logits: list[float] = []
        with contextlib.ExitStack() as stack:
            stack.enter_context(torch.inference_mode())
            if self.device.type == "cuda":
                stack.enter_context(torch.cuda.device(self.device))
            if self._autocast:
                stack.enter_context(torch.autocast(self.device.type, dtype=torch.bfloat16))
            elif torch.is_autocast_enabled(self.device.type):
                # A caller's autocast would override the chosen precision. (Autocast is not
                # constructed when unneeded: on some MPS systems that alone warns.)
                stack.enter_context(torch.autocast(self.device.type, enabled=False))
            for batch in tqdm(loader, disable=not show_progress, desc="Tagging"):
                n_rows = len(batch["input_ids"])
                out = self.model(**batch.to(self.device))
                logits = out.logits.detach().float().cpu().reshape(-1)
                if len(logits) != n_rows:
                    raise ValueError(
                        f"Model returned {len(logits)} scores for a batch of {n_rows} pairs"
                    )
                all_logits.extend(logits.tolist())
        if len(all_logits) != len(instances):
            raise ValueError(f"Got {len(all_logits)} scores for {len(instances)} pairs")
        scores = np.empty(len(instances), dtype=np.float64)
        scores[order] = all_logits
        return scores

    def decode_examples(
        self,
        instances: Sequence[InstanceForInference],
        logits: npt.ArrayLike,
    ) -> tuple[dict[ExampleId, ExamplePrediction], dict[ExampleId, InstancePredictions]]:
        """Group instance logits by example and apply a softmax over each example's candidates."""
        scores = np.asarray(logits, dtype=np.float64)
        if scores.ndim != 1 or len(scores) != len(instances):
            raise ValueError(
                f"Expected {len(instances)} scores, one per instance, got shape {scores.shape}"
            )

        grouped: dict[ExampleId, tuple[list[float], list[InstanceForInference]]] = {}
        for inst_x, logit_x in zip(instances, scores, strict=True):
            ex_logits, ex_insts = grouped.setdefault(inst_x["example_id"], ([], []))
            ex_logits.append(float(logit_x))
            ex_insts.append(inst_x)

        example_pred_map: dict[ExampleId, ExamplePrediction] = {}
        inst_preds_map: dict[ExampleId, InstancePredictions] = {}
        for ex_id, (ex_logits, ex_insts) in grouped.items():
            inst_preds = InstancePredictions(softmax(ex_logits), ex_insts)
            inst_preds_map[ex_id] = inst_preds
            example_pred_map[ex_id] = inst_preds.top()
        return example_pred_map, inst_preds_map
