from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any

import numpy as np

from .languages import supports_any_benchmark_language
from .streaming_stt import SAMPLE_RATE, resample_audio

DEFAULT_MODEL_ID = "isseninc/issen-eot"
DEFAULT_REVISION = "ec7edd4ec63ca6b5feed00bef7aa7785530a5513"
DEFAULT_MAX_AUDIO_SEC = 15.0
DEFAULT_SILENCE_S = 0.3
DEFAULT_INFERENCE_BATCH_SIZE = 16


class IssenEotAdapter:
    """Score causal user audio and preceding agent text with ISSEN-EOT.

    ISSEN-EOT is an Apache-2.0 1.7B end-of-turn model built on
    ``Qwen/Qwen3-ASR-1.7B``. It takes up to 15 seconds of 16 kHz mono audio
    and the last assistant message from ``messages`` in a single forward pass,
    never reading the words of the turn under judgement. Continuous
    probabilities are returned without thresholding so the harness policy
    sweep operates over the full score trace.
    """

    display_name = "ISSEN-EOT"

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        revision: str | None = DEFAULT_REVISION,
        max_audio_sec: float = DEFAULT_MAX_AUDIO_SEC,
        silence_s: float | None = DEFAULT_SILENCE_S,
        use_context: bool = True,
        inference_batch_size: int = DEFAULT_INFERENCE_BATCH_SIZE,
        device: str | None = None,
        cache_dir: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.max_audio_sec = float(max_audio_sec)
        if not math.isfinite(self.max_audio_sec) or self.max_audio_sec <= 0.0:
            raise ValueError("ISSEN-EOT max_audio_sec must be finite and positive.")

        if silence_s is not None:
            silence_val = float(silence_s)
            if not math.isfinite(silence_val) or silence_val < 0.0:
                raise ValueError("ISSEN-EOT silence_s must be finite and non-negative.")
            self.silence_s: float | None = silence_val
        else:
            self.silence_s = None

        self.inference_batch_size = int(inference_batch_size)
        if self.inference_batch_size <= 0:
            raise ValueError("ISSEN-EOT inference_batch_size must be positive.")

        self.use_context = bool(use_context)
        base_id = f"{model_id}-{revision}" if revision else model_id
        self.adapter_id = base_id if self.use_context else f"{base_id}-audio-only"
        self.predictor = _load_issen_eot_predictor(
            model_id=model_id,
            revision=revision,
            device=device,
            cache_dir=cache_dir,
        )

    def supports_language(self, lang_code: str) -> bool:
        return supports_any_benchmark_language(lang_code)

    def predict_batch(self, batch: list[dict[str, Any]]) -> list[float]:
        if not batch:
            return []

        wavs = [_mono_16k(item["audio"], max_audio_sec=self.max_audio_sec) for item in batch]
        prompts = [
            _last_assistant_message(item.get("messages") or []) if self.use_context else ""
            for item in batch
        ]
        turn_durs = [round(len(wav) / float(SAMPLE_RATE), 1) for wav in wavs]

        scores: list[float] = []
        step = self.inference_batch_size
        for start in range(0, len(wavs), step):
            chunk_wavs = wavs[start : start + step]
            chunk_prompts = prompts[start : start + step]
            chunk_durs = turn_durs[start : start + step]
            n = len(chunk_wavs)
            logits = self.predictor.predict_batch_logits(
                wavs=chunk_wavs,
                srs=[SAMPLE_RATE] * n,
                assistant_prompts=chunk_prompts,
                histories=[[] for _ in range(n)],
                turn_durs_s=chunk_durs,
                silences_s=[self.silence_s] * n,
                meta_tags=[""] * n,
                partial_transcripts=[""] * n,
            )
            scores.extend(_sigmoid(float(z)) for z in logits)
        return scores


class IssenEotAudioOnlyAdapter(IssenEotAdapter):
    """Score causal user audio with ISSEN-EOT without agent text context."""

    display_name = "ISSEN-EOT (audio-only)"

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        revision: str | None = DEFAULT_REVISION,
        max_audio_sec: float = DEFAULT_MAX_AUDIO_SEC,
        silence_s: float | None = DEFAULT_SILENCE_S,
        inference_batch_size: int = DEFAULT_INFERENCE_BATCH_SIZE,
        device: str | None = None,
        cache_dir: str | None = None,
    ) -> None:
        super().__init__(
            model_id=model_id,
            revision=revision,
            max_audio_sec=max_audio_sec,
            silence_s=silence_s,
            use_context=False,
            inference_batch_size=inference_batch_size,
            device=device,
            cache_dir=cache_dir,
        )


def _mono_16k(audio: dict[str, Any], *, max_audio_sec: float) -> np.ndarray:
    sample_rate = int(audio["sampling_rate"])
    if sample_rate <= 0:
        raise ValueError("ISSEN-EOT audio sampling_rate must be positive.")
    arr = np.asarray(audio["array"], dtype=np.float32)
    max_input_samples = int(math.ceil(max_audio_sec * sample_rate))
    if len(arr) > max_input_samples:
        arr = arr[-max_input_samples:]
    wav = resample_audio(arr, sample_rate, SAMPLE_RATE)
    max_output_samples = int(round(max_audio_sec * SAMPLE_RATE))
    if len(wav) > max_output_samples:
        wav = wav[-max_output_samples:]
    return wav


def _last_assistant_message(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if str(message.get("role", "")).strip() == "assistant":
            return str(message.get("content") or "").strip()
    return ""


def _sigmoid(logit: float) -> float:
    return float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit)))))


def _load_issen_eot_predictor(
    *,
    model_id: str,
    revision: str | None,
    device: str | None,
    cache_dir: str | None,
) -> Any:
    import torch

    local_path = Path(model_id)
    if local_path.exists():
        repo_dir = local_path
    else:
        from huggingface_hub import snapshot_download

        repo_dir = Path(
            snapshot_download(
                repo_id=model_id,
                revision=revision,
                cache_dir=cache_dir,
            ),
        )

    module_path = repo_dir / "issen_eot.py"
    if not module_path.is_file():
        raise FileNotFoundError(f"Expected issen_eot.py in ISSEN-EOT checkpoint directory: {repo_dir}")

    spec = importlib.util.spec_from_file_location("issen_eot", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load issen_eot module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    resolved_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    # Keep compile_layers=False: per-layer torch.compile in PyTorch 2.6 corrupts
    # register_forward_hook mid-layer acoustic taps and shifts finished-turn logits down.
    return module.IssenEotPredictor(
        repo_dir,
        device=resolved_device,
        compile_layers=False,
        cache_dir=cache_dir,
    )
