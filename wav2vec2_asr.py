"""Fine-tuned wav2vec 2.0 CTC ASR inference wrapper."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import numpy as np
import torch
from transformers import AutoModelForCTC, AutoProcessor

from ..config import resolve_device
from .schemas import ASRResult


_W2V2_CACHE: Dict[Tuple[str, str], Tuple[Any, Any]] = {}

# Known self-supervised base checkpoints that lack a trained CTC ASR head
_FEATURE_EXTRACTOR_ONLY_MODELS = {
    "facebook/wav2vec2-base",
    "facebook/wav2vec2-large",
    "facebook/wav2vec2-large-xlsr-53",
    "facebook/wav2vec2-xls-r-300m",
    "facebook/wav2vec2-xls-r-1b",
    "facebook/wav2vec2-xls-r-2b",
}


def validate_asr_checkpoint(model_id: str) -> None:
    """Reject raw self-supervised feature extractors that do not have a CTC ASR head."""
    normalized = model_id.strip().lower()
    if normalized in _FEATURE_EXTRACTOR_ONLY_MODELS:
        raise ValueError(
            f"'{model_id}' is a self-supervised speech representation checkpoint without a "
            "fine-tuned CTC ASR head or tokenizer. Select a transcription-capable fine-tuned "
            "checkpoint (e.g. 'facebook/wav2vec2-base-960h' for English or "
            "'theainerd/Wav2Vec2-large-xlsr-hindi' / 'Harveenchadha/vakyansh-wav2vec2-hindi-him-4200' for Hindi)."
        )


def load_wav2vec2_model(
    model_id: str = "facebook/wav2vec2-base-960h",
    device: str = "auto",
) -> Tuple[Any, Any, str]:
    """Load and cache a fine-tuned wav2vec 2.0 CTC processor and model."""
    validate_asr_checkpoint(model_id)
    resolved_device = resolve_device(device)
    cache_key = (model_id, resolved_device)

    if cache_key not in _W2V2_CACHE:
        try:
            processor = AutoProcessor.from_pretrained(model_id)
            model = AutoModelForCTC.from_pretrained(model_id)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load fine-tuned CTC ASR checkpoint '{model_id}'. "
                "Verify that the checkpoint includes both a tokenizer/processor and a CTC head. "
                f"Underlying error: {exc}"
            ) from exc

        model.to(resolved_device)
        model.eval()
        _W2V2_CACHE[cache_key] = (processor, model)

    processor, model = _W2V2_CACHE[cache_key]
    return processor, model, resolved_device


def transcribe_wav2vec2(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    model_id: str = "facebook/wav2vec2-base-960h",
    language_setting: str = "en",
    chunk_length_s: int = 30,
    device: str = "auto",
) -> ASRResult:
    """Run CTC inference with a fine-tuned wav2vec 2.0 checkpoint."""
    if waveform.size == 0:
        raise ValueError("Cannot transcribe an empty waveform.")

    processor, model, resolved_device = load_wav2vec2_model(
        model_id=model_id, device=device
    )

    target_sr = int(getattr(processor.feature_extractor, "sampling_rate", 16000))
    if sample_rate != target_sr:
        import librosa

        waveform = librosa.resample(
            np.asarray(waveform, dtype=np.float32),
            orig_sr=sample_rate,
            target_sr=target_sr,
        )
        sample_rate = target_sr

    duration_s = float(len(waveform) / sample_rate)
    chunk_samples = int(chunk_length_s * sample_rate)
    chunks = [
        waveform[i : i + chunk_samples]
        for i in range(0, len(waveform), chunk_samples)
    ]

    decoded_segments = []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for chunk in chunks:
            inputs = processor(
                chunk,
                sampling_rate=sample_rate,
                return_tensors="pt",
                padding=True,
            )
            input_values = inputs.input_values.to(resolved_device)
            attention_mask = inputs.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(resolved_device)
                logits = model(input_values, attention_mask=attention_mask).logits
            else:
                logits = model(input_values).logits

            predicted_ids = torch.argmax(logits, dim=-1)
            text = processor.batch_decode(predicted_ids)[0]
            if text.strip():
                decoded_segments.append(text.strip())
    latency_s = time.perf_counter() - t0

    transcript = " ".join(decoded_segments).strip()
    rtf = float(latency_s / duration_s) if duration_s > 0 else 0.0

    return ASRResult(
        transcript=transcript,
        model_id=model_id,
        architecture="wav2vec 2.0 (Self-Supervised + CTC)",
        language_setting=language_setting,
        audio_duration_s=duration_s,
        inference_latency_s=float(latency_s),
        real_time_factor=rtf,
        device=resolved_device,
        decoding_config={
            "decoding": "greedy_ctc_argmax",
            "processor": type(processor).__name__,
            "tokenizer": type(getattr(processor, "tokenizer", None)).__name__,
            "sample_rate": sample_rate,
        },
    )
