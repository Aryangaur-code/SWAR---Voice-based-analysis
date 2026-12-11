"""Whisper ASR inference wrapper with repetition-loop detection and hybrid CTC fallback."""

from __future__ import annotations

import re
import time
import zlib
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from ..config import resolve_device
from .schemas import ASRResult


_WHISPER_CACHE: Dict[Tuple[str, str], Tuple[Any, Any]] = {}
_CHAR_RUN_RE = re.compile(r"(.)\1{7,}")
_WORD_LOOP_RE = re.compile(r"\b(\S+(?:\s+\S+){0,3})(?:\s+\1){3,}\b", flags=re.IGNORECASE)


def compute_compression_ratio(text: str) -> float:
    """Compute UTF-8 zlib compression ratio to spot degenerate decoder repetition."""
    if not text or not text.strip():
        return 1.0
    raw = text.strip().encode("utf-8")
    compressed = zlib.compress(raw)
    return float(len(raw) / max(1, len(compressed)))


def detect_repetition_loop(
    text: str,
    compression_threshold: float = 2.4,
) -> Tuple[bool, float]:
    """Detect Whisper decoder hallucination loops via compression ratio and n-gram runs."""
    ratio = compute_compression_ratio(text)
    if not text or not text.strip():
        return False, round(ratio, 3)

    char_loop = bool(_CHAR_RUN_RE.search(text.replace(" ", "")))
    word_loop = bool(_WORD_LOOP_RE.search(text))
    # Guard short normal utterances from false positives on zlib overhead
    high_compression = len(text.strip()) >= 40 and ratio > compression_threshold
    return (char_loop or word_loop or high_compression), round(ratio, 3)


def load_whisper_model(
    model_id: str = "openai/whisper-small",
    device: str = "auto",
) -> Tuple[Any, Any, str]:
    """Load and cache Whisper processor and sequence-to-sequence model."""
    resolved_device = resolve_device(device)
    cache_key = (model_id, resolved_device)

    if cache_key not in _WHISPER_CACHE:
        dtype = torch.float16 if resolved_device == "cuda" else torch.float32
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype)
        model.to(resolved_device)
        model.eval()
        _WHISPER_CACHE[cache_key] = (processor, model)

    processor, model = _WHISPER_CACHE[cache_key]
    return processor, model, resolved_device


def transcribe_whisper(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    model_id: str = "openai/whisper-small",
    language: str = "auto",
    task: str = "transcribe",
    beam_size: int = 1,
    chunk_length_s: int = 30,
    device: str = "auto",
    anti_loop: bool = True,
    no_repeat_ngram_size: int = 3,
    repetition_penalty: float = 1.15,
    compression_threshold: float = 2.4,
    ctc_fallback_model_id: Optional[str] = None,
) -> ASRResult:
    """Run Whisper inference with optional anti-loop decoding and hybrid CTC fallback."""
    if waveform.size == 0:
        raise ValueError("Cannot transcribe an empty waveform.")

    processor, model, resolved_device = load_whisper_model(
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

    generate_kwargs: Dict[str, Any] = {
        "task": task,
        "num_beams": int(beam_size),
    }
    if language and language.lower() != "auto":
        generate_kwargs["language"] = language.lower()
    model_dtype = next(model.parameters()).dtype

    def _decode_chunks(extra_kwargs: Dict[str, Any]) -> Tuple[str, float]:
        run_kwargs = dict(generate_kwargs)
        run_kwargs.update(extra_kwargs)
        decoded_segments = []
        t_start = time.perf_counter()
        with torch.inference_mode():
            for chunk in chunks:
                inputs = processor(
                    chunk,
                    sampling_rate=sample_rate,
                    return_tensors="pt",
                )
                input_features = inputs.input_features.to(
                    device=resolved_device, dtype=model_dtype
                )
                attention_mask = inputs.get("attention_mask")
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device=resolved_device)
                    predicted_ids = model.generate(
                        input_features,
                        attention_mask=attention_mask,
                        **run_kwargs,
                    )
                else:
                    predicted_ids = model.generate(input_features, **run_kwargs)
                text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
                if text.strip():
                    decoded_segments.append(text.strip())
        return " ".join(decoded_segments).strip(), time.perf_counter() - t_start

    # Pass 1: natural unconstrained decoding (avoids penalizing valid repeated words)
    transcript, latency_s = _decode_chunks({})
    loop_detected, comp_ratio = detect_repetition_loop(
        transcript, compression_threshold=compression_threshold
    )
    antiloop_redecoded = False

    # Pass 2: triggered ONLY when Pass 1 enters a repetition loop
    if anti_loop and loop_detected:
        antiloop_redecoded = True
        re_transcript, re_latency = _decode_chunks(
            {
                "no_repeat_ngram_size": int(no_repeat_ngram_size),
                "repetition_penalty": float(repetition_penalty),
            }
        )
        latency_s += re_latency
        re_loop, re_ratio = detect_repetition_loop(
            re_transcript, compression_threshold=compression_threshold
        )
        transcript = re_transcript
        loop_detected = re_loop
        comp_ratio = re_ratio

    if anti_loop and loop_detected and ctc_fallback_model_id:
        from .wav2vec2_asr import transcribe_wav2vec2

        ctc_res = transcribe_wav2vec2(
            waveform=waveform,
            sample_rate=sample_rate,
            model_id=ctc_fallback_model_id,
            language_setting=language or "auto",
            chunk_length_s=chunk_length_s,
            device=device,
        )
        total_latency = float(latency_s + ctc_res.inference_latency_s)
        rtf = float(total_latency / duration_s) if duration_s > 0 else 0.0
        return ASRResult(
            transcript=ctc_res.transcript,
            model_id=f"{model_id} -> fallback:{ctc_fallback_model_id}",
            architecture="Hybrid Whisper + wav2vec 2.0 CTC Fallback",
            language_setting=language or "auto",
            audio_duration_s=duration_s,
            inference_latency_s=total_latency,
            real_time_factor=rtf,
            device=resolved_device,
            decoding_config={
                "primary_model": model_id,
                "fallback_ctc_model": ctc_fallback_model_id,
                "anti_loop": True,
                "antiloop_redecoded": antiloop_redecoded,
                "no_repeat_ngram_size": int(no_repeat_ngram_size),
                "repetition_penalty": float(repetition_penalty),
                "whisper_loop_transcript_preview": transcript[:120],
            },
            loop_detected=True,
            compression_ratio=comp_ratio,
            fallback_used=True,
        )

    rtf = float(latency_s / duration_s) if duration_s > 0 else 0.0
    return ASRResult(
        transcript=transcript,
        model_id=model_id,
        architecture="Whisper (Transformer Encoder-Decoder)",
        language_setting=language or "auto",
        audio_duration_s=duration_s,
        inference_latency_s=float(latency_s),
        real_time_factor=rtf,
        device=resolved_device,
        decoding_config={
            "task": task,
            "beam_size": int(beam_size),
            "chunk_length_s": int(chunk_length_s),
            "sample_rate": sample_rate,
            "anti_loop": anti_loop,
            "antiloop_redecoded": antiloop_redecoded,
            "no_repeat_ngram_size": int(no_repeat_ngram_size) if antiloop_redecoded else None,
            "repetition_penalty": float(repetition_penalty) if antiloop_redecoded else None,
        },
        loop_detected=loop_detected,
        compression_ratio=comp_ratio,
        fallback_used=False,
    )
