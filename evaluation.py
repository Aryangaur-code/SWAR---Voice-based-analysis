"""WER, CER, transliteration-invariant PWER/PCER, and latency evaluation engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict

import jiwer

from .config import NormalizationConfig
from .models.schemas import ASRResult
from .normalization import normalize_phonetic_hinglish, normalize_transcript


@dataclass
class EvaluationMetrics:
    """Quantitative ASR evaluation metrics against a ground-truth reference."""

    reference_raw: str
    hypothesis_raw: str
    reference_normalized: str
    hypothesis_normalized: str
    wer: float
    cer: float
    word_substitutions: int
    word_deletions: int
    word_insertions: int
    word_hits: int
    reference_words: int
    char_substitutions: int
    char_deletions: int
    char_insertions: int
    char_hits: int
    reference_chars: int
    inference_latency_s: float
    audio_duration_s: float
    real_time_factor: float
    phonetic_wer: float = 0.0
    phonetic_cer: float = 0.0
    reference_phonetic: str = ""
    hypothesis_phonetic: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Return metrics as a flat dictionary."""
        return asdict(self)


def compute_wer_cer(
    reference: str,
    hypothesis: str,
    norm_config: NormalizationConfig | None = None,
    inference_latency_s: float = 0.0,
    audio_duration_s: float = 0.0,
) -> EvaluationMetrics:
    """Compute strict WER/CER and transliteration-invariant phonetic PWER/PCER.

    Requires a non-empty normalized reference transcript; never fabricates
    ground truth or placeholder scores.
    """
    if reference is None or not str(reference).strip():
        raise ValueError(
            "A non-empty reference transcript is required for WER/CER evaluation."
        )

    ref_norm = normalize_transcript(reference, norm_config)
    hyp_norm = normalize_transcript(hypothesis or "", norm_config)

    if not ref_norm:
        raise ValueError(
            "Reference transcript became empty after normalization; cannot divide by N=0 words."
        )

    word_out = jiwer.process_words(ref_norm, hyp_norm)
    char_out = jiwer.process_characters(ref_norm, hyp_norm)

    ref_phon = normalize_phonetic_hinglish(reference, norm_config)
    hyp_phon = normalize_phonetic_hinglish(hypothesis or "", norm_config)
    if ref_phon:
        p_word_out = jiwer.process_words(ref_phon, hyp_phon)
        p_char_out = jiwer.process_characters(ref_phon, hyp_phon)
        phonetic_wer = float(p_word_out.wer)
        phonetic_cer = float(p_char_out.cer)
    else:
        phonetic_wer = float(word_out.wer)
        phonetic_cer = float(char_out.cer)

    ref_words = int(word_out.hits + word_out.substitutions + word_out.deletions)
    ref_chars = int(char_out.hits + char_out.substitutions + char_out.deletions)
    rtf = (
        float(inference_latency_s / audio_duration_s)
        if audio_duration_s > 0
        else 0.0
    )

    return EvaluationMetrics(
        reference_raw=reference,
        hypothesis_raw=hypothesis or "",
        reference_normalized=ref_norm,
        hypothesis_normalized=hyp_norm,
        wer=float(word_out.wer),
        cer=float(char_out.cer),
        word_substitutions=int(word_out.substitutions),
        word_deletions=int(word_out.deletions),
        word_insertions=int(word_out.insertions),
        word_hits=int(word_out.hits),
        reference_words=ref_words,
        char_substitutions=int(char_out.substitutions),
        char_deletions=int(char_out.deletions),
        char_insertions=int(char_out.insertions),
        char_hits=int(char_out.hits),
        reference_chars=ref_chars,
        inference_latency_s=float(inference_latency_s),
        audio_duration_s=float(audio_duration_s),
        real_time_factor=rtf,
        phonetic_wer=phonetic_wer,
        phonetic_cer=phonetic_cer,
        reference_phonetic=ref_phon,
        hypothesis_phonetic=hyp_phon,
    )


def evaluate_asr_result(
    asr_result: ASRResult,
    reference: str,
    norm_config: NormalizationConfig | None = None,
) -> EvaluationMetrics:
    """Score an ASRResult against a ground-truth reference transcript."""
    return compute_wer_cer(
        reference=reference,
        hypothesis=asr_result.transcript,
        norm_config=norm_config,
        inference_latency_s=asr_result.inference_latency_s,
        audio_duration_s=asr_result.audio_duration_s,
    )
