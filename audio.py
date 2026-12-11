"""Audio loading, validation, inspection, and configurable preprocessing."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import librosa
import numpy as np
import soundfile as sf


SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".flac"}


class AudioLoadError(ValueError):
    """Raised when an audio file is missing, unsupported, corrupted, or empty."""


@dataclass
class AudioDiagnostics:
    """Metadata and signal-quality metrics computed for an audio clip."""

    source_path: str
    original_sample_rate: int
    original_channels: int
    target_sample_rate: int
    duration_s: float
    num_samples: int
    peak_amplitude: float
    rms_db: float
    clipped_samples: int
    clipping_ratio: float
    is_clipped: bool
    non_silent_ratio: float
    is_silent: bool
    normalization_applied: str

    def to_dict(self) -> Dict[str, Any]:
        """Return diagnostics as a dictionary."""
        return asdict(self)


@dataclass
class ProcessedAudio:
    """Container holding both raw original audio and preprocessed mono 16 kHz audio."""

    waveform: np.ndarray
    sample_rate: int
    raw_waveform: np.ndarray
    raw_sample_rate: int
    diagnostics: AudioDiagnostics


def _ensure_ffmpeg_in_path() -> None:
    """Expose bundled imageio-ffmpeg binary on PATH when system ffmpeg is missing."""
    try:
        import imageio_ffmpeg

        ffmpeg_exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
        ffmpeg_dir = str(ffmpeg_exe.parent)
        current_path = os.environ.get("PATH", "")
        if ffmpeg_dir and ffmpeg_dir not in current_path:
            os.environ["PATH"] = ffmpeg_dir + os.pathsep + current_path
    except Exception:
        # System ffmpeg may already be available or optional for WAV/FLAC via soundfile
        pass


def load_raw_audio(path: str | Path) -> tuple[np.ndarray, int, int]:
    """Load raw audio without resampling or collapsing channels when possible.

    Returns (waveform_float32, sample_rate, num_channels).
    """
    audio_path = Path(path)
    if not audio_path.exists():
        raise AudioLoadError(f"Audio file not found: {audio_path}")
    if audio_path.stat().st_size == 0:
        raise AudioLoadError(f"Audio file is empty (0 bytes): {audio_path}")

    ext = audio_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise AudioLoadError(
            f"Unsupported audio format '{ext}'. Supported formats: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    _ensure_ffmpeg_in_path()

    # Try soundfile first for lossless WAV/FLAC metadata fidelity
    if ext in {".wav", ".flac"}:
        try:
            data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
            if data.size == 0:
                raise AudioLoadError(f"Audio stream contains 0 samples: {audio_path}")
            channels = data.shape[1]
            return data, int(sr), int(channels)
        except AudioLoadError:
            raise
        except Exception as exc:
            # Fall back to librosa below for uncommon codecs inside WAV containers
            last_exc = exc
    else:
        last_exc = None

    try:
        y, sr = librosa.load(str(audio_path), sr=None, mono=False)
        if y.size == 0:
            raise AudioLoadError(f"Audio stream contains 0 samples: {audio_path}")
        y = np.asarray(y, dtype=np.float32)
        if y.ndim == 1:
            channels = 1
            data = y[:, np.newaxis]
        else:
            # librosa returns (channels, samples)
            channels = y.shape[0]
            data = y.T
        return data, int(sr), int(channels)
    except AudioLoadError:
        raise
    except Exception as exc:
        detail = f" ({last_exc})" if last_exc is not None else ""
        raise AudioLoadError(f"Failed to decode audio file '{audio_path}': {exc}{detail}") from exc


def normalize_waveform(
    audio: np.ndarray,
    mode: str = "peak",
    target_rms_db: float = -20.0,
) -> np.ndarray:
    """Apply configurable amplitude normalization ('none', 'peak', or 'rms')."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0 or mode == "none":
        return audio.copy()

    if mode == "peak":
        peak = float(np.max(np.abs(audio)))
        if peak > 1e-8:
            return (audio / peak).astype(np.float32)
        return audio.copy()

    if mode == "rms":
        rms = float(np.sqrt(np.mean(np.square(audio))))
        if rms > 1e-8:
            target_rms = 10.0 ** (target_rms_db / 20.0)
            scaled = audio * (target_rms / rms)
            peak = float(np.max(np.abs(scaled)))
            if peak > 1.0:
                scaled = scaled / peak
            return scaled.astype(np.float32)
        return audio.copy()

    raise ValueError(f"Unknown normalization mode '{mode}'. Choose 'none', 'peak', or 'rms'.")


def inspect_signal_quality(
    audio_mono: np.ndarray,
    sr: int,
    clipping_threshold: float = 0.99,
    silence_top_db: float = 30.0,
) -> Dict[str, Any]:
    """Compute peak amplitude, RMS dB, clipping statistics, and non-silent ratio."""
    if audio_mono.size == 0:
        return {
            "peak_amplitude": 0.0,
            "rms_db": -120.0,
            "clipped_samples": 0,
            "clipping_ratio": 0.0,
            "is_clipped": False,
            "non_silent_ratio": 0.0,
            "is_silent": True,
        }

    abs_audio = np.abs(audio_mono)
    peak = float(np.max(abs_audio))
    rms = float(np.sqrt(np.mean(np.square(audio_mono))))
    rms_db = float(20.0 * np.log10(max(rms, 1e-12)))

    clipped_samples = int(np.sum(abs_audio >= clipping_threshold))
    clipping_ratio = float(clipped_samples / len(audio_mono))
    is_clipped = clipping_ratio > 0.001

    if peak < 1e-6:
        non_silent_ratio = 0.0
        is_silent = True
    else:
        intervals = librosa.effects.split(audio_mono, top_db=silence_top_db)
        non_silent_samples = int(sum(end - start for start, end in intervals))
        non_silent_ratio = float(non_silent_samples / len(audio_mono))
        is_silent = non_silent_ratio < 0.02

    return {
        "peak_amplitude": peak,
        "rms_db": rms_db,
        "clipped_samples": clipped_samples,
        "clipping_ratio": clipping_ratio,
        "is_clipped": is_clipped,
        "non_silent_ratio": non_silent_ratio,
        "is_silent": is_silent,
    }


def preprocess_audio(
    path: str | Path,
    target_sample_rate: int = 16000,
    mono: bool = True,
    normalization: str = "peak",
    target_rms_db: float = -20.0,
    clipping_threshold: float = 0.99,
    silence_top_db: float = 30.0,
    max_duration_seconds: Optional[float] = 120.0,
) -> ProcessedAudio:
    """Load, inspect, convert to mono, resample, and optionally normalize an audio file.

    Preserves the unmodified raw waveform alongside the preprocessed signal.
    """
    raw_2d, orig_sr, orig_channels = load_raw_audio(path)

    if not np.all(np.isfinite(raw_2d)):
        raise AudioLoadError(f"Audio file contains NaN or Inf values: {path}")

    # Convert to mono if requested or if multi-channel
    if mono and orig_channels > 1:
        mono_wave = np.mean(raw_2d, axis=1, dtype=np.float32)
    elif orig_channels == 1:
        mono_wave = raw_2d[:, 0].astype(np.float32)
    else:
        mono_wave = raw_2d[:, 0].astype(np.float32)

    raw_duration_s = float(len(mono_wave) / orig_sr)
    if max_duration_seconds is not None and raw_duration_s > max_duration_seconds:
        raise AudioLoadError(
            f"Audio duration ({raw_duration_s:.1f}s) exceeds configured limit "
            f"({max_duration_seconds:.1f}s). Split or increase max_duration_seconds."
        )

    # Inspect clipping/silence on the unmodified waveform before normalization
    quality = inspect_signal_quality(
        mono_wave,
        orig_sr,
        clipping_threshold=clipping_threshold,
        silence_top_db=silence_top_db,
    )

    if orig_sr != target_sample_rate:
        resampled = librosa.resample(
            mono_wave, orig_sr=orig_sr, target_sr=target_sample_rate
        ).astype(np.float32)
    else:
        resampled = mono_wave.copy()

    processed = normalize_waveform(
        resampled, mode=normalization, target_rms_db=target_rms_db
    )
    duration_s = float(len(processed) / target_sample_rate)

    diagnostics = AudioDiagnostics(
        source_path=str(path),
        original_sample_rate=orig_sr,
        original_channels=orig_channels,
        target_sample_rate=target_sample_rate,
        duration_s=duration_s,
        num_samples=int(len(processed)),
        peak_amplitude=quality["peak_amplitude"],
        rms_db=quality["rms_db"],
        clipped_samples=quality["clipped_samples"],
        clipping_ratio=quality["clipping_ratio"],
        is_clipped=quality["is_clipped"],
        non_silent_ratio=quality["non_silent_ratio"],
        is_silent=quality["is_silent"],
        normalization_applied=normalization,
    )

    return ProcessedAudio(
        waveform=processed,
        sample_rate=target_sample_rate,
        raw_waveform=mono_wave,
        raw_sample_rate=orig_sr,
        diagnostics=diagnostics,
    )


def preprocess_array(
    waveform: np.ndarray,
    orig_sr: int,
    target_sample_rate: int = 16000,
    normalization: str = "peak",
    target_rms_db: float = -20.0,
) -> np.ndarray:
    """Preprocess an in-memory waveform (for datasets or augmented audio)."""
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=-1 if arr.shape[-1] <= 8 else 0, dtype=np.float32)
    if orig_sr != target_sample_rate:
        arr = librosa.resample(arr, orig_sr=orig_sr, target_sr=target_sample_rate).astype(
            np.float32
        )
    return normalize_waveform(arr, mode=normalization, target_rms_db=target_rms_db)
