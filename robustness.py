"""Controlled acoustic perturbations: Gaussian noise (SNR dB), background noise, and speed."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import librosa
import numpy as np


@dataclass
class PerturbedAudio:
    """Represents a single acoustic test condition derived from a clean waveform."""

    condition: str
    waveform: np.ndarray
    sample_rate: int
    is_synthetic: bool
    parameters: Dict[str, Any] = field(default_factory=dict)


def compute_signal_power(waveform: np.ndarray) -> float:
    """Compute mean squared signal power P_signal = mean(x^2)."""
    if waveform.size == 0:
        return 0.0
    return float(np.mean(np.square(waveform, dtype=np.float64)))


def measure_snr_db(clean: np.ndarray, noisy: np.ndarray) -> float:
    """Measure empirical SNR (dB) = 10 * log10(P_signal / P_noise)."""
    noise = np.asarray(noisy, dtype=np.float64) - np.asarray(clean, dtype=np.float64)
    p_sig = compute_signal_power(clean)
    p_noise = compute_signal_power(noise)
    if p_noise <= 1e-18:
        return float("inf")
    if p_sig <= 1e-18:
        return float("-inf")
    return float(10.0 * np.log10(p_sig / p_noise))


def add_gaussian_noise(
    waveform: np.ndarray,
    snr_db: float,
    seed: int = 42,
    clip_output: bool = True,
) -> np.ndarray:
    """Add zero-mean white Gaussian noise calibrated to a target SNR in dB."""
    clean = np.asarray(waveform, dtype=np.float32)
    p_signal = compute_signal_power(clean)
    if p_signal <= 1e-12:
        return clean.copy()

    target_noise_power = p_signal / (10.0 ** (snr_db / 10.0))
    noise_std = float(np.sqrt(target_noise_power))

    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=noise_std, size=clean.shape).astype(np.float32)
    noisy = clean + noise
    if clip_output:
        noisy = np.clip(noisy, -1.0, 1.0)
    return noisy.astype(np.float32)


def add_background_noise(
    waveform: np.ndarray,
    background_noise: np.ndarray,
    snr_db: float,
    seed: int = 42,
    clip_output: bool = True,
) -> np.ndarray:
    """Mix a real background noise recording into clean speech at a target SNR in dB."""
    clean = np.asarray(waveform, dtype=np.float32)
    bg = np.asarray(background_noise, dtype=np.float32)
    if bg.size == 0:
        raise ValueError("Background noise waveform is empty.")

    p_signal = compute_signal_power(clean)
    if p_signal <= 1e-12:
        return clean.copy()

    # Tile or random-crop background noise to match clean speech length
    if len(bg) < len(clean):
        reps = int(np.ceil(len(clean) / len(bg)))
        bg_matched = np.tile(bg, reps)[: len(clean)]
    elif len(bg) > len(clean):
        rng = np.random.default_rng(seed)
        start = int(rng.integers(0, len(bg) - len(clean) + 1))
        bg_matched = bg[start : start + len(clean)]
    else:
        bg_matched = bg

    p_bg = compute_signal_power(bg_matched)
    if p_bg <= 1e-12:
        raise ValueError("Background noise waveform has near-zero energy.")

    target_noise_power = p_signal / (10.0 ** (snr_db / 10.0))
    scale = float(np.sqrt(target_noise_power / p_bg))
    mixed = clean + scale * bg_matched
    if clip_output:
        mixed = np.clip(mixed, -1.0, 1.0)
    return mixed.astype(np.float32)


def perturb_speed(
    waveform: np.ndarray,
    speed_factor: float,
) -> np.ndarray:
    """Alter speaking speed without changing pitch using phase-vocoder time stretch."""
    if speed_factor <= 0:
        raise ValueError(f"speed_factor must be positive, got {speed_factor}")
    if abs(speed_factor - 1.0) < 1e-6:
        return np.asarray(waveform, dtype=np.float32).copy()
    stretched = librosa.effects.time_stretch(
        np.asarray(waveform, dtype=np.float32), rate=float(speed_factor)
    )
    return np.clip(stretched, -1.0, 1.0).astype(np.float32)


def generate_robustness_suite(
    waveform: np.ndarray,
    sample_rate: int,
    snr_levels_db: List[float] | None = None,
    speed_factors: List[float] | None = None,
    seed: int = 42,
    background_noise: np.ndarray | None = None,
) -> List[PerturbedAudio]:
    """Generate clean, synthetic Gaussian noise, optional background noise, and speed variants."""
    snrs = snr_levels_db if snr_levels_db is not None else [20.0, 10.0, 5.0]
    speeds = speed_factors if speed_factors is not None else [0.9, 1.1]

    suite: List[PerturbedAudio] = [
        PerturbedAudio(
            condition="clean",
            waveform=np.asarray(waveform, dtype=np.float32).copy(),
            sample_rate=sample_rate,
            is_synthetic=False,
            parameters={"seed": seed},
        )
    ]

    for snr in snrs:
        noisy = add_gaussian_noise(waveform, snr_db=float(snr), seed=seed)
        actual_snr = measure_snr_db(waveform, noisy)
        suite.append(
            PerturbedAudio(
                condition=f"gaussian_snr_{int(snr) if float(snr).is_integer() else snr}db",
                waveform=noisy,
                sample_rate=sample_rate,
                is_synthetic=True,
                parameters={
                    "noise_type": "gaussian",
                    "target_snr_db": float(snr),
                    "measured_snr_db": round(actual_snr, 2),
                    "seed": seed,
                },
            )
        )

    if background_noise is not None:
        for snr in snrs:
            mixed = add_background_noise(
                waveform, background_noise=background_noise, snr_db=float(snr), seed=seed
            )
            suite.append(
                PerturbedAudio(
                    condition=f"bg_noise_snr_{int(snr) if float(snr).is_integer() else snr}db",
                    waveform=mixed,
                    sample_rate=sample_rate,
                    is_synthetic=False,
                    parameters={
                        "noise_type": "background_recording",
                        "target_snr_db": float(snr),
                        "seed": seed,
                    },
                )
            )

    for factor in speeds:
        sped = perturb_speed(waveform, speed_factor=float(factor))
        suite.append(
            PerturbedAudio(
                condition=f"speed_{factor}x",
                waveform=sped,
                sample_rate=sample_rate,
                is_synthetic=True,
                parameters={"speed_factor": float(factor)},
            )
        )

    return suite
