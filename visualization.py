"""Waveform, STFT, Mel spectrogram, and experiment result visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_waveform_and_spectrograms(
    waveform: np.ndarray,
    sample_rate: int,
    title: str = "Audio Signal Analysis",
    output_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Generate a 3-panel figure: waveform, STFT magnitude spectrogram, and Mel spectrogram."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), constrained_layout=True)

    times = np.arange(len(waveform)) / float(sample_rate)
    axes[0].plot(times, waveform, linewidth=0.8, color="#1f77b4")
    axes[0].set_title(f"{title} — Waveform")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(alpha=0.25)

    # STFT spectrogram
    stft_mag = np.abs(librosa.stft(waveform, n_fft=512, hop_length=160))
    stft_db = librosa.amplitude_to_db(np.maximum(stft_mag, 1e-6), ref=np.max)
    img1 = librosa.display.specshow(
        stft_db,
        sr=sample_rate,
        hop_length=160,
        x_axis="time",
        y_axis="hz",
        ax=axes[1],
        cmap="magma",
    )
    axes[1].set_title("STFT Magnitude Spectrogram (dB)")
    fig.colorbar(img1, ax=axes[1], format="%+2.0f dB")

    # Mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=waveform, sr=sample_rate, n_fft=512, hop_length=160, n_mels=80
    )
    mel_db = librosa.power_to_db(np.maximum(mel_spec, 1e-8), ref=np.max)
    img2 = librosa.display.specshow(
        mel_db,
        sr=sample_rate,
        hop_length=160,
        x_axis="time",
        y_axis="mel",
        ax=axes[2],
        cmap="viridis",
    )
    axes[2].set_title("Log-Mel Spectrogram (80 bands)")
    fig.colorbar(img2, ax=axes[2], format="%+2.0f dB")

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)

    return fig


def plot_robustness_curves(
    df: pd.DataFrame,
    output_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot WER and CER across noise/speed conditions grouped by model."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)

    if df.empty:
        for ax in axes:
            ax.text(0.5, 0.5, "No robustness measurements yet", ha="center", va="center")
        return fig

    summary = (
        df.groupby(["condition", "model_id"], as_index=False)[["wer", "cer"]]
        .mean()
    )

    conditions = list(dict.fromkeys(df["condition"].tolist()))
    models = sorted(summary["model_id"].unique().tolist())

    x = np.arange(len(conditions))
    width = 0.35 if len(models) > 1 else 0.5

    for idx, model in enumerate(models):
        sub = summary[summary["model_id"] == model].set_index("condition")
        wer_vals = [float(sub.loc[c, "wer"]) * 100.0 if c in sub.index else 0.0 for c in conditions]
        cer_vals = [float(sub.loc[c, "cer"]) * 100.0 if c in sub.index else 0.0 for c in conditions]
        offset = (idx - (len(models) - 1) / 2.0) * width

        axes[0].bar(x + offset, wer_vals, width=width, label=model)
        axes[1].bar(x + offset, cer_vals, width=width, label=model)

    for ax, metric_name in zip(axes, ["Word Error Rate (%)", "Character Error Rate (%)"]):
        ax.set_xticks(x)
        ax.set_xticklabels(conditions, rotation=25, ha="right")
        ax.set_ylabel(metric_name)
        ax.set_title(f"{metric_name} by Acoustic Condition")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)

    return fig
