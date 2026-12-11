"""Configuration dataclasses and YAML loader for CodeSwitch Lab."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class AudioConfig:
    """Audio loading and preprocessing settings."""

    target_sample_rate: int = 16000
    mono: bool = True
    normalization: str = "peak"  # "none", "peak", "rms"
    target_rms_db: float = -20.0
    silence_top_db: float = 30.0
    clipping_threshold: float = 0.99
    max_duration_seconds: float = 120.0


@dataclass
class WhisperConfig:
    """Whisper inference configuration."""

    model_id: str = "openai/whisper-small"
    language: str = "auto"
    task: str = "transcribe"
    beam_size: int = 1
    chunk_length_s: int = 30


@dataclass
class Wav2Vec2Config:
    """Fine-tuned wav2vec 2.0 CTC ASR configuration."""

    default_language: str = "en"
    checkpoints: Dict[str, str] = field(
        default_factory=lambda: {
            "en": "facebook/wav2vec2-base-960h",
            "hi": "theainerd/Wav2Vec2-large-xlsr-hindi",
        }
    )


@dataclass
class NormalizationConfig:
    """Transcript text normalization rules for Hindi, English, and Hinglish."""

    unicode_form: str = "NFC"
    lowercase: bool = True
    strip_punctuation: bool = True
    collapse_whitespace: bool = True
    keep_devanagari: bool = True


@dataclass
class RobustnessConfig:
    """Noise and speed perturbation test settings."""

    snr_levels_db: List[float] = field(default_factory=lambda: [20.0, 10.0, 5.0])
    speed_factors: List[float] = field(default_factory=lambda: [0.9, 1.1])
    seed: int = 42


@dataclass
class ExperimentsConfig:
    """Experiment tracking and export locations."""

    output_dir: str = "experiments_output"
    history_csv: str = "experiments_output/experiment_history.csv"
    history_json: str = "experiments_output/experiment_history.json"


@dataclass
class FineTuningConfig:
    """Optional fine-tuning configuration."""

    model_id: str = "facebook/wav2vec2-base-960h"
    objective: str = "ctc"
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    num_epochs: int = 3
    batch_size: int = 4
    early_stopping_patience: int = 2
    checkpoint_dir: str = "checkpoints/finetuned"


@dataclass
class LabConfig:
    """Top-level configuration container for CodeSwitch Lab."""

    project_name: str = "CodeSwitch Lab"
    random_seed: int = 42
    device: str = "auto"
    audio: AudioConfig = field(default_factory=AudioConfig)
    whisper: WhisperConfig = field(default_factory=WhisperConfig)
    wav2vec2: Wav2Vec2Config = field(default_factory=Wav2Vec2Config)
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    robustness: RobustnessConfig = field(default_factory=RobustnessConfig)
    experiments: ExperimentsConfig = field(default_factory=ExperimentsConfig)
    finetuning: FineTuningConfig = field(default_factory=FineTuningConfig)


def _merge_dataclass(cls: type, data: Optional[Dict[str, Any]]) -> Any:
    if not data:
        return cls()
    valid = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
    filtered = {k: v for k, v in data.items() if k in valid}
    return cls(**filtered)


def load_config(path: Optional[str | Path] = None) -> LabConfig:
    """Load configuration from YAML if provided, falling back to defaults."""
    if path is None:
        default_path = Path("config.yaml")
        if not default_path.exists():
            default_path = Path("config.example.yaml")
        if not default_path.exists():
            return LabConfig()
        path = default_path

    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    models_raw = raw.get("models", {})
    return LabConfig(
        project_name=raw.get("project_name", "CodeSwitch Lab"),
        random_seed=int(raw.get("random_seed", 42)),
        device=raw.get("device", "auto"),
        audio=_merge_dataclass(AudioConfig, raw.get("audio")),
        whisper=_merge_dataclass(WhisperConfig, models_raw.get("whisper")),
        wav2vec2=_merge_dataclass(Wav2Vec2Config, models_raw.get("wav2vec2")),
        normalization=_merge_dataclass(NormalizationConfig, raw.get("normalization")),
        robustness=_merge_dataclass(RobustnessConfig, raw.get("robustness")),
        experiments=_merge_dataclass(ExperimentsConfig, raw.get("experiments")),
        finetuning=_merge_dataclass(FineTuningConfig, raw.get("finetuning")),
    )


def resolve_device(requested: str = "auto") -> str:
    """Resolve compute device with safe CPU fallback when CUDA is unavailable."""
    import torch

    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"
