"""Shared output schemas for ASR model inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict


@dataclass
class ASRResult:
    """Standardized output schema returned by all ASR inference wrappers."""

    transcript: str
    model_id: str
    architecture: str
    language_setting: str
    audio_duration_s: float
    inference_latency_s: float
    real_time_factor: float
    device: str
    decoding_config: Dict[str, Any] = field(default_factory=dict)
    loop_detected: bool = False
    compression_ratio: float = 1.0
    fallback_used: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert the ASR result into a JSON-serializable dictionary."""
        return asdict(self)
