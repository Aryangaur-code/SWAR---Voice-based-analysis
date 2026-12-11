"""Experiment logging, persistence (CSV/JSON), and benchmarking pipeline."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


@dataclass
class ExperimentRecord:
    """Single reproducible ASR evaluation run entry."""

    run_id: str
    timestamp_utc: str
    sample_id: str
    dataset_source: str
    language_setting: str
    condition: str
    is_synthetic_noise: bool
    condition_params: Dict[str, Any]
    model_id: str
    architecture: str
    device: str
    audio_duration_s: float
    inference_latency_s: float
    real_time_factor: float
    reference_transcript: str
    hypothesis_transcript: str
    reference_normalized: str
    hypothesis_normalized: str
    wer: Optional[float]
    cer: Optional[float]
    substitutions: Optional[int] = None
    deletions: Optional[int] = None
    insertions: Optional[int] = None
    phonetic_wer: Optional[float] = None
    phonetic_cer: Optional[float] = None
    loop_detected: bool = False
    compression_ratio: float = 1.0
    fallback_used: bool = False
    seed: int = 42
    decoding_config: Dict[str, Any] = field(default_factory=dict)

    def to_flat_dict(self) -> Dict[str, Any]:
        """Flatten nested dicts for clean CSV export."""
        d = asdict(self)
        d["condition_params"] = json.dumps(self.condition_params, ensure_ascii=False)
        d["decoding_config"] = json.dumps(self.decoding_config, ensure_ascii=False)
        return d


class ExperimentLogger:
    """Append-safe CSV and JSON logger for experiment history."""

    def __init__(
        self,
        csv_path: str | Path = "experiments_output/experiment_history.csv",
        json_path: str | Path = "experiments_output/experiment_history.json",
    ) -> None:
        self.csv_path = Path(csv_path)
        self.json_path = Path(json_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.json_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def new_run_id() -> str:
        """Generate a short unique experiment identifier."""
        return uuid.uuid4().hex[:10]

    @staticmethod
    def utc_now_iso() -> str:
        """Return current UTC ISO-8601 timestamp."""
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def load_records(self) -> List[Dict[str, Any]]:
        """Load previously saved experiment records from JSON if available."""
        if not self.json_path.exists():
            return []
        with self.json_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []

    def append(self, records: List[ExperimentRecord]) -> pd.DataFrame:
        """Append new ExperimentRecord entries to both JSON and CSV stores."""
        existing = self.load_records()
        new_dicts = [asdict(r) for r in records]
        combined = existing + new_dicts

        with self.json_path.open("w", encoding="utf-8") as f:
            json.dump(combined, f, indent=2, ensure_ascii=False)

        flat_rows = []
        for item in combined:
            row = dict(item)
            if isinstance(row.get("condition_params"), dict):
                row["condition_params"] = json.dumps(
                    row["condition_params"], ensure_ascii=False
                )
            if isinstance(row.get("decoding_config"), dict):
                row["decoding_config"] = json.dumps(
                    row["decoding_config"], ensure_ascii=False
                )
            flat_rows.append(row)

        df = pd.DataFrame(flat_rows)
        df.to_csv(self.csv_path, index=False, encoding="utf-8")
        return df

    def to_dataframe(self) -> pd.DataFrame:
        """Load experiment history as a pandas DataFrame."""
        if self.csv_path.exists():
            return pd.read_csv(self.csv_path)
        records = self.load_records()
        return pd.DataFrame(records)
