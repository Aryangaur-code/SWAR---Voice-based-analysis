"""Dataset catalog, small-subset streaming loaders, and train/val/test split validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


class SplitLeakageError(ValueError):
    """Raised when speaker IDs or sample IDs overlap across train/val/test splits."""


@dataclass(frozen=True)
class DatasetInfo:
    """Metadata and access instructions for supported speech datasets."""

    key: str
    name: str
    hf_id: Optional[str]
    config: Optional[str]
    languages: str
    is_codeswitching: bool
    access_type: str
    license_note: str
    usage_role: str
    download_instructions: str


DATASET_CATALOG: Dict[str, DatasetInfo] = {
    "fleurs_hi": DatasetInfo(
        key="fleurs_hi",
        name="Google FLEURS – Hindi",
        hf_id="google/fleurs",
        config="hi_in",
        languages="Hindi (hi)",
        is_codeswitching=False,
        access_type="Open (Hugging Face)",
        license_note="CC BY 4.0 (verify dataset card before redistribution)",
        usage_role="Hindi baseline testing & small training subset (keep official test split untouched)",
        download_instructions='load_dataset("google/fleurs", "hi_in", split="test", streaming=True)',
    ),
    "fleurs_en": DatasetInfo(
        key="fleurs_en",
        name="Google FLEURS – English",
        hf_id="google/fleurs",
        config="en_us",
        languages="English (en)",
        is_codeswitching=False,
        access_type="Open (Hugging Face)",
        license_note="CC BY 4.0 (separate English set, not Hinglish)",
        usage_role="English baseline testing",
        download_instructions='load_dataset("google/fleurs", "en_us", split="test", streaming=True)',
    ),
    "common_voice_hi": DatasetInfo(
        key="common_voice_hi",
        name="Mozilla Common Voice – Hindi",
        hf_id=None,
        config="hi",
        languages="Hindi (hi)",
        is_codeswitching=False,
        access_type="Manual download (Mozilla Data Collective)",
        license_note="CC0 / release-specific terms via commonvoice.mozilla.org",
        usage_role="Additional Hindi speech experiments",
        download_instructions="Download archive from https://commonvoice.mozilla.org/en/datasets and point local manifest to extracted clips.",
    ),
    "kathbath_hi": DatasetInfo(
        key="kathbath_hi",
        name="AI4Bharat Kathbath – Hindi",
        hf_id="ai4bharat/Kathbath",
        config="hindi",
        languages="Hindi (hi)",
        is_codeswitching=False,
        access_type="Hugging Face (may require accepting dataset terms)",
        license_note="CC BY 4.0 (verify current dataset card)",
        usage_role="Hindi training & fine-tuning experiments",
        download_instructions='load_dataset("ai4bharat/Kathbath", "hindi", split="train", streaming=True)',
    ),
    "indicvoices_hi": DatasetInfo(
        key="indicvoices_hi",
        name="AI4Bharat IndicVoices",
        hf_id="ai4bharat/IndicVoices",
        config="hindi",
        languages="Hindi + 21 Indian languages",
        is_codeswitching=False,
        access_type="Gated on Hugging Face (HF login + access approval required)",
        license_note="Verify current AI4Bharat IndicVoices dataset card and terms",
        usage_role="Advanced conversational / extempore Indian-language extension",
        download_instructions='huggingface-cli login; load_dataset("ai4bharat/IndicVoices", "hindi", split="valid", streaming=True)',
    ),
    "hinglish": DatasetInfo(
        key="hinglish",
        name="Candidate Hinglish Dataset",
        hf_id="agarwalayushi/hinglish",
        config="default",
        languages="Hinglish (Hindi-English code-switching)",
        is_codeswitching=True,
        access_type="Hugging Face (inspect upstream licences)",
        license_note="Aggregates upstream sources; verify individual component licences before redistribution",
        usage_role="Code-switching evaluation after licence/source review",
        download_instructions='load_dataset("agarwalayushi/hinglish", split="test", streaming=True)',
    ),
}


@dataclass
class SpeechSample:
    """Unified speech sample representation for evaluation and fine-tuning."""

    sample_id: str
    speaker_id: str
    language: str
    transcript: str
    audio_array: Optional[np.ndarray] = None
    sample_rate: int = 16000
    audio_path: Optional[str] = None
    split: str = "test"
    source_dataset: str = "unknown"


def get_dataset_catalog_rows() -> List[Dict[str, Any]]:
    """Return dataset catalog metadata as a list of dictionaries for display."""
    return [asdict(info) for info in DATASET_CATALOG.values()]


def validate_splits(
    train_samples: Sequence[SpeechSample],
    val_samples: Sequence[SpeechSample],
    test_samples: Sequence[SpeechSample],
) -> Dict[str, Any]:
    """Validate that train, validation, and test splits have zero sample or speaker leakage."""
    splits = {
        "train": list(train_samples),
        "val": list(val_samples),
        "test": list(test_samples),
    }

    id_sets = {name: {s.sample_id for s in items} for name, items in splits.items()}
    speaker_sets = {
        name: {s.speaker_id for s in items if s.speaker_id and s.speaker_id != "unknown"}
        for name, items in splits.items()
    }

    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for a, b in pairs:
        id_overlap = id_sets[a] & id_sets[b]
        if id_overlap:
            raise SplitLeakageError(
                f"Sample ID leakage detected between '{a}' and '{b}': "
                f"{sorted(list(id_overlap))[:5]}"
            )
        spk_overlap = speaker_sets[a] & speaker_sets[b]
        if spk_overlap:
            raise SplitLeakageError(
                f"Speaker ID leakage detected between '{a}' and '{b}': "
                f"{sorted(list(spk_overlap))[:5]}"
            )

    return {
        "train_count": len(splits["train"]),
        "val_count": len(splits["val"]),
        "test_count": len(splits["test"]),
        "train_speakers": len(speaker_sets["train"]),
        "val_speakers": len(speaker_sets["val"]),
        "test_speakers": len(speaker_sets["test"]),
        "leakage_detected": False,
    }


def load_hf_streaming_subset(
    dataset_key: str,
    split: str = "test",
    limit: int = 5,
) -> List[SpeechSample]:
    """Stream only `limit` samples from a Hugging Face dataset without full corpus download."""
    if dataset_key not in DATASET_CATALOG:
        raise KeyError(
            f"Unknown dataset key '{dataset_key}'. Available: {list(DATASET_CATALOG)}"
        )

    info = DATASET_CATALOG[dataset_key]
    if not info.hf_id:
        raise ValueError(
            f"Dataset '{info.name}' requires manual download: {info.download_instructions}"
        )

    from datasets import Audio, load_dataset
    import io
    import soundfile as sf
    import librosa

    try:
        if info.config and info.config != "default":
            ds = load_dataset(info.hf_id, info.config, split=split, streaming=True)
        else:
            ds = load_dataset(info.hf_id, split=split, streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False))
    except Exception as exc:
        raise RuntimeError(
            f"Could not stream '{info.hf_id}' (config={info.config}, split={split}). "
            f"Check internet access, HF authentication (for gated datasets), or dataset card. Error: {exc}"
        ) from exc

    samples: List[SpeechSample] = []
    for idx, row in enumerate(ds.take(limit)):
        audio_obj = row.get("audio", {})
        arr = np.array([], dtype=np.float32)
        sr = 16000
        raw_bytes = audio_obj.get("bytes")
        raw_path = audio_obj.get("path")
        if raw_bytes:
            try:
                data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                if data.ndim > 1:
                    data = np.mean(data, axis=1, dtype=np.float32)
                arr = np.asarray(data, dtype=np.float32)
            except Exception:
                arr, sr = librosa.load(io.BytesIO(raw_bytes), sr=16000, mono=True)
        elif raw_path:
            arr, sr = librosa.load(raw_path, sr=16000, mono=True)

        if sr != 16000 and arr.size > 0:
            arr = librosa.resample(arr, orig_sr=sr, target_sr=16000).astype(np.float32)
            sr = 16000

        transcript = (
            row.get("transcription")
            or row.get("raw_transcription")
            or row.get("sentence")
            or row.get("text")
            or ""
        )
        sample_id = str(row.get("id", f"{dataset_key}_{split}_{idx}"))
        speaker_id = str(row.get("speaker_id", row.get("client_id", "unknown")))
        lang = info.languages

        samples.append(
            SpeechSample(
                sample_id=sample_id,
                speaker_id=speaker_id,
                language=lang,
                transcript=str(transcript).strip(),
                audio_array=arr,
                sample_rate=sr,
                split=split,
                source_dataset=info.hf_id,
            )
        )

    return samples


def list_local_cremad_files(
    audio_dir: str | Path = "AudioWAV",
    limit: Optional[int] = None,
) -> List[Dict[str, str]]:
    """Inspect local CREMA-D style WAV filenames (<ActorID>_<Sentence>_<Emotion>_<Level>.wav)."""
    directory = Path(audio_dir)
    if not directory.exists():
        return []

    records: List[Dict[str, str]] = []
    for wav_path in sorted(directory.glob("*.wav")):
        parts = wav_path.stem.split("_")
        actor_id = parts[0] if len(parts) > 0 else "unknown"
        sentence_code = parts[1] if len(parts) > 1 else "unknown"
        emotion = parts[2] if len(parts) > 2 else "unknown"
        level = parts[3] if len(parts) > 3 else "unknown"
        records.append(
            {
                "sample_id": wav_path.stem,
                "speaker_id": actor_id,
                "sentence_code": sentence_code,
                "emotion": emotion,
                "intensity": level,
                "audio_path": str(wav_path),
            }
        )
        if limit is not None and len(records) >= limit:
            break
    return records
