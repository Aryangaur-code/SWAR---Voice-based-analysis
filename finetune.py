"""Optional ASR fine-tuning module (CTC objective with AdamW, LR scheduler, and early stopping).

NOTE: Fine-tuning is an optional advanced workflow and is NEVER launched automatically.
GPU acceleration (>= 8 GB VRAM recommended for wav2vec 2.0 XLS-R / Whisper-small) is
strongly recommended for non-trivial training subsets; CPU execution is supported only
for tiny smoke tests.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.optim import AdamW
from transformers import AutoModelForCTC, AutoProcessor, get_linear_schedule_with_warmup

from .config import resolve_device
from .datasets_loader import SpeechSample, validate_splits
from .models.wav2vec2_asr import validate_asr_checkpoint


@dataclass
class FineTuneHistory:
    """Recorded epoch-level training/validation metrics and saved checkpoint metadata."""

    model_id: str
    objective: str
    device: str
    epochs_completed: int
    best_val_loss: float
    stopped_early: bool
    checkpoint_dir: str
    epoch_logs: List[Dict[str, float]]


def get_hardware_requirements_summary() -> Dict[str, Any]:
    """Return honest compute and memory guidance for fine-tuning ASR models."""
    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "None (CPU fallback)"
    return {
        "cuda_available": cuda_available,
        "detected_gpu": gpu_name,
        "recommended_gpu_vram_wav2vec2_base": "6-8 GB VRAM (batch size 4-8)",
        "recommended_gpu_vram_xlsr_or_whisper_small": "12-16 GB VRAM (Colab T4 / A100 with fp16 + gradient accumulation)",
        "cpu_note": "CPU fine-tuning is slow and intended only for pipeline verification on tiny subsets (e.g., 4-10 clips).",
    }


def finetune_wav2vec2_ctc(
    train_samples: Sequence[SpeechSample],
    val_samples: Sequence[SpeechSample],
    test_samples: Sequence[SpeechSample] = (),
    model_id: str = "facebook/wav2vec2-base-960h",
    learning_rate: float = 3e-5,
    weight_decay: float = 0.01,
    num_epochs: int = 3,
    early_stopping_patience: int = 2,
    checkpoint_dir: str | Path = "checkpoints/finetuned",
    device: str = "auto",
    seed: int = 42,
) -> FineTuneHistory:
    """Run controlled CTC fine-tuning with AdamW, linear LR schedule, and early stopping.

    Enforces zero train/val/test leakage before training starts.
    """
    if not train_samples or not val_samples:
        raise ValueError("Both train_samples and val_samples must be non-empty.")

    validate_asr_checkpoint(model_id)
    validate_splits(train_samples, val_samples, test_samples)

    torch.manual_seed(seed)
    np.random.seed(seed)

    resolved_device = resolve_device(device)
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForCTC.from_pretrained(model_id)
    model.to(resolved_device)

    # Freeze convolutional feature encoder for small-subset stability
    if hasattr(model, "freeze_feature_encoder"):
        model.freeze_feature_encoder()

    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    total_steps = max(1, len(train_samples) * num_epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )

    out_dir = Path(checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    patience_counter = 0
    stopped_early = False
    epoch_logs: List[Dict[str, float]] = []

    def _prepare_batch(sample: SpeechSample) -> Dict[str, torch.Tensor]:
        if sample.audio_array is None:
            raise ValueError(f"Sample '{sample.sample_id}' is missing loaded audio_array.")
        inputs = processor(
            sample.audio_array,
            sampling_rate=sample.sample_rate,
            return_tensors="pt",
            padding=True,
        )
        labels = processor(text=sample.transcript, return_tensors="pt").input_ids
        return {
            "input_values": inputs.input_values.to(resolved_device),
            "labels": labels.to(resolved_device),
        }

    for epoch in range(1, num_epochs + 1):
        model.train()
        train_losses: List[float] = []
        for sample in train_samples:
            batch = _prepare_batch(sample)
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            train_losses.append(float(loss.detach().cpu().item()))

        model.eval()
        val_losses: List[float] = []
        with torch.inference_mode():
            for sample in val_samples:
                batch = _prepare_batch(sample)
                outputs = model(**batch)
                val_losses.append(float(outputs.loss.detach().cpu().item()))

        mean_train = float(np.mean(train_losses))
        mean_val = float(np.mean(val_losses))
        epoch_logs.append(
            {
                "epoch": float(epoch),
                "train_loss": round(mean_train, 4),
                "val_loss": round(mean_val, 4),
            }
        )

        if mean_val < best_val_loss:
            best_val_loss = mean_val
            patience_counter = 0
            model.save_pretrained(out_dir)
            processor.save_pretrained(out_dir)
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                stopped_early = True
                break

    history = FineTuneHistory(
        model_id=model_id,
        objective="CTC",
        device=resolved_device,
        epochs_completed=len(epoch_logs),
        best_val_loss=round(best_val_loss, 4),
        stopped_early=stopped_early,
        checkpoint_dir=str(out_dir),
        epoch_logs=epoch_logs,
    )

    with (out_dir / "finetune_history.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(history), f, indent=2)

    return history
