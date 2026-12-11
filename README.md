# CodeSwitch Lab

**CodeSwitch Lab** is a modular, research-oriented Speech Machine Learning & Automatic Speech Recognition (ASR) experimentation platform for **Hindi, English, and Hinglish (code-switched)** audio.

It provides end-to-end audio preprocessing and diagnostics, side-by-side inference comparing **Whisper** (`openai/whisper-small`) against **fine-tuned wav2vec 2.0 CTC** checkpoints, Hindi/Hinglish text normalization, **WER / CER / Latency / Real-Time Factor (RTF)** evaluation, reproducible **SNR noise & speed-perturbation** experiments, dataset split-leakage validation, an optional **CTC fine-tuning** module, and an **8-tab Gradio dashboard**.

---

## Key Features

- **Audio Loading & Preprocessing (`src/codeswitch_lab/audio.py`)**
  - Supports `.wav`, `.mp3`, and `.flac` (with automatic fallback to bundled `imageio-ffmpeg` when system FFmpeg is absent).
  - Preserves unmodified raw waveforms for reproducibility while providing configurable mono downmixing, 16 kHz resampling, and optional `peak` or `rms` normalization.
  - Inspects clipping, RMS level (dBFS), duration, and silence ratio, with safe error handling for missing, silent, corrupted, or oversized files.
- **Signal Visualization (`src/codeswitch_lab/visualization.py`)**
  - Generates 3-panel **Waveform + STFT Magnitude Spectrogram + 80-band Log-Mel Spectrogram** plots and **Noise/Speed Robustness** comparison charts.
- **ASR Inference (`src/codeswitch_lab/models/`)**
  - **Whisper (`whisper_asr.py`)**: `openai/whisper-small` encoder-decoder baseline with configurable language (`auto`, `en`, `hi`), beam size, and 30 s chunking.
  - **wav2vec 2.0 (`wav2vec2_asr.py`)**: Compatible fine-tuned CTC checkpoints (`facebook/wav2vec2-base-960h` for English, `theainerd/Wav2Vec2-large-xlsr-hindi` for Hindi). Explicitly rejects raw self-supervised feature extractors such as `facebook/wav2vec2-large-xlsr-53` without a trained CTC head.
  - Shared standardized `ASRResult` schema recording transcript, model ID, architecture, language setting, audio duration, latency, and RTF.
- **Text Normalization & Evaluation (`normalization.py`, `evaluation.py`)**
  - Unicode **NFC** normalization for Devanagari combining characters/nuktas, zero-width character removal, dataset markup tag stripping (`<hi-en>`), Latin lowercasing, and ASCII + Devanagari danda (`।`, `॥`) punctuation cleanup.
  - Computes exact `WER = (S + D + I) / N` and character-level `CER` via `jiwer`. Requires ground-truth reference transcripts for quantitative scoring (never fabricates metrics).
- **Controlled Robustness Suite (`robustness.py`)**
  - Reproducible seeded additive white Gaussian noise calibrated via $\text{SNR (dB)} = 10 \log_{10}(P_{\text{signal}} / P_{\text{noise}})$ at **20 dB**, **10 dB**, and **5 dB**.
  - Background-noise mixing support and phase-vocoder speed perturbation (**0.9x**, **1.1x**).
  - Synthetic perturbations are explicitly flagged (`is_synthetic_noise=True`).
- **Dataset Catalog & Split Validation (`datasets_loader.py`)**
  - Streaming small-subset loader (`streaming=True`) for Hugging Face datasets so large corpora are never downloaded automatically.
  - Speaker ID and utterance ID overlap checks (`validate_splits`) to prevent train/val/test data leakage.
- **8-Tab Gradio Dashboard (`src/codeswitch_lab/ui.py`, `app.py`)**
  - `Overview` · `Audio Lab` · `Model Comparison` · `Noise Robustness` · `Dataset Explorer` · `Fine-Tuning` · `Experiment History` · `Research Report`

---

## Project Structure

```text
CodeSwitch-Lab/
├── app.py                              # Gradio web dashboard entrypoint
├── config.example.yaml                 # Configurable models, audio, SNR/speed, datasets & training
├── requirements.txt                    # Pinned Python dependencies (tested on Python 3.13.2)
├── pytest.ini                          # Pytest configuration
├── README.md                           # Project documentation
├── REPORT.md                           # Experimental methodology & verified benchmark report
├── .gitignore                          # Excludes venv, AudioWAV, datasets, checkpoints & secrets
├── scripts/
│   ├── run_benchmark.py                # Reproducible CLI benchmark (CREMA-D, FLEURS Hindi, Hinglish)
│   └── run_finetune.py                 # Optional CLI CTC fine-tuning script
├── src/
│   └── codeswitch_lab/
│       ├── __init__.py
│       ├── config.py                   # Typed configuration loader & CPU/CUDA device resolver
│       ├── audio.py                    # Audio decoding, quality inspection & preprocessing
│       ├── visualization.py            # Waveform, STFT, Mel spectrogram & robustness charts
│       ├── normalization.py            # Hindi/Hinglish/English text normalization
│       ├── evaluation.py               # WER, CER, substitutions/deletions/insertions & RTF
│       ├── robustness.py               # SNR-calibrated Gaussian/background noise & speed perturbation
│       ├── datasets_loader.py          # Dataset catalog, streaming subset loader & split validator
│       ├── experiments.py              # CSV & JSON experiment logger
│       ├── finetune.py                 # Optional CTC fine-tuning (AdamW, LR scheduler, early stopping)
│       ├── ui.py                       # 8-tab Gradio interface
│       └── models/
│           ├── __init__.py
│           ├── schemas.py              # Shared ASRResult dataclass
│           ├── whisper_asr.py          # Whisper inference wrapper
│           └── wav2vec2_asr.py         # Fine-tuned wav2vec 2.0 CTC wrapper
├── experiments_output/                 # Logged CSV/JSON results & generated PNG figures
└── tests/
    ├── test_audio.py
    ├── test_datasets_splits.py
    ├── test_normalization_eval.py
    ├── test_robustness.py
    └── test_ui_and_experiments.py
```

---

## Setup Instructions

### 1. Windows (Local Development)

> **Prerequisites:** Python 3.10–3.13, Git, and optionally FFmpeg (note: `imageio-ffmpeg` is included in `requirements.txt` as an automatic fallback).

```powershell
git clone https://github.com/<your-username>/CodeSwitch-Lab.git
cd CodeSwitch-Lab

python -m venv venv
.\venv\Scripts\activate

pip install -r requirements.txt
copy config.example.yaml config.yaml
```

If you encounter Hugging Face `hf-xet` CAS download errors on restricted Windows networks, disable XetHub transfers before running models:

```powershell
$env:HF_HUB_DISABLE_XET="1"
```

*(Note: `codeswitch_lab/__init__.py` sets `HF_HUB_DISABLE_XET=1` automatically on import.)*

### 2. Google Colab (Recommended for GPU Experiments & Fine-Tuning)

```bash
!git clone https://github.com/<your-username>/CodeSwitch-Lab.git
%cd CodeSwitch-Lab
!pip install -r requirements.txt
!apt-get -qq install -y ffmpeg
```

Select **Runtime → Change runtime type → T4 GPU** (or A100) before running larger FLEURS/Kathbath evaluations or `scripts/run_finetune.py`.

---

## Running Tests, Benchmarks & the Dashboard

### Unit Tests (14 tests)
```powershell
.\venv\Scripts\python.exe -m pytest -v
```

### Reproducible CLI Benchmark
```powershell
# Run on local AudioWAV samples + small streaming subsets of FLEURS Hindi & Hinglish
.\venv\Scripts\python.exe scripts\run_benchmark.py --cremad-limit 4 --fleurs-hi-limit 3 --hinglish-limit 3
```
Outputs are written to `experiments_output/experiment_history.csv`, `experiments_output/experiment_history.json`, and PNG charts.

### Launch the Gradio Dashboard
```powershell
.\venv\Scripts\python.exe app.py
```

### Optional CTC Fine-Tuning (Explicitly Triggered)
```powershell
.\venv\Scripts\python.exe scripts\run_finetune.py --epochs 2
```

---

## Datasets & Licensing Instructions

Datasets are **not committed to this repository** (`AudioWAV/`, `data/`, and `datasets/` are excluded in `.gitignore`). Review each upstream dataset card and licence before downloading or redistributing:

| Dataset | Purpose | Access & Licence Notes |
| --- | --- | --- |
| **Google FLEURS** (`google/fleurs`, `hi_in` / `en_us`) | Clean Hindi & English testing (official `test` split kept untouched) | Open on Hugging Face, CC BY 4.0. Hindi and English are separate sets (not Hinglish). |
| **Mozilla Common Voice (Hindi)** | Additional Hindi speech experiments | Download via [Mozilla Data Collective](https://commonvoice.mozilla.org/en/datasets); review release-specific terms. |
| **AI4Bharat Kathbath** (`ai4bharat/Kathbath`, `hindi`) | Hindi training / fine-tuning | CC BY 4.0; Hugging Face access may require accepting dataset terms. |
| **AI4Bharat IndicVoices** (`ai4bharat/IndicVoices`) | Conversational Indian-language extension | Gated on Hugging Face (`huggingface-cli login` + access approval required). |
| **Hinglish Dataset** (`agarwalayushi/hinglish`) | Code-switching evaluation (`train` split inspected) | Aggregates upstream sources; verify individual component licences before redistribution. |
| **CREMA-D (`AudioWAV/`)** | Optional local English emotional speech test clips | Download separately; do not commit raw audio corpora to GitHub. |

---

## Hardware Requirements & Limitations

- **CPU Fallback:** All inference and evaluation pipelines fall back automatically to CPU when CUDA is unavailable (`PyTorch 2.15.0+cpu` verified). Expect `RTF ~ 0.08–0.22` for wav2vec 2.0 CTC and `RTF ~ 0.66–1.56` for `openai/whisper-small` on CPU.
- **GPU Recommendations:**
  - Inference & batch evaluation: **6–8 GB VRAM** (e.g., Colab T4) recommended for faster `openai/whisper-small` and `Wav2Vec2-large-xlsr` runs.
  - Fine-tuning (`Wav2Vec2-large-xlsr` / `Whisper-small`): **12–16 GB VRAM** recommended with fp16 / gradient accumulation.
- **Download Sizes:** First-time runs download pretrained weights from Hugging Face (`openai/whisper-small`, `facebook/wav2vec2-base-960h`, `theainerd/Wav2Vec2-large-xlsr-hindi`), so ensure ~3 GB of free disk space and stable HTTPS access.

---

## Verified Benchmark Snapshot (CPU, `seed=42`)

Summary from 67 real logged runs in [`experiments_output/experiment_history.csv`](experiments_output/experiment_history.csv) (see [`REPORT.md`](REPORT.md) for full condition tables and error analysis):

| Dataset | Model | Clean WER | Clean CER | 5 dB SNR WER | Clean RTF (CPU) |
| --- | --- | ---: | ---: | ---: | ---: |
| CREMA-D English (`AudioWAV`, n=4) | `facebook/wav2vec2-base-960h` | 0.0625 | 0.0178 | 0.4750 | 0.0885 |
| CREMA-D English (`AudioWAV`, n=4) | `openai/whisper-small` | 0.1125 | 0.1147 | 0.1500 | 0.8943 |
| FLEURS Hindi (`hi_in` test, n=3) | `openai/whisper-small` | 0.5311 | 0.2273 | 0.8584 | 0.6568 |
| FLEURS Hindi (`hi_in` test, n=3) | `theainerd/Wav2Vec2-large-xlsr-hindi` | 0.6406 | 0.2798 | 0.9250 | 0.2155 |
| Hinglish (`agarwalayushi/hinglish`, n=3) | `openai/whisper-small` (`auto`) | 2.3431 | 1.8613 | — | 1.5600 |

---

## Verification Status

- `pytest -v`: **14 / 14 passed** covering audio preprocessing, clipping/silence/corrupt-file handling, Hindi/Hinglish Unicode normalization, WER/CER math, SNR calibration & seed reproducibility, raw `xlsr-53` checkpoint rejection, dataset split leakage detection, experiment CSV/JSON logging, figure rendering, and Gradio UI instantiation.
