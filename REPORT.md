# CodeSwitch Lab — Experimental Research Report

**Platform:** CodeSwitch Lab (`v0.1.0`)  
**Compute Environment:** Windows, Python 3.13.2, PyTorch `2.15.0+cpu` (CPU fallback active; CUDA unavailable)  
**Total Recorded Evaluation Runs:** 67 (`experiments_output/experiment_history.csv` & `.json`)  

---

## 1. Methodology

### 1.1 Audio Preprocessing
All audio inputs are decoded while preserving the raw original waveform, inspected for clipping (`|x| >= 0.99`) and silence (`non_silent_ratio < 0.02` at `top_db = 30`), converted to mono, resampled to **16,000 Hz**, and peak-normalized (`x / max(|x|)`).

### 1.2 Models Evaluated
| Role | Model ID | Architecture | Notes |
| --- | --- | --- | --- |
| Multilingual Baseline | `openai/whisper-small` | Transformer Encoder-Decoder | `task="transcribe"`, `beam_size=1`, 30 s chunking |
| English CTC Baseline | `facebook/wav2vec2-base-960h` | wav2vec 2.0 + CTC | Greedy CTC argmax decoding (`Wav2Vec2CTCTokenizer`) |
| Hindi CTC Baseline | `theainerd/Wav2Vec2-large-xlsr-hindi` | wav2vec 2.0 XLS-R + CTC | Fine-tuned Hindi CTC checkpoint; raw `xlsr-53` without CTC head is rejected |

### 1.3 Text Normalization & Scoring
Before computing `WER = (S + D + I) / N` and character-level `CER` via `jiwer`:
1. Apply **Unicode NFC** normalization (critical for Devanagari combining matras and nukta sequences).
2. Strip zero-width characters (`\u200b`, `\u200c`, `\u200d`, `\ufeff`) and dataset markup tags (`<hi-en>`, `<hi>`, `<en>`).
3. Lowercase Latin characters.
4. Strip ASCII punctuation and Devanagari danda (`।`, `॥`).
5. Collapse repeated whitespace.

### 1.4 Controlled Robustness Suite
Each evaluated clean utterance is tested with `seed = 42` across:
- **Clean** (original preprocessed audio)
- **Synthetic Additive Gaussian Noise** calibrated via $\text{SNR (dB)} = 10 \log_{10}(P_{\text{signal}} / P_{\text{noise}})$ at **20 dB**, **10 dB**, and **5 dB**
- **Phase-Vocoder Speed Perturbation** at **0.9x** and **1.1x**

---

## 2. Measured Results

### 2.1 English Speech (`local_cremad_AudioWAV`, 4 utterances, 38 total runs)
| Model | Condition | Mean WER | Mean CER | Mean Latency (s) | Mean RTF |
| --- | --- | ---: | ---: | ---: | ---: |
| `facebook/wav2vec2-base-960h` | `clean` | **0.0625** | **0.0178** | **0.1932** | **0.0885** |
| `facebook/wav2vec2-base-960h` | `gaussian_snr_20db` *(synthetic)* | 0.0833 | 0.0714 | 0.1594 | 0.0751 |
| `facebook/wav2vec2-base-960h` | `gaussian_snr_10db` *(synthetic)* | 0.2583 | 0.1003 | 0.1689 | 0.0800 |
| `facebook/wav2vec2-base-960h` | `gaussian_snr_5db` *(synthetic)* | 0.4750 | 0.3179 | 0.1550 | 0.0732 |
| `facebook/wav2vec2-base-960h` | `speed_0.9x` *(synthetic)* | 0.6917 | 0.3281 | 0.1772 | 0.0756 |
| `facebook/wav2vec2-base-960h` | `speed_1.1x` *(synthetic)* | 0.8250 | 0.5389 | 0.1498 | 0.0781 |
| `openai/whisper-small` | `clean` | 0.1125 | 0.1147 | 1.9411 | 0.8943 |
| `openai/whisper-small` | `gaussian_snr_20db` *(synthetic)* | 0.1500 | 0.1529 | 1.9176 | 0.9103 |
| `openai/whisper-small` | `gaussian_snr_10db` *(synthetic)* | 0.1500 | 0.1529 | 1.8995 | 0.9028 |
| `openai/whisper-small` | `gaussian_snr_5db` *(synthetic)* | **0.1500** | **0.1529** | 1.8913 | 0.8986 |
| `openai/whisper-small` | `speed_0.9x` *(synthetic)* | 0.5167 | 0.4664 | 1.8862 | 0.8062 |
| `openai/whisper-small` | `speed_1.1x` *(synthetic)* | 0.5167 | 0.4068 | 1.9046 | 0.9954 |

### 2.2 Hindi Speech (`google/fleurs` `hi_in` official `test` split, 3 utterances, 26 total runs)
| Model | Condition | Mean WER | Mean CER | Mean Latency (s) | Mean RTF |
| --- | --- | ---: | ---: | ---: | ---: |
| `openai/whisper-small` | `clean` | **0.5311** | **0.2273** | 8.1071 | 0.6568 |
| `openai/whisper-small` | `gaussian_snr_20db` *(synthetic)* | 0.5916 | 0.2673 | 8.0014 | 0.6968 |
| `openai/whisper-small` | `gaussian_snr_10db` *(synthetic)* | 0.7125 | 0.3823 | 7.6836 | 0.6657 |
| `openai/whisper-small` | `gaussian_snr_5db` *(synthetic)* | 0.8584 | 0.8580 | 12.5609 | 1.0197 |
| `openai/whisper-small` | `speed_0.9x` *(synthetic)* | 0.7416 | 0.4144 | 8.8533 | 0.7072 |
| `openai/whisper-small` | `speed_1.1x` *(synthetic)* | 1.6500 | 1.1094 | 12.5007 | 1.1276 |
| `theainerd/Wav2Vec2-large-xlsr-hindi` | `clean` | 0.6406 | 0.2798 | **2.6638** | **0.2155** |
| `theainerd/Wav2Vec2-large-xlsr-hindi` | `gaussian_snr_20db` *(synthetic)* | 0.8083 | 0.3628 | 2.0383 | 0.1768 |
| `theainerd/Wav2Vec2-large-xlsr-hindi` | `gaussian_snr_10db` *(synthetic)* | 0.8375 | 0.4691 | 2.1059 | 0.1834 |
| `theainerd/Wav2Vec2-large-xlsr-hindi` | `gaussian_snr_5db` *(synthetic)* | 0.9250 | 0.5688 | 2.2126 | 0.1946 |
| `theainerd/Wav2Vec2-large-xlsr-hindi` | `speed_0.9x` *(synthetic)* | 0.8167 | 0.4511 | 2.5160 | 0.1974 |
| `theainerd/Wav2Vec2-large-xlsr-hindi` | `speed_1.1x` *(synthetic)* | 0.8875 | 0.5062 | 2.0280 | 0.1992 |

### 2.3 Hinglish Code-Switching (`agarwalayushi/hinglish` `train` subset, 3 utterances)
| Model | Condition | Mean WER | Mean CER | Mean Latency (s) | Mean RTF |
| --- | --- | ---: | ---: | ---: | ---: |
| `openai/whisper-small` (`language="auto"`) | `clean` | 2.3431 | 1.8613 | 16.5132 | 1.5600 |

---

## 3. Key Findings, Failure Modes & Lessons Learned

1. **Speed vs. Noise Robustness Trade-Off:** On CPU, wav2vec 2.0 CTC models run **~3x to 10x faster** (`RTF 0.07–0.22`) than `openai/whisper-small` (`RTF 0.66–1.02`), but Whisper maintains markedly higher accuracy under additive Gaussian noise down to 5 dB SNR on English (`0.1500` WER vs. `0.4750` for wav2vec 2.0).
2. **Number Formatting & WER Sensitivity:** On `1001_IEO_ANG_HI` (`"It's eleven o'clock"`), Whisper produced `"It's 11 o'clock."`, yielding `WER = 0.20` despite exact semantic correctness, demonstrating why normalization rules for numerals vs. spelled numbers must be documented explicitly.
3. **Autoregressive Repetition Loops under Distortion & Code-Switching:** Under severe Hindi distortion (`5 dB` SNR or `1.1x` speed on FLEURS sample `1784`) and Hinglish tutorials (`hinglish_train_0`, `hinglish_train_2`), Whisper's sequence-to-sequence decoder entered repetitive token loops, pushing WER above `1.0` (`1.65`–`3.25`). Non-autoregressive CTC decoding (`theainerd/Wav2Vec2-large-xlsr-hindi`) cannot enter infinite token loops, bounding worst-case insertion explosions.
4. **Cross-Script Transliteration in Hinglish:** `agarwalayushi/hinglish` mixes Devanagari Hindi with Latin-script technical English (`nested`, `ifelse`, `operating system`). Whisper (`language="auto"`) consistently predicted Devanagari transliterations (`"अपरेटिंग सिस्टम"`), inflating WER/CER even on intelligible segments (`hinglish_train_1`: `0.7407` WER).

---

## 4. Limitations & Next Steps

- **Sample Size & Compute:** Benchmarks were executed on CPU with small subsets (`3–4` utterances per corpus) for reproducibility without GPU hardware; larger evaluation splits on GPU (`Google Colab T4/A100`) are recommended for statistically significant model ranking.
- **Synthetic vs. Real Noise:** Controlled Gaussian noise isolates SNR sensitivity cleanly, whereas real ambient background noise recordings (`add_background_noise`) should be added for deployment realism.
- **Next Steps:**
  1. Add `compression_ratio_threshold` and `no_repeat_ngram_size` controls for Whisper to suppress decoder repetition loops.
  2. Evaluate Hinglish with phonetic / transliteration-aware scoring alongside raw mixed-script WER.
  3. Fine-tune a CTC or LoRA-adapted Whisper model on a licensed Hinglish + Hindi training subset (`Kathbath` / `IndicVoices`) with GPU compute.
