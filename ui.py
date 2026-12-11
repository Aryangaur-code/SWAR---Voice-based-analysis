"""Minimal editorial Gradio dashboard for SWAR (inspired by Vaani Research)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import gradio as gr
import pandas as pd

from .audio import AudioLoadError, preprocess_audio
from .config import LabConfig, load_config, resolve_device
from .datasets_loader import (
    DATASET_CATALOG,
    get_dataset_catalog_rows,
    list_local_cremad_files,
    load_hf_streaming_subset,
)
from .evaluation import evaluate_asr_result
from .experiments import ExperimentLogger, ExperimentRecord
from .finetune import get_hardware_requirements_summary
from .models.wav2vec2_asr import transcribe_wav2vec2
from .models.whisper_asr import transcribe_whisper
from .robustness import generate_robustness_suite
from .visualization import plot_robustness_curves, plot_waveform_and_spectrograms


SWAR_HEAD = """
<meta name="color-scheme" content="light">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Instrument+Sans:wght@400;500;600&family=Instrument+Serif:ital@0;1&display=swap" rel="stylesheet">
"""

SWAR_JS = """
() => {
  document.documentElement.classList.remove('dark');
  document.body.classList.remove('dark');
}
"""

SWAR_CSS = """
:root, html, body, .dark {
  color-scheme: light !important;
  --bg: #F2F1EB;
  --surface: #E9E8E0;
  --surface-hover: #E2E1D8;
  --white: #FFFFFF;
  --card-dark: #33322D;
  --ink: #181713;
  --ink-2: #71706A;
  --ink-3: #9C9B93;
  --line: #DDDCD3;
  --line-2: #D2D1C7;

  /* Force Gradio 6 light semantic tokens even when OS prefers dark */
  --body-background-fill: #F2F1EB !important;
  --background-fill-primary: #FFFFFF !important;
  --background-fill-secondary: #E9E8E0 !important;
  --block-background-fill: #FFFFFF !important;
  --block-label-background-fill: #EFEEE7 !important;
  --block-label-text-color: #71706A !important;
  --block-title-text-color: #181713 !important;
  --block-border-color: #DDDCD3 !important;
  --border-color-primary: #DDDCD3 !important;
  --border-color-accent: #181713 !important;
  --body-text-color: #181713 !important;
  --body-text-color-subdued: #71706A !important;
  --color-accent: #181713 !important;
  --color-accent-soft: #E9E8E0 !important;
  --input-background-fill: #FBFAF7 !important;
  --input-border-color: #D2D1C7 !important;
  --input-placeholder-color: #9C9B93 !important;
  --panel-background-fill: #FFFFFF !important;
  --table-even-background-fill: #FBFAF7 !important;
  --table-odd-background-fill: #FFFFFF !important;
  --table-border-color: #DDDCD3 !important;
  --checkbox-background-color: #FFFFFF !important;
  --checkbox-background-color-selected: #181713 !important;
  --checkbox-border-color: #D2D1C7 !important;
  --button-secondary-background-fill: #E9E8E0 !important;
  --button-secondary-text-color: #181713 !important;
  --button-secondary-border-color: #D2D1C7 !important;
}

html, body, gradio-app, .gradio-container {
  background-color: #F2F1EB !important;
  color: #181713 !important;
  font-family: 'Instrument Sans', system-ui, -apple-system, sans-serif !important;
}

.gradio-container {
  max-width: 1120px !important;
  margin: 0 auto !important;
  padding: 20px 28px 64px !important;
}

/* Top editorial nav bar */
.swar-nav {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 14px 0 18px;
  border-bottom: 1px solid var(--line);
  margin-bottom: 30px;
}

.swar-brand {
  display: flex;
  align-items: center;
  gap: 11px;
  font-size: 14.5px;
  font-weight: 600;
  letter-spacing: -0.01em;
  color: #181713 !important;
}

.swar-brand span.sub {
  font-weight: 400;
  color: #71706A !important;
}

.swar-orb {
  width: 22px;
  height: 22px;
  border-radius: 50%;
  background: radial-gradient(circle at 30% 30%, #ffd9ee 0%, #f2a3ff 24%, #9c79e6 55%, #5260d4 82%, #262080 100%);
  box-shadow: 0 0 14px rgba(156, 121, 230, 0.35);
  flex-shrink: 0;
}

.swar-status-row {
  display: flex;
  align-items: center;
  gap: 10px;
}

.swar-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 5px 12px;
  border-radius: 999px;
  font-family: 'IBM Plex Mono', ui-monospace, monospace;
  font-size: 11px;
  letter-spacing: 0.04em;
  background: #E9E8E0;
  border: 1px solid #D2D1C7;
  color: #181713 !important;
}

.swar-pill.live {
  background: #E4EFE2;
  border-color: #C9DEC6;
  color: #3E6B48 !important;
}

.swar-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #4CAF6D;
}

/* Minimal Hero */
.swar-hero {
  text-align: center;
  max-width: 780px;
  margin: 0 auto 30px;
}

.swar-eyebrow {
  font-family: 'IBM Plex Mono', ui-monospace, monospace;
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 0.12em;
  color: #71706A !important;
  margin-bottom: 12px;
}

.swar-hero h1 {
  font-family: 'Instrument Serif', Georgia, serif !important;
  font-weight: 400 !important;
  font-size: clamp(2.4rem, 5vw, 3.5rem) !important;
  line-height: 1.04 !important;
  letter-spacing: -0.015em !important;
  color: #181713 !important;
  margin: 0 0 14px !important;
}

.swar-hero p {
  font-size: 15px;
  line-height: 1.6;
  color: #71706A !important;
  max-width: 580px;
  margin: 0 auto;
}

/* Minimal hairline tabs: fit all 8 tabs cleanly at desktop width */
.tabs > .tab-nav, [role="tablist"] {
  border-bottom: 1px solid #DDDCD3 !important;
  gap: 3px !important;
  padding-bottom: 10px !important;
  margin-bottom: 22px !important;
  background: transparent !important;
  flex-wrap: nowrap !important;
}

.tabs > .tab-nav button, [role="tablist"] button {
  background: transparent !important;
  border: 1px solid transparent !important;
  border-radius: 999px !important;
  padding: 5px 10px !important;
  font-size: 12px !important;
  font-weight: 500 !important;
  color: #71706A !important;
  white-space: nowrap !important;
  transition: all 0.15s ease !important;
}

.tabs > .tab-nav button:hover, [role="tablist"] button:hover {
  background: #E9E8E0 !important;
  color: #181713 !important;
}

.tabs > .tab-nav button.selected, [role="tablist"] button[aria-selected="true"] {
  background: #181713 !important;
  color: #F2F1EB !important;
  border-color: #181713 !important;
}

/* Explicit light ink inside markdown & panels */
.swar-panel, .swar-controls, .prose, .md, .markdown-text {
  color: #181713 !important;
}

.swar-panel p, .swar-panel li, .swar-panel strong, .swar-panel h1, .swar-panel h2, .swar-panel h3,
.swar-controls label, .swar-controls span {
  color: #181713 !important;
}

.swar-panel code {
  background: #EFEEE7 !important;
  color: #181713 !important;
  border: 1px solid #DDDCD3 !important;
  border-radius: 6px !important;
  padding: 1px 6px !important;
  font-family: 'IBM Plex Mono', ui-monospace, monospace !important;
  font-size: 12px !important;
}

/* Editorial Cards */
.swar-card-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 18px;
  margin-bottom: 22px;
}

.swar-card {
  background: #FFFFFF;
  border: 1px solid #DDDCD3;
  border-radius: 20px;
  padding: 24px 26px;
  color: #181713;
}

.swar-card.matte {
  background: #E9E8E0 !important;
  border-color: #D2D1C7 !important;
}

.swar-card.charcoal {
  background: #33322D !important;
  border-color: #46453E !important;
  color: #EDECE5 !important;
}

.swar-card h3 {
  font-size: 16px;
  font-weight: 600;
  margin: 0 0 8px;
  letter-spacing: -0.01em;
  color: #181713 !important;
}

.swar-card.charcoal h3 {
  color: #FFFFFF !important;
}

.swar-card p, .swar-card li {
  font-size: 13.5px;
  line-height: 1.6;
  color: #71706A !important;
}

.swar-card.charcoal p, .swar-card.charcoal li {
  color: #C9C8BF !important;
}

.swar-card code {
  background: #EFEEE7;
  color: #181713;
  padding: 1px 5px;
  border-radius: 5px;
  font-family: 'IBM Plex Mono', ui-monospace, monospace;
  font-size: 12px;
}

.swar-card.charcoal code {
  background: #43423C !important;
  color: #F2F1EB !important;
}

.swar-panel {
  background: #FFFFFF !important;
  border: 1px solid #DDDCD3 !important;
  border-radius: 20px !important;
  padding: 22px !important;
  box-shadow: none !important;
}

.swar-controls {
  background: #E9E8E0 !important;
  border: 1px solid #D2D1C7 !important;
  border-radius: 20px !important;
  padding: 20px !important;
}

/* Light inner Gradio widgets */
.block, .form, .wrap, .svelte-1gfkn6j {
  background-color: #FFFFFF;
}

.swar-controls .block {
  background: #FBFAF7 !important;
  border: 1px solid #D2D1C7 !important;
  border-radius: 14px !important;
}

/* Buttons as minimal pills */
button.primary {
  background: #181713 !important;
  color: #F2F1EB !important;
  border: 1px solid #181713 !important;
  border-radius: 999px !important;
  font-weight: 500 !important;
  font-size: 13.5px !important;
  padding: 10px 22px !important;
  box-shadow: none !important;
}

button.primary:hover {
  background: #000000 !important;
}

button.secondary {
  background: #E9E8E0 !important;
  color: #181713 !important;
  border: 1px solid #D2D1C7 !important;
  border-radius: 999px !important;
  font-weight: 500 !important;
  font-size: 13px !important;
  padding: 8px 18px !important;
  box-shadow: none !important;
}

button.secondary:hover {
  background: #E2E1D8 !important;
}

/* Clean flat inputs, radio/checkbox indicators & dataframes */
input, textarea, select {
  background: #FFFFFF !important;
  color: #181713 !important;
  border-radius: 10px !important;
  border-color: #D2D1C7 !important;
  box-shadow: none !important;
  accent-color: #181713 !important;
}

.wrap-inner input {
  padding-right: 28px !important;
}

input[type="radio"], input[type="checkbox"] {
  background-color: #FFFFFF !important;
  border: 1.5px solid #9C9B93 !important;
}

input[type="radio"]:checked, input[type="checkbox"]:checked {
  background-color: #181713 !important;
  border-color: #181713 !important;
}

.dataframe, table, table th, table td {
  background: #FFFFFF !important;
  color: #181713 !important;
  border-color: #DDDCD3 !important;
  font-family: 'Instrument Sans', system-ui, sans-serif !important;
  font-size: 13px !important;
  font-variant-numeric: tabular-nums !important;
}

footer {
  border-top: 1px solid #DDDCD3 !important;
  margin-top: 40px !important;
  padding-top: 18px !important;
  color: #71706A !important;
}

@media (max-width: 768px) {
  .swar-card-grid {
    grid-template-columns: 1fr;
  }
  .gradio-container {
    padding: 14px 16px 40px !important;
  }
}
"""


def get_swar_theme() -> gr.Theme:
    """Return a minimal warm-stone Gradio theme matching Vaani Research."""
    return gr.themes.Base(
        primary_hue=gr.themes.colors.stone,
        neutral_hue=gr.themes.colors.stone,
        font=[gr.themes.GoogleFont("Instrument Sans"), "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"],
    ).set(
        body_background_fill="#F2F1EB",
        body_background_fill_dark="#F2F1EB",
        body_text_color="#181713",
        body_text_color_dark="#181713",
        body_text_color_subdued="#71706A",
        body_text_color_subdued_dark="#71706A",
        block_background_fill="#FFFFFF",
        block_background_fill_dark="#FFFFFF",
        block_border_color="#DDDCD3",
        block_border_color_dark="#DDDCD3",
        block_border_width="1px",
        block_radius="18px",
        block_shadow="none",
        block_label_text_color="#71706A",
        block_label_text_color_dark="#71706A",
        block_title_text_color="#181713",
        block_title_text_color_dark="#181713",
        input_background_fill="#FBFAF7",
        input_background_fill_dark="#FBFAF7",
        input_border_color="#D2D1C7",
        input_border_color_dark="#D2D1C7",
        button_primary_background_fill="#181713",
        button_primary_background_fill_dark="#181713",
        button_primary_text_color="#F2F1EB",
        button_primary_text_color_dark="#F2F1EB",
        button_secondary_background_fill="#E9E8E0",
        button_secondary_background_fill_dark="#E9E8E0",
        button_secondary_text_color="#181713",
        button_secondary_text_color_dark="#181713",
        button_secondary_border_color="#D2D1C7",
        button_secondary_border_color_dark="#D2D1C7",
    )


def get_launch_kwargs() -> Dict[str, Any]:
    """Return Gradio 6 launch arguments for SWAR's minimal Vaani-style UI."""
    return {
        "theme": get_swar_theme(),
        "css": SWAR_CSS,
        "head": SWAR_HEAD,
        "js": SWAR_JS,
    }


def _format_diagnostics_md(diag_dict: Dict[str, Any]) -> str:
    return (
        f"**Signal Diagnostics**\n\n"
        f"- **File:** `{Path(diag_dict['source_path']).name}`\n"
        f"- **Source Format:** `{diag_dict['original_sample_rate']} Hz` · `{diag_dict['original_channels']} ch` → `{diag_dict['target_sample_rate']} Hz` mono\n"
        f"- **Duration:** `{diag_dict['duration_s']:.2f} s` (`{diag_dict['num_samples']}` samples)\n"
        f"- **Level:** Peak `{diag_dict['peak_amplitude']:.4f}` · RMS `{diag_dict['rms_db']:.1f} dBFS`\n"
        f"- **Clipping / Silence:** `{diag_dict['clipped_samples']}` clipped ({'CLIPPED' if diag_dict['is_clipped'] else 'OK'}) · `{diag_dict['non_silent_ratio']:.1%}` active speech\n"
        f"- **Normalization:** `{diag_dict['normalization_applied']}`"
    )


def build_gradio_app(config: Optional[LabConfig] = None) -> gr.Blocks:
    """Create the minimal Vaani-inspired 8-tab Gradio interface for SWAR."""
    cfg = config or load_config()
    logger = ExperimentLogger(cfg.experiments.history_csv, cfg.experiments.history_json)
    local_samples = list_local_cremad_files(limit=25)
    local_choices = [s["audio_path"] for s in local_samples]
    active_device = resolve_device(cfg.device).upper()

    with gr.Blocks(title="SWAR — Speech ML & ASR Research") as demo:
        # Minimal top navbar + editorial hero
        gr.HTML(
            f"""
            <header class="swar-nav">
              <div class="swar-brand">
                <div class="swar-orb"></div>
                <div>SWAR <span class="sub">/ Speech Research</span></div>
              </div>
              <div class="swar-status-row">
                <span class="swar-pill live"><span class="swar-dot"></span>{active_device} READY</span>
                <span class="swar-pill">HI · EN · HINGLISH</span>
              </div>
            </header>

            <section class="swar-hero">
              <div class="swar-eyebrow">Multilingual ASR & Acoustic Robustness Lab</div>
              <h1>Evaluate speech models across Hindi, English &amp; Hinglish.</h1>
              <p>
                A minimal research workbench comparing encoder-decoder (Whisper) and CTC (wav2vec 2.0)
                architectures on real audio, controlled SNR noise, and speed variations.
              </p>
            </section>
            """
        )

        with gr.Tabs():
            # 1. Overview
            with gr.Tab("Overview"):
                gr.HTML(
                    f"""
                    <div class="swar-eyebrow">01 · System Architecture &amp; Fair-Comparison Rules</div>
                    <div class="swar-card-grid">
                      <div class="swar-card charcoal">
                        <div class="swar-eyebrow" style="color:#B5B4AB !important;">Encoder–Decoder Baseline</div>
                        <h3>{cfg.whisper.model_id}</h3>
                        <p>
                          Multilingual Transformer sequence-to-sequence baseline evaluated across
                          English, Hindi (<code>hi</code>), and Hinglish (<code>auto</code>).
                        </p>
                      </div>
                      <div class="swar-card matte">
                        <div class="swar-eyebrow">CTC Comparison Baselines</div>
                        <h3>Fine-Tuned wav2vec 2.0 + CTC</h3>
                        <p>
                          Uses transcription-capable checkpoints (<code>{cfg.wav2vec2.checkpoints.get('en')}</code>
                          &amp; <code>{cfg.wav2vec2.checkpoints.get('hi')}</code>). Raw self-supervised feature
                          extractors like <code>xlsr-53</code> without a CTC head are blocked.
                        </p>
                      </div>
                    </div>
                    <div class="swar-card" style="margin-bottom: 18px;">
                      <div class="swar-eyebrow">Evaluation Hygiene</div>
                      <p style="margin:0;">
                        <strong>Text Normalization:</strong> Unicode <code>{cfg.normalization.unicode_form}</code>,
                        zero-width &amp; <code>&lt;hi-en&gt;</code> tag removal, Latin lowercasing, and ASCII + Devanagari
                        danda (<code>।</code>, <code>॥</code>) cleanup. Quantitative WER/CER strictly requires a ground-truth reference.
                      </p>
                    </div>
                    """
                )
                with gr.Row():
                    overview_refresh = gr.Button("Refresh Recent Runs", variant="secondary")
                overview_table = gr.Dataframe(
                    value=logger.to_dataframe().tail(10)
                    if not logger.to_dataframe().empty
                    else pd.DataFrame(),
                    label="Recent Recorded Experiments",
                    interactive=False,
                )
                overview_refresh.click(
                    fn=lambda: logger.to_dataframe().tail(10),
                    outputs=overview_table,
                )

            # 2. Audio Lab
            with gr.Tab("Audio Lab"):
                gr.HTML('<div class="swar-eyebrow">02 · Signal Preprocessing &amp; Spectral Inspection</div>')
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, elem_classes=["swar-controls"]):
                        lab_audio = gr.Audio(
                            label="Upload Audio (WAV, MP3, FLAC)",
                            type="filepath",
                        )
                        lab_local = gr.Dropdown(
                            choices=local_choices,
                            label="Or select local AudioWAV clip",
                            value=local_choices[0] if local_choices else None,
                        )
                        lab_norm = gr.Radio(
                            choices=["peak", "rms", "none"],
                            value=cfg.audio.normalization,
                            label="Amplitude Normalization",
                        )
                        lab_mono = gr.Checkbox(value=cfg.audio.mono, label="Convert to Mono (16 kHz)")
                        lab_btn = gr.Button("Analyze Signal", variant="primary")
                    with gr.Column(scale=2, elem_classes=["swar-panel"]):
                        lab_diag = gr.Markdown("Upload an audio recording or pick a local sample to inspect.")
                        lab_plot = gr.Plot(show_label=False)

                def run_audio_lab(uploaded_path, local_path, norm_mode, mono_flag):
                    path = uploaded_path or local_path
                    if not path:
                        return "Please upload an audio file or select a local sample.", None
                    try:
                        proc = preprocess_audio(
                            path,
                            target_sample_rate=cfg.audio.target_sample_rate,
                            mono=mono_flag,
                            normalization=norm_mode,
                        )
                        fig = plot_waveform_and_spectrograms(
                            proc.waveform,
                            proc.sample_rate,
                            title=Path(path).name,
                        )
                        return _format_diagnostics_md(proc.diagnostics.to_dict()), fig
                    except AudioLoadError as exc:
                        return f"**Audio Error:** {exc}", None

                lab_btn.click(
                    fn=run_audio_lab,
                    inputs=[lab_audio, lab_local, lab_norm, lab_mono],
                    outputs=[lab_diag, lab_plot],
                )

            # 3. Model Comparison
            with gr.Tab("Models"):
                gr.HTML('<div class="swar-eyebrow">03 · Whisper vs. Fine-Tuned wav2vec 2.0</div>')
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, elem_classes=["swar-controls"]):
                        cmp_audio = gr.Audio(label="Upload Audio", type="filepath")
                        cmp_local = gr.Dropdown(
                            choices=local_choices,
                            label="Or select local AudioWAV clip",
                            value=local_choices[0] if local_choices else None,
                        )
                        cmp_ref = gr.Textbox(
                            label="Reference Transcript (Required for WER/CER)",
                            placeholder="Exact ground-truth transcript...",
                        )
                        cmp_lang = gr.Dropdown(
                            choices=["auto", "en", "hi"],
                            value="en",
                            label="Language Setting",
                        )
                        cmp_whisper_id = gr.Textbox(
                            value=cfg.whisper.model_id,
                            label="Whisper Checkpoint",
                        )
                        cmp_w2v2_id = gr.Textbox(
                            value=cfg.wav2vec2.checkpoints.get("en", "facebook/wav2vec2-base-960h"),
                            label="wav2vec 2.0 CTC Checkpoint",
                        )
                        cmp_antiloop = gr.Checkbox(
                            value=True,
                            label="Enable Anti-Loop Guard + CTC Fallback",
                        )
                        cmp_save = gr.Checkbox(value=True, label="Save to Experiment History")
                        cmp_btn = gr.Button("Run Comparison", variant="primary")
                    with gr.Column(scale=2, elem_classes=["swar-panel"]):
                        cmp_status = gr.Markdown("Ready for inference.")
                        cmp_table = gr.Dataframe(label="Transcripts, WER/PWER & Latency", interactive=False)

                def run_model_comparison(
                    uploaded_path, local_path, ref_text, lang, whisper_id, w2v2_id, anti_loop_flag, save_flag
                ):
                    path = uploaded_path or local_path
                    if not path:
                        return "**Error:** Please provide an audio file.", pd.DataFrame()
                    try:
                        proc = preprocess_audio(
                            path,
                            target_sample_rate=cfg.audio.target_sample_rate,
                            mono=True,
                            normalization=cfg.audio.normalization,
                        )
                    except AudioLoadError as exc:
                        return f"**Audio Error:** {exc}", pd.DataFrame()

                    rows = []
                    records_to_save: List[ExperimentRecord] = []
                    run_id = logger.new_run_id()
                    ts = logger.utc_now_iso()

                    try:
                        w_res = transcribe_whisper(
                            proc.waveform,
                            proc.sample_rate,
                            model_id=whisper_id.strip(),
                            language=lang,
                            device=cfg.device,
                            anti_loop=bool(anti_loop_flag),
                            ctc_fallback_model_id=w2v2_id.strip() if anti_loop_flag else None,
                        )
                        results_list = [w_res]
                    except Exception as exc:
                        return f"**Whisper Error:** {exc}", pd.DataFrame()

                    try:
                        v_res = transcribe_wav2vec2(
                            proc.waveform,
                            proc.sample_rate,
                            model_id=w2v2_id.strip(),
                            language_setting=lang,
                            device=cfg.device,
                        )
                        results_list.append(v_res)
                    except Exception as exc:
                        return f"**wav2vec 2.0 Error:** {exc}", pd.DataFrame()

                    has_ref = bool(ref_text and ref_text.strip())
                    for res in results_list:
                        wer_val = None
                        cer_val = None
                        pwer_val = None
                        pcer_val = None
                        ref_norm = ""
                        hyp_norm = res.transcript
                        subs = dels = ins = None
                        if has_ref:
                            ev = evaluate_asr_result(res, ref_text, cfg.normalization)
                            wer_val = round(ev.wer, 4)
                            cer_val = round(ev.cer, 4)
                            pwer_val = round(ev.phonetic_wer, 4)
                            pcer_val = round(ev.phonetic_cer, 4)
                            ref_norm = ev.reference_normalized
                            hyp_norm = ev.hypothesis_normalized
                            subs = ev.word_substitutions
                            dels = ev.word_deletions
                            ins = ev.word_insertions

                        rows.append(
                            {
                                "Model": res.model_id,
                                "Architecture": res.architecture,
                                "Transcript": res.transcript,
                                "WER": wer_val if wer_val is not None else "N/A (no reference)",
                                "PWER (Phonetic)": pwer_val if pwer_val is not None else "N/A",
                                "CER": cer_val if cer_val is not None else "N/A (no reference)",
                                "Loop / Fallback": (
                                    f"Loop ({res.compression_ratio}x) -> CTC"
                                    if res.fallback_used
                                    else ("Loop" if res.loop_detected else "Clean")
                                ),
                                "Latency (s)": round(res.inference_latency_s, 3),
                                "RTF": round(res.real_time_factor, 3),
                                "Device": res.device,
                            }
                        )
                        records_to_save.append(
                            ExperimentRecord(
                                run_id=run_id,
                                timestamp_utc=ts,
                                sample_id=Path(path).stem,
                                dataset_source="swar_ui",
                                language_setting=lang,
                                condition="clean",
                                is_synthetic_noise=False,
                                condition_params={"normalization": cfg.audio.normalization},
                                model_id=res.model_id,
                                architecture=res.architecture,
                                device=res.device,
                                audio_duration_s=round(res.audio_duration_s, 3),
                                inference_latency_s=round(res.inference_latency_s, 4),
                                real_time_factor=round(res.real_time_factor, 4),
                                reference_transcript=ref_text.strip() if has_ref else "",
                                hypothesis_transcript=res.transcript,
                                reference_normalized=ref_norm,
                                hypothesis_normalized=hyp_norm,
                                wer=wer_val,
                                cer=cer_val,
                                substitutions=subs,
                                deletions=dels,
                                insertions=ins,
                                phonetic_wer=pwer_val,
                                phonetic_cer=pcer_val,
                                loop_detected=res.loop_detected,
                                compression_ratio=res.compression_ratio,
                                fallback_used=res.fallback_used,
                                seed=cfg.random_seed,
                                decoding_config=res.decoding_config,
                            )
                        )

                    if save_flag and records_to_save:
                        logger.append(records_to_save)

                    msg = (
                        f"Evaluated `{Path(path).name}` ({proc.diagnostics.duration_s:.2f} s)."
                        if has_ref
                        else f"Transcribed `{Path(path).name}`. Add a reference transcript to compute WER/PWER."
                    )
                    return msg, pd.DataFrame(rows)

                cmp_btn.click(
                    fn=run_model_comparison,
                    inputs=[
                        cmp_audio,
                        cmp_local,
                        cmp_ref,
                        cmp_lang,
                        cmp_whisper_id,
                        cmp_w2v2_id,
                        cmp_antiloop,
                        cmp_save,
                    ],
                    outputs=[cmp_status, cmp_table],
                )

            # 4. Noise Robustness
            with gr.Tab("Robustness"):
                gr.HTML('<div class="swar-eyebrow">04 · Controlled SNR Noise &amp; Speed Stress Test</div>')
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, elem_classes=["swar-controls"]):
                        rob_audio = gr.Audio(label="Upload Clean Audio", type="filepath")
                        rob_local = gr.Dropdown(
                            choices=local_choices,
                            label="Or select local AudioWAV clip",
                            value=local_choices[0] if local_choices else None,
                        )
                        rob_ref = gr.Textbox(
                            label="Reference Transcript (Required)",
                            placeholder="Ground-truth transcript for WER/CER scoring...",
                        )
                        rob_lang = gr.Dropdown(choices=["en", "hi", "auto"], value="en", label="Language")
                        rob_snrs = gr.CheckboxGroup(
                            choices=[20, 10, 5],
                            value=[20, 10, 5],
                            label="Synthetic Gaussian Noise (dB SNR)",
                        )
                        rob_speeds = gr.CheckboxGroup(
                            choices=[0.9, 1.1],
                            value=[0.9, 1.1],
                            label="Speed Perturbation",
                        )
                        rob_seed = gr.Number(value=42, precision=0, label="Random Seed")
                        rob_btn = gr.Button("Run Robustness Suite", variant="primary")
                    with gr.Column(scale=2, elem_classes=["swar-panel"]):
                        rob_status = gr.Markdown("Synthetic perturbations are explicitly tagged in the results table.")
                        rob_plot = gr.Plot(show_label=False)
                        rob_table = gr.Dataframe(label="Condition Breakdown", interactive=False)

                def run_robustness_tab(
                    uploaded_path, local_path, ref_text, lang, snr_list, speed_list, seed_val
                ):
                    path = uploaded_path or local_path
                    if not path:
                        return "**Error:** Select or upload an audio file.", None, pd.DataFrame()
                    if not ref_text or not ref_text.strip():
                        return (
                            "**Reference Required:** Enter the ground-truth transcript to score WER/CER.",
                            None,
                            pd.DataFrame(),
                        )
                    try:
                        proc = preprocess_audio(path, target_sample_rate=16000, mono=True)
                    except AudioLoadError as exc:
                        return f"**Audio Error:** {exc}", None, pd.DataFrame()

                    suite = generate_robustness_suite(
                        proc.waveform,
                        proc.sample_rate,
                        snr_levels_db=[float(s) for s in (snr_list or [])],
                        speed_factors=[float(f) for f in (speed_list or [])],
                        seed=int(seed_val),
                    )
                    w2v2_id = cfg.wav2vec2.checkpoints.get(
                        "hi" if lang == "hi" else "en", "facebook/wav2vec2-base-960h"
                    )

                    rows = []
                    records: List[ExperimentRecord] = []
                    run_id = logger.new_run_id()
                    ts = logger.utc_now_iso()

                    for item in suite:
                        w_res = transcribe_whisper(
                            item.waveform,
                            item.sample_rate,
                            model_id=cfg.whisper.model_id,
                            language=lang,
                            device=cfg.device,
                            anti_loop=True,
                            ctc_fallback_model_id=w2v2_id,
                        )
                        v_res = transcribe_wav2vec2(
                            item.waveform,
                            item.sample_rate,
                            model_id=w2v2_id,
                            language_setting=lang,
                            device=cfg.device,
                        )
                        for res in (w_res, v_res):
                            ev = evaluate_asr_result(res, ref_text, cfg.normalization)
                            rows.append(
                                {
                                    "condition": item.condition,
                                    "synthetic_test": item.is_synthetic,
                                    "model_id": res.model_id,
                                    "wer": round(ev.wer, 4),
                                    "pwer": round(ev.phonetic_wer, 4),
                                    "cer": round(ev.cer, 4),
                                    "fallback": res.fallback_used,
                                    "latency_s": round(res.inference_latency_s, 3),
                                    "transcript": res.transcript,
                                }
                            )
                            records.append(
                                ExperimentRecord(
                                    run_id=run_id,
                                    timestamp_utc=ts,
                                    sample_id=Path(path).stem,
                                    dataset_source="swar_robustness",
                                    language_setting=lang,
                                    condition=item.condition,
                                    is_synthetic_noise=item.is_synthetic,
                                    condition_params=item.parameters,
                                    model_id=res.model_id,
                                    architecture=res.architecture,
                                    device=res.device,
                                    audio_duration_s=round(res.audio_duration_s, 3),
                                    inference_latency_s=round(res.inference_latency_s, 4),
                                    real_time_factor=round(res.real_time_factor, 4),
                                    reference_transcript=ref_text.strip(),
                                    hypothesis_transcript=res.transcript,
                                    reference_normalized=ev.reference_normalized,
                                    hypothesis_normalized=ev.hypothesis_normalized,
                                    wer=round(ev.wer, 4),
                                    cer=round(ev.cer, 4),
                                    substitutions=ev.word_substitutions,
                                    deletions=ev.word_deletions,
                                    insertions=ev.word_insertions,
                                    phonetic_wer=round(ev.phonetic_wer, 4),
                                    phonetic_cer=round(ev.phonetic_cer, 4),
                                    loop_detected=res.loop_detected,
                                    compression_ratio=res.compression_ratio,
                                    fallback_used=res.fallback_used,
                                    seed=int(seed_val),
                                    decoding_config=res.decoding_config,
                                )
                            )

                    df = pd.DataFrame(rows)
                    logger.append(records)
                    fig = plot_robustness_curves(df)
                    return (
                        f"Completed `{len(suite)}` acoustic conditions (`seed={int(seed_val)}`).",
                        fig,
                        df,
                    )

                rob_btn.click(
                    fn=run_robustness_tab,
                    inputs=[
                        rob_audio,
                        rob_local,
                        rob_ref,
                        rob_lang,
                        rob_snrs,
                        rob_speeds,
                        rob_seed,
                    ],
                    outputs=[rob_status, rob_plot, rob_table],
                )

            # 5. Dataset Explorer
            with gr.Tab("Datasets"):
                gr.HTML(
                    """
                    <div class="swar-eyebrow">05 · Dataset Catalog &amp; Streaming Subset Preview</div>
                    <p style="color:#71706A;font-size:14px;margin-bottom:16px;">
                      Large corpora are never downloaded automatically. Review upstream dataset cards and licences before use.
                    </p>
                    """
                )
                gr.Dataframe(
                    value=pd.DataFrame(get_dataset_catalog_rows()),
                    label="Dataset Governance & Sources",
                    interactive=False,
                )
                with gr.Row():
                    ds_key = gr.Dropdown(
                        choices=[k for k, v in DATASET_CATALOG.items() if v.hf_id],
                        value="fleurs_hi",
                        label="Dataset",
                    )
                    ds_split = gr.Dropdown(choices=["test", "validation", "train"], value="test", label="Split")
                    ds_limit = gr.Slider(minimum=1, maximum=10, value=3, step=1, label="Samples")
                    ds_btn = gr.Button("Stream Subset", variant="primary")
                ds_status = gr.Markdown("")
                ds_preview = gr.Dataframe(label="Streamed Samples", interactive=False)

                def preview_hf_subset(key, split, limit):
                    try:
                        samples = load_hf_streaming_subset(key, split=split, limit=int(limit))
                        rows = [
                            {
                                "sample_id": s.sample_id,
                                "speaker_id": s.speaker_id,
                                "language": s.language,
                                "sample_rate": s.sample_rate,
                                "duration_s": round(len(s.audio_array) / s.sample_rate, 2)
                                if s.audio_array is not None
                                else 0.0,
                                "transcript": s.transcript,
                            }
                            for s in samples
                        ]
                        return f"Streamed `{len(rows)}` samples from `{key}` (`{split}`).", pd.DataFrame(rows)
                    except Exception as exc:
                        return f"**Dataset Stream Error:** {exc}", pd.DataFrame()

                ds_btn.click(
                    fn=preview_hf_subset,
                    inputs=[ds_key, ds_split, ds_limit],
                    outputs=[ds_status, ds_preview],
                )

            # 6. Fine-Tuning
            with gr.Tab("Fine-Tuning"):
                hw = get_hardware_requirements_summary()
                gr.HTML(
                    f"""
                    <div class="swar-eyebrow">06 · Optional CTC Adaptation</div>
                    <div class="swar-card-grid">
                      <div class="swar-card">
                        <h3>Training Objective &amp; Safeguards</h3>
                        <p>
                          Adapts CTC checkpoints with <strong>AdamW</strong>, linear warmup scheduling,
                          validation loss tracking, early stopping, and strict speaker-disjoint split checks
                          (<code>validate_splits</code>).
                        </p>
                      </div>
                      <div class="swar-card matte">
                        <h3>Compute &amp; Memory Profile</h3>
                        <p>
                          <strong>CUDA Available:</strong> <code>{hw['cuda_available']}</code> ({hw['detected_gpu']})<br/>
                          <strong>wav2vec 2.0 Base:</strong> {hw['recommended_gpu_vram_wav2vec2_base']}<br/>
                          <strong>XLS-R / Whisper-small:</strong> {hw['recommended_gpu_vram_xlsr_or_whisper_small']}
                        </p>
                      </div>
                    </div>
                    <div class="swar-card">
                      <p style="margin:0;">
                        To prevent unintended compute runs, fine-tuning is launched explicitly from CLI:
                        <code>python scripts/run_finetune.py --epochs 2</code>
                      </p>
                    </div>
                    """
                )

            # 7. Experiment History
            with gr.Tab("History"):
                gr.HTML('<div class="swar-eyebrow">07 · Reproducible Run Logs &amp; Export</div>')
                hist_refresh = gr.Button("Reload CSV / JSON History", variant="secondary")
                hist_table = gr.Dataframe(
                    value=logger.to_dataframe(),
                    label="Recorded Runs (experiments_output/experiment_history.csv)",
                    interactive=False,
                )
                with gr.Row():
                    csv_file = gr.File(
                        value=str(logger.csv_path) if logger.csv_path.exists() else None,
                        label="Export CSV",
                    )
                    json_file = gr.File(
                        value=str(logger.json_path) if logger.json_path.exists() else None,
                        label="Export JSON",
                    )

                def reload_history():
                    df = logger.to_dataframe()
                    csv_v = str(logger.csv_path) if logger.csv_path.exists() else None
                    json_v = str(logger.json_path) if logger.json_path.exists() else None
                    return df, csv_v, json_v

                hist_refresh.click(
                    fn=reload_history,
                    outputs=[hist_table, csv_file, json_file],
                )

            # 8. Research Report
            with gr.Tab("Report"):
                gr.HTML('<div class="swar-eyebrow">08 · Findings, Methodology &amp; Limitations</div>')
                report_path = Path("REPORT.md")
                initial_report = (
                    report_path.read_text(encoding="utf-8")
                    if report_path.exists()
                    else "Run `scripts/run_benchmark.py` to generate real benchmark results and `REPORT.md`."
                )
                with gr.Column(elem_classes=["swar-panel"]):
                    report_md = gr.Markdown(initial_report)
                report_refresh = gr.Button("Reload Research Report", variant="secondary")
                report_refresh.click(
                    fn=lambda: report_path.read_text(encoding="utf-8")
                    if report_path.exists()
                    else "No REPORT.md found yet.",
                    outputs=report_md,
                )

    return demo
