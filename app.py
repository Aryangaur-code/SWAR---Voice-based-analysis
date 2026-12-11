"""Gradio entrypoint for SWAR (CodeSwitch Lab)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure Gradio localhost health-checks bypass system HTTP proxies on Windows
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")

# Allow running `python app.py` directly without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from codeswitch_lab.config import load_config
from codeswitch_lab.ui import build_gradio_app, get_launch_kwargs


def main() -> None:
    cfg = load_config()
    demo = build_gradio_app(cfg)
    demo.launch(**get_launch_kwargs())


if __name__ == "__main__":
    main()
