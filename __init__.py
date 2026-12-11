"""CodeSwitch Lab: Research-oriented ASR experimentation platform for Hindi, English, and Hinglish."""

import os

# Prevent hf-xet CAS reconstruction timeouts on Windows networks without XetHub access
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

__version__ = "0.1.0"
