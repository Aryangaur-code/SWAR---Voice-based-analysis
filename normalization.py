"""Text normalization and transliteration-invariant phonetic normalization for English, Hindi, and Hinglish."""

from __future__ import annotations

import re
import unicodedata

from .config import NormalizationConfig


# Dataset language tags (e.g., <hi-en>), zero-width chars, and punctuation
_TAG_RE = re.compile(r"<(?:hi-en|en-hi|hi|en)>", flags=re.IGNORECASE)
_PUNCTUATION_RE = re.compile(
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~।॥‘’“”–—…]+"
)
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")

# Devanagari -> Romanized phonetic mapping (pure-Python, zero extra dependencies)
_DEV_INDEPENDENT_VOWELS = {
    "अ": "a",
    "आ": "a",
    "इ": "i",
    "ई": "i",
    "उ": "u",
    "ऊ": "u",
    "ऋ": "ri",
    "ए": "e",
    "ऐ": "ai",
    "ओ": "o",
    "औ": "au",
    "ऑ": "o",
    "ऍ": "e",
}

_DEV_MATRAS = {
    "ा": "a",
    "ि": "i",
    "ी": "i",
    "ु": "u",
    "ू": "u",
    "ृ": "ri",
    "े": "e",
    "ै": "ai",
    "ो": "o",
    "ौ": "au",
    "ॉ": "o",
    "ॅ": "e",
}

_DEV_CONSONANTS = {
    "क": "k",
    "ख": "kh",
    "ग": "g",
    "घ": "gh",
    "ङ": "n",
    "च": "ch",
    "छ": "chh",
    "ज": "j",
    "झ": "jh",
    "ञ": "n",
    "ट": "t",
    "ठ": "th",
    "ड": "d",
    "ढ": "dh",
    "ण": "n",
    "त": "t",
    "थ": "th",
    "द": "d",
    "ध": "dh",
    "न": "n",
    "प": "p",
    "फ": "f",
    "ब": "b",
    "भ": "bh",
    "म": "m",
    "य": "y",
    "र": "r",
    "ल": "l",
    "व": "v",
    "श": "sh",
    "ष": "sh",
    "स": "s",
    "ह": "h",
    # Precomposed nukta forms
    "क़": "k",
    "ख़": "kh",
    "ग़": "g",
    "ज़": "z",
    "ड़": "r",
    "ढ़": "rh",
    "फ़": "f",
    "य़": "y",
}

_DEV_NASALS = {"ं": "n", "ँ": "n", "ः": "h"}
_HALANT = "्"
_NUKTA = "़"

_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def normalize_transcript(
    text: str,
    config: NormalizationConfig | None = None,
) -> str:
    """Normalize ASR reference/hypothesis text for fair WER and CER evaluation.

    Rules applied (configurable via NormalizationConfig):
    1. Unicode normalization (NFC by default) so decomposed Devanagari characters
       and nukta/matra sequences match canonical forms.
    2. Strip invisible zero-width characters (ZWSP, ZWNJ, ZWJ, BOM) and dataset
       markup tags such as '<hi-en>'.
    3. Lowercase Latin characters (Devanagari has no case distinction).
    4. Remove standard ASCII punctuation and Devanagari danda ('।', '॥').
    5. Collapse repeated whitespace and strip leading/trailing spaces.
    """
    if text is None:
        return ""

    cfg = config or NormalizationConfig()
    out = str(text)

    if cfg.unicode_form:
        out = unicodedata.normalize(cfg.unicode_form, out)

    out = _ZERO_WIDTH_RE.sub("", out)
    out = _TAG_RE.sub(" ", out)

    if cfg.lowercase:
        out = out.lower()

    if cfg.strip_punctuation:
        out = _PUNCTUATION_RE.sub(" ", out)

    if cfg.collapse_whitespace:
        out = _WHITESPACE_RE.sub(" ", out).strip()

    return out


def romanize_devanagari(text: str) -> str:
    """Transliterate Devanagari characters into an approximate phonetic Roman form.

    Designed for transliteration-invariant Hinglish comparison so English words
    written in Devanagari (e.g. 'अपरेटिंग सिस्टम') map close to Latin forms
    ('operating system').
    """
    if not text:
        return ""

    # Normalize NFC and convert Devanagari digits to ASCII digits
    s = unicodedata.normalize("NFC", text).translate(_DEV_DIGITS)
    out: list[str] = []
    n = len(s)
    i = 0

    while i < n:
        ch = s[i]
        # Handle base consonant + optional nukta as single unit
        if i + 1 < n and s[i + 1] == _NUKTA and (ch + _NUKTA) in _DEV_CONSONANTS:
            cons_key = ch + _NUKTA
            step = 2
        elif ch in _DEV_CONSONANTS:
            cons_key = ch
            step = 1
        else:
            cons_key = ""
            step = 1

        if cons_key:
            out.append(_DEV_CONSONANTS[cons_key])
            nxt_idx = i + step
            nxt = s[nxt_idx] if nxt_idx < n else ""
            if nxt == _HALANT:
                # Suppress inherent vowel 'a'
                i = nxt_idx + 1
                continue
            elif nxt in _DEV_MATRAS:
                out.append(_DEV_MATRAS[nxt])
                i = nxt_idx + 1
                continue
            elif nxt and nxt not in (" ", "\t", "\n") and (
                nxt in _DEV_CONSONANTS or nxt in _DEV_NASALS
            ):
                # Inherent medial schwa (kept lightly; folded below for English loanwords)
                out.append("a")
            i = nxt_idx
            continue

        if ch in _DEV_INDEPENDENT_VOWELS:
            out.append(_DEV_INDEPENDENT_VOWELS[ch])
        elif ch in _DEV_MATRAS:
            out.append(_DEV_MATRAS[ch])
        elif ch in _DEV_NASALS:
            out.append(_DEV_NASALS[ch])
        elif ch in (_HALANT, _NUKTA):
            pass
        else:
            out.append(ch)
        i += 1

    return "".join(out)


def normalize_phonetic_hinglish(
    text: str,
    config: NormalizationConfig | None = None,
) -> str:
    """Produce a script-agnostic phonetic representation for Hinglish/Hindi scoring.

    Steps:
    1. Apply standard `normalize_transcript` (NFC, tag removal, lowercase, punctuation).
    2. Transliterate Devanagari spans into phonetic Roman script.
    3. Fold common English <-> Devanagari transliteration equivalences:
       - 'ph' -> 'f', 'v' -> 'w', 'q' -> 'k', 'z' -> 'j' (optional soft sibilant)
       - Collapse long vowel/consonant digraphs ('ee'->'i', 'oo'->'u', 'aa'->'a')
       - Collapse consecutive identical characters ('ll'->'l', 'tt'->'t')
       - Normalize 'sh' -> 's' only where Devanagari sibilants vary, keeping 'sh' distinct
         except collapsing 'tion' -> 'shan' for English suffix alignment.
    """
    norm = normalize_transcript(text, config)
    if not norm:
        return ""

    rom = romanize_devanagari(norm)

    # Fold common English orthography <-> Hindi phonetic spellings
    rom = rom.replace("tion", "shan")
    rom = rom.replace("ph", "f")
    rom = rom.replace("ck", "k")
    rom = rom.replace("qu", "kw")
    rom = rom.replace("q", "k")
    rom = rom.replace("v", "w")
    rom = rom.replace("ee", "i")
    rom = rom.replace("oo", "u")
    rom = rom.replace("aa", "a")
    # Remove silent trailing 'e' on multi-char Latin words (>3 chars) so 'systeme'/'ifelse' align
    tokens = []
    for tok in rom.split():
        # Collapse consecutive duplicate characters (e.g., 'nestedd' -> 'nested', 'll' -> 'l')
        tok = re.sub(r"(.)\1+", r"\1", tok)
        if len(tok) > 3 and tok.endswith("e"):
            tok = tok[:-1]
        tokens.append(tok)

    return _WHITESPACE_RE.sub(" ", " ".join(tokens)).strip()
