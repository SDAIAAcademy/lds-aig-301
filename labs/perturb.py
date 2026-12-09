"""The perturbation script of the LDS-AIG-301 labs: text variants a customer really writes.

Each function takes one message and returns a variant. Arabic: hamza forms, taa marbuta written as
haa, alef maqsura written as yaa, tatweel and diacritics, Gulf dialect words, Arabizi. English:
letter swaps and code switching. Deterministic: the same message gives the same variant.
"""

from __future__ import annotations

import random

from prepare_data import ARABIZI, GULF_SUBS

DIACRITICS = "َُِّْ"


def _rng(text: str, salt: str) -> random.Random:
    return random.Random(f"{salt}|{text}")


def hamza_variants(text: str) -> str:
    """أ and إ and آ written as a bare alef, as many people type."""
    return text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")


def taa_marbuta(text: str) -> str:
    """ة written as ه at the end of words."""
    return " ".join(w[:-1] + "ه" if w.endswith("ة") else w for w in text.split(" "))


def alef_maqsura(text: str) -> str:
    """ى written as ي, and final ي written as ى."""
    out = []
    for w in text.split(" "):
        if w.endswith("ى"):
            w = w[:-1] + "ي"
        elif w.endswith("ي"):
            w = w[:-1] + "ى"
        out.append(w)
    return " ".join(out)


def tatweel_diacritics(text: str) -> str:
    """Stretched letters and a few short vowels added."""
    r = _rng(text, "tashkeel")
    out = []
    for ch in text:
        out.append(ch)
        if "ء" <= ch <= "ي" and r.random() < 0.17:
            out.append("ـ" if r.random() < 0.5 else DIACRITICS[r.randrange(len(DIACRITICS))])
    return "".join(out)


def gulf_dialect(text: str) -> str:
    """Modern Standard Arabic phrases replaced by common Gulf forms."""
    for msa, gulf in GULF_SUBS:
        text = text.replace(msa, gulf)
    return text


def arabizi(text: str) -> str:
    """Arabic written in Latin letters and digits (3 for ع, 7 for ح)."""
    return "".join(ARABIZI.get(ch, ch) for ch in gulf_dialect(text))


def english_typos(text: str) -> str:
    """Two neighbouring letters swapped in about one word in four."""
    r = _rng(text, "typo")
    words = text.split(" ")
    for i, w in enumerate(words):
        if len(w) > 3 and w.isascii() and r.random() < 0.25:
            j = r.randrange(len(w) - 1)
            words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(words)


def code_switch(text: str) -> str:
    """Arabic sentence with English product words, as in many chats."""
    swaps = {"التمويل الشخصي": "personal loan", "تمويل السيارة": "car loan", "كشف حساب": "statement",
             "رمز التحقق": "OTP", "القسط": "installment", "الأقساط": "installments"}
    for ar, en in swaps.items():
        text = text.replace(ar, en)
    return text


ARABIC_CONDITIONS = {"hamza": hamza_variants, "taa_marbuta": taa_marbuta, "alef_maqsura": alef_maqsura,
                     "tatweel_diacritics": tatweel_diacritics, "gulf_dialect": gulf_dialect, "arabizi": arabizi,
                     "code_switch": code_switch}
ENGLISH_CONDITIONS = {"english_typos": english_typos}
