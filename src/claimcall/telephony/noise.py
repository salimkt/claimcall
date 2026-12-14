"""ASR-style noise for text-sim: what a phone-line recogniser does to clean text.

Digit confusions (five/nine...), dropped digits in long strings, teen/ty swaps
(fifteen/fifty), homophones after "press" (two -> to), and dropped words.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

LEVELS = {
    "none": dict(word_drop=0.0, digit_sub=0.0, digit_drop=0.0, teen_ty=0.0, homophone=0.0),
    "low": dict(word_drop=0.02, digit_sub=0.01, digit_drop=0.005, teen_ty=0.10, homophone=0.10),
    "medium": dict(word_drop=0.05, digit_sub=0.03, digit_drop=0.01, teen_ty=0.25, homophone=0.25),
    "high": dict(word_drop=0.09, digit_sub=0.05, digit_drop=0.02, teen_ty=0.40, homophone=0.40),
}
CONFUSE = {"5": "9", "9": "5", "4": "0", "0": "4", "3": "2", "2": "3", "8": "6", "6": "8", "1": "7", "7": "1"}
TEEN_TY = {"thirteen": "thirty", "fourteen": "forty", "fifteen": "fifty", "sixteen": "sixty",
           "seventeen": "seventy", "eighteen": "eighty", "nineteen": "ninety"}
TEEN_TY |= {v: k for k, v in TEEN_TY.items()}
HOMOPHONE = {"2": "to", "4": "for", "8": "ate", "1": "won", "two": "to", "four": "for"}
_TOKEN = re.compile(r"\S+")


@dataclass
class NoiseModel:
    level: str = "none"
    seed: int = 0

    def __post_init__(self):
        self.p = LEVELS[self.level]
        self.rng = random.Random(self.seed * 7919 + 13)

    def apply(self, text: str) -> str:
        if self.level == "none":
            return text
        r, p = self.rng, self.p
        toks = _TOKEN.findall(text)
        out = []
        for i, tok in enumerate(toks):
            core = tok.strip(".,?!")
            lowc = core.lower()
            prev = toks[i - 1].lower().strip(".,") if i else ""
            if prev == "press" and lowc in HOMOPHONE and r.random() < p["homophone"]:
                tok = tok.replace(core, HOMOPHONE[lowc])
            elif lowc in TEEN_TY and r.random() < p["teen_ty"]:
                tok = tok.replace(core, TEEN_TY[lowc])
            elif any(ch.isdigit() for ch in core):
                chars = []
                for ch in tok:
                    if ch.isdigit():
                        if r.random() < p["digit_drop"]:
                            continue
                        if r.random() < p["digit_sub"]:
                            ch = CONFUSE[ch]
                    chars.append(ch)
                tok = "".join(chars)
            elif lowc in {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "oh"}:
                if r.random() < p["digit_sub"]:
                    words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
                    d = "0" if lowc == "oh" else str(words.index(lowc))
                    tok = tok.replace(core, words[int(CONFUSE[d])])
                elif r.random() < p["digit_drop"]:
                    continue
            elif r.random() < p["word_drop"]:
                continue
            out.append(tok)
        return " ".join(out)
