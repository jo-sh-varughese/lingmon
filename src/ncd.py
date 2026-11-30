"""Noisy-Channel Deromanization (NCD).

Casual romanized Malayalam / Tamil / Hindi -> native script, without any romanized training data.

Stage 1 (this file):
  - Lattice: every ambiguous Latin unit expands to all native readings it can stand for
    (t: ട/ത/റ, n: ന/ണ, l: ല/ള, a: short/long, consonant clusters: virama / chillu / anusvara ...).
  - Prior: character 4-gram model + word lexicon, both from Wikipedia (independent of test data).
  - Beam search over the lattice; best word = argmax prior.
  - Frequency-based language ID: a Latin token is English if its English Zipf frequency beats the
    Zipf frequency of its best native reading (replaces hand-written function-word lists).
Stage 2 (ncd_abs.py): analysis-by-synthesis reranking of candidate translations.
"""
import json, math, re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from wordfreq import zipf_frequency

ROOT = Path(__file__).resolve().parents[1]
LEX = ROOT / "data" / "lex"
BASE = {"hi": 0x0900, "ta": 0x0B80, "ml": 0x0D00}
VIR = 0x4D

# consonant options: latin unit -> list of consonant offsets (most to least common reading)
CONS = {
    "ml": {"k": [0x15], "kh": [0x16], "g": [0x17], "gh": [0x18], "ng": [0x19], "ch": [0x1A, 0x1B], "chh": [0x1B, 0x1A],
           "c": [0x1A], "j": [0x1C], "jh": [0x1D], "nj": [0x1E], "t": [0x1F, 0x24, 0x31], "th": [0x24, 0x25, 0x1F], "thh": [0x25, 0x24],
           "d": [0x26, 0x21], "dh": [0x27, 0x22], "n": [0x28, 0x23], "p": [0x2A], "ph": [0x2B], "f": [0x2B],
           "b": [0x2C], "bh": [0x2D], "m": [0x2E], "y": [0x2F], "r": [0x30, 0x31], "l": [0x32, 0x33], "zh": [0x34],
           "v": [0x35], "w": [0x35], "sh": [0x36, 0x37], "s": [0x38, 0x36], "h": [0x39], "z": [0x38], "x": [0x15],
           "q": [0x15]},
    "ta": {"k": [0x15], "g": [0x15], "kh": [0x15], "gh": [0x15], "ng": [0x19], "ch": [0x1A], "c": [0x1A], "s": [0x1A, 0x38],
           "j": [0x1C, 0x1A], "nj": [0x1E], "t": [0x1F, 0x24, 0x31], "d": [0x1F, 0x24], "th": [0x24, 0x1F], "dh": [0x24],
           "n": [0x29, 0x28, 0x23], "p": [0x2A], "b": [0x2A], "f": [0x2A], "ph": [0x2A], "bh": [0x2A], "m": [0x2E],
           "y": [0x2F], "r": [0x30, 0x31], "l": [0x32, 0x33], "zh": [0x34], "v": [0x35], "w": [0x35], "sh": [0x37, 0x36],
           "h": [0x39], "z": [0x1C]},
    "hi": {"k": [0x15], "kh": [0x16], "g": [0x17], "gh": [0x18], "ch": [0x1A], "chh": [0x1B], "c": [0x1A], "j": [0x1C],
           "jh": [0x1D], "t": [0x24, 0x1F], "th": [0x25, 0x20], "thh": [0x25], "d": [0x26, 0x21], "dh": [0x27, 0x22], "n": [0x28, 0x23],
           "p": [0x2A], "ph": [0x2B], "f": [0x2B], "b": [0x2C], "bh": [0x2D], "m": [0x2E], "y": [0x2F], "r": [0x30, "ड़"],
           "l": [0x32], "v": [0x35], "w": [0x35], "sh": [0x36, 0x37], "s": [0x38], "h": [0x39], "z": [0x1C], "q": [0x15],
           "x": [0x15]},
}
# vowel options: latin -> list of (independent offset, sign offset or None for inherent a)
V = {"a": [(0x05, None), (0x06, 0x3E)], "aa": [(0x06, 0x3E)], "i": [(0x07, 0x3F), (0x08, 0x40)], "ee": [(0x08, 0x40), (0x0F, 0x47)],
     "ii": [(0x08, 0x40)], "u": [(0x09, 0x41), (0x0A, 0x42)], "oo": [(0x0A, 0x42), (0x13, 0x4B)], "e": [(0x0E, 0x46), (0x0F, 0x47)],
     "ae": [(0x0F, 0x47)], "ai": [(0x10, 0x48)], "o": [(0x12, 0x4A), (0x13, 0x4B)], "oa": [(0x13, 0x4B)], "au": [(0x14, 0x4C)],
     "ou": [(0x14, 0x4C)], "ei": [(0x10, 0x48)]}
V_HI = {0x0E: 0x0F, 0x46: 0x47, 0x12: 0x13, 0x4A: 0x4B}
# chillu letter -> equivalent consonant+virama (old orthography), for lexicon lookup only
CHILLU_EQ = {"ൻ": "ന്", "ർ": "ര്", "ൽ": "ല്", "ൾ": "ള്", "ൺ": "ണ്"}
CHILLU = {0x28: "ൻ", 0x30: "ർ", 0x31: "ർ", 0x32: "ൽ", 0x33: "ൾ", 0x23: "ൺ", 0x15: "ൿ"}


def _units(lw, lang):
    """Greedy longest-match segmentation into ('C', latin, doubled) / ('V', latin) / ('O', char)."""
    cons = sorted(CONS[lang], key=len, reverse=True)
    vows = sorted(V, key=len, reverse=True)
    out, i = [], 0
    while i < len(lw):
        v = next((u for u in vows if lw.startswith(u, i)), None)
        if v:
            out.append(("V", v)); i += len(v); continue
        c = next((u for u in cons if lw.startswith(u, i)), None)
        if c:
            doubled = lw.startswith(c, i + len(c)) and len(c) == 1
            out.append(("C", c, doubled)); i += len(c) * (2 if doubled else 1); continue
        out.append(("O", lw[i])); i += 1
    return out


def _expand(units, lang):
    """Yield, per unit, a list of (native_fragment, is_consonant_open) choices given context."""
    b = BASE[lang]
    ch = lambda o: chr(b + o)
    steps = []
    for k, u in enumerate(units):
        nxt = units[k + 1] if k + 1 < len(units) else None
        last = nxt is None
        if u[0] == "C":
            opts = []
            for o in CONS[lang][u[1]]:
                c0 = o if isinstance(o, str) else ch(o)
                base = c0 + ch(VIR) + c0 if u[2] else c0
                if nxt is not None and nxt[0] == "V":
                    opts.append(base)  # vowel sign follows
                elif last:
                    if lang == "ml" and o in CHILLU and not u[2]:
                        opts.append(CHILLU[o])
                    if lang == "ml" and o == 0x2E:
                        opts.append(ch(0x02))  # final m -> anusvara
                    if lang == "hi":
                        opts.append(base)  # schwa-deleted final consonant
                        if o in (0x28, 0x2E):
                            opts.append(ch(0x02))
                    else:
                        opts.append(base + ch(VIR))
                else:  # consonant cluster
                    if lang == "hi":
                        opts.append(base)  # inherent schwa deleted in speech
                        opts.append(base + ch(VIR))
                        if o in (0x28, 0x2E):
                            opts.append(ch(0x02))
                    else:
                        opts.append(base + ch(VIR))
                        if lang == "ml" and o in (0x30, 0x31, 0x32, 0x33, 0x28, 0x23) and not u[2]:
                            opts.append(CHILLU[o])
                        if lang == "ml" and o in (0x28, 0x2E):
                            opts.append(ch(0x02))
            steps.append(("C", list(dict.fromkeys(opts))))
        elif u[0] == "V":
            prev = units[k - 1] if k else None
            after_c = prev is not None and prev[0] == "C"
            opts = []
            for ind, sign in V[u[1]]:
                if lang == "hi":
                    ind, sign = V_HI.get(ind, ind), V_HI.get(sign, sign) if sign else sign
                if after_c:
                    opts.append("" if sign is None else ch(sign))
                else:
                    opts.append(ch(ind))
            if lang == "ml" and last and after_c and u[1] == "u":
                opts.append(ch(VIR))  # samvruthokaram: final -u written with virama
            steps.append(("V", list(dict.fromkeys(opts))))
        else:
            steps.append(("O", [u[1]]))
    return steps


class Prior:
    """Char 4-gram (stupid backoff) + lexicon, from Wikipedia counts."""

    def __init__(self, lang, order=4):
        self.lex = json.load(open(LEX / f"{lang}.json", encoding="utf-8"))
        self.total = sum(self.lex.values())
        self.order = order
        self.ng = defaultdict(int)
        for w, c in self.lex.items():
            wt = 1 + math.log(c)
            s = "^" * (order - 1) + w + "$"
            for n in range(1, order + 1):
                for i in range(len(s) - n + 1):
                    self.ng[s[i:i + n]] += wt
        self.uni_total = sum(v for k, v in self.ng.items() if len(k) == 1)

    @lru_cache(maxsize=200_000)
    def char_lp(self, ctx, c):
        for n in range(self.order - 1, -1, -1):
            h = ctx[-n:] if n else ""
            num = self.ng.get(h + c, 0)
            den = self.ng.get(h, 0) if n else self.uni_total
            if num > 0 and den > 0:
                return math.log(num / den) + (self.order - 1 - n) * math.log(0.4)
        return math.log(1e-7)

    def score_prefix(self, s):
        p = "^" * (self.order - 1) + s
        return sum(self.char_lp(p[max(0, i - self.order + 1):i], p[i]) for i in range(self.order - 1, len(p)))

    def count(self, w):
        c = self.lex.get(w, 0)
        if not c:
            alt = w
            for chillu, cv in CHILLU_EQ.items():
                alt = alt.replace(cv, chillu)
            c = self.lex.get(alt, 0)
        return c

    def score_word(self, w):
        lm = self.score_prefix(w) + self.char_lp(("^" * 3 + w)[-3:], "$")
        c = self.count(w)
        return lm + (2.0 * math.log(c) + 5.0 if c else 0.0)

    def zipf(self, w):
        c = self.count(w)
        return math.log10(c / self.total * 1e9) if c else 0.0


_priors = {}


def prior(lang):
    if lang not in _priors:
        _priors[lang] = Prior(lang)
    return _priors[lang]


@lru_cache(maxsize=100_000)
def candidates(word, lang, beam=48, k=3):
    P = prior(lang)
    steps = _expand(_units(word.lower(), lang), lang)
    hyps = [("", 0.0)]
    for _, opts in steps:
        new = []
        for s, _ in hyps:
            for o in opts:
                t = s + o
                new.append((t, P.score_prefix(t)))
        new.sort(key=lambda x: -x[1])
        hyps = new[:beam]
    scored = sorted({h for h, _ in hyps}, key=lambda h: -P.score_word(h))
    return [(h, P.score_word(h)) for h in scored[:k]]


def is_english(tok, lang, margin=0.0):
    if not tok.isascii() or not any(c.isalpha() for c in tok):
        return True
    if tok.isupper() and len(tok) > 1:
        return True
    ze = zipf_frequency(tok.lower(), "en")
    if ze == 0:
        return False
    best = candidates(tok, lang, k=1)
    zn = prior(lang).zipf(best[0][0]) if best else 0.0
    return ze > zn + margin


TOKEN = re.compile(r"[A-Za-z]+|[^A-Za-z]+")


def deromanize_ncd(text, lang, nbest=1):
    """Returns the best native rendering (nbest=1) or a list of per-word candidate lists."""
    toks = TOKEN.findall(text)
    if nbest == 1:
        return "".join(candidates(t, lang, k=1)[0][0] if t[0].isalpha() and not is_english(t, lang) else t
                       for t in toks)
    return [[c for c, _ in candidates(t, lang, k=nbest)] if t[0].isalpha() and not is_english(t, lang) else [t]
            for t in toks]


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    for s, L in [("njaan roott akkauntil ente svantham SSH kee cherkkum. njaan athu upayokthaavinu parayukayilla.", "ml"),
                 ("naan en sondha SSH visaiyaich serppen. payanarukku solla maatten.", "ta"),
                 ("main apnee SSH kunjee joroongaa. main upyogkartaa ko naheen bataaoongaa.", "hi")]:
        print(L, deromanize_ncd(s, L))
