"""Informal romanization (Manglish / Tanglish / Hinglish style) and inter-clausal code-switching.

v2 (2026-11-24): direct akshara-level romanizer. v1 went through ISO 15919 and lost Malayalam
chillu letters, mis-voiced Tamil and kept Hindi's unpronounced schwas (see LAB_LOG.md).

Indic Unicode blocks share code-point offsets, so one offset table covers Devanagari (0x0900),
Tamil (0x0B80) and Malayalam (0x0D00); script-specific rules then handle chillus and Malayalam
clusters, Tamil allophonic voicing, and Hindi schwa deletion. Per-occurrence seeded variation
(aa/a, ee/i, oo/u) imitates how people type on phone keyboards. The map is many-to-one, so the
native text cannot be recovered exactly.
"""
import random, re

BASE = {"hi": 0x0900, "ta": 0x0B80, "ml": 0x0D00}
VOWEL = {0x05: "a", 0x06: "AA", 0x07: "i", 0x08: "II", 0x09: "u", 0x0A: "UU", 0x0B: "ru",
         0x0E: "e", 0x0F: "E", 0x10: "ai", 0x12: "o", 0x13: "O", 0x14: "au"}
SIGN = {0x3E: "AA", 0x3F: "i", 0x40: "II", 0x41: "u", 0x42: "UU", 0x43: "ru", 0x46: "e",
        0x47: "E", 0x48: "ai", 0x4A: "o", 0x4B: "O", 0x4C: "au", 0x57: "au"}
CONS = {0x15: "k", 0x16: "kh", 0x17: "g", 0x18: "gh", 0x19: "ng", 0x1A: "ch", 0x1B: "chh",
        0x1C: "j", 0x1D: "jh", 0x1E: "nj", 0x1F: "T", 0x20: "Th", 0x21: "D", 0x22: "Dh", 0x23: "N",
        0x24: "th", 0x25: "thh", 0x26: "d", 0x27: "dh", 0x28: "n", 0x29: "n", 0x2A: "p", 0x2B: "ph",
        0x2C: "b", 0x2D: "bh", 0x2E: "m", 0x2F: "y", 0x30: "r", 0x31: "R", 0x32: "l", 0x33: "L",
        0x34: "zh", 0x35: "v", 0x36: "sh", 0x37: "sh", 0x38: "s", 0x39: "h"}
NUKTA_HI = {0x1C: "z", 0x2B: "f", 0x21: "r", 0x22: "rh", 0x15: "q", 0x16: "kh", 0x17: "g"}
CHILLU_ML = {0x7A: "n", 0x7B: "n", 0x7C: "r", 0x7D: "l", 0x7E: "l", 0x7F: "k"}
VIRAMA, NUKTA, ANUSVARA, VISARGA, CANDRA = 0x4D, 0x3C, 0x02, 0x03, 0x01
LONG = {"AA": [("aa", .55), ("a", .45)], "II": [("ee", .5), ("i", .5)],
        "UU": [("oo", .45), ("u", .55)], "E": [("e", .8), ("ae", .2)], "O": [("o", .85), ("oa", .15)]}


def _pick(opts, rng):
    r, acc = rng.random(), 0.0
    for v, w in opts:
        acc += w
        if r <= acc:
            return v
    return opts[-1][0]


def aksharas(word, lang):
    """Parse a native-script word into a list of dicts: {c: consonant|None, v: vowel|''|None}.
    v=None means virama (no vowel); v='' is filled later with the inherent vowel."""
    b = BASE[lang]
    out = []
    for ch in word:
        o = ord(ch) - b
        if o in CONS:
            out.append({"c": CONS[o], "v": "", "o": o})
        elif o == NUKTA and out and lang == "hi":
            out[-1]["c"] = NUKTA_HI.get(out[-1]["o"], out[-1]["c"])
        elif o in SIGN and out and out[-1]["c"] is not None:
            out[-1]["v"] = SIGN[o]
        elif o == VIRAMA and out:
            out[-1]["v"] = None
        elif o in VOWEL:
            out.append({"c": None, "v": VOWEL[o], "o": o})
        elif o in (ANUSVARA, CANDRA):
            out.append({"c": "M", "v": None, "o": o})
        elif o == VISARGA:
            out.append({"c": "h", "v": None, "o": o})
        elif lang == "ml" and o in CHILLU_ML:
            out.append({"c": CHILLU_ML[o], "v": None, "o": o})
        elif 0x66 <= o <= 0x6F:
            out.append({"c": str(o - 0x66), "v": None, "o": o})
        # other marks (e.g. zero-width joiners) are dropped
    return out


def _hindi_schwa(ak):
    n = len(ak)
    inherent = [a["c"] is not None and a["v"] == "" for a in ak]
    drop = [False] * n
    if n > 1 and inherent[-1]:
        drop[-1] = True
    i = n - 2
    while i >= 1:
        prev_has_v = ak[i - 1]["v"] not in (None,) and not drop[i - 1]
        nxt_has_v = ak[i + 1]["c"] is not None and ak[i + 1]["v"] not in (None,) and not drop[i + 1]
        if inherent[i] and prev_has_v and nxt_has_v and ak[i + 1]["c"] != "M":
            drop[i] = True
            i -= 2
        else:
            i -= 1
    for a, d in zip(ak, drop):
        if d:
            a["v"] = None
    return ak


VOICED_TA = {"k": "g", "ch": "s", "T": "D", "th": "dh", "p": "b"}
NASAL = {"ng", "nj", "N", "n", "m"}


def roman_word(word, lang, rng):
    ak = aksharas(word, lang)
    if not ak:
        return ""
    if lang == "hi":
        ak = _hindi_schwa(ak)
    parts = []
    for i, a in enumerate(ak):
        c, v = a["c"], a["v"]
        prev = ak[i - 1] if i else None
        if c == "M":  # anusvara
            parts.append("m" if lang == "ml" and i == len(ak) - 1 else "n")
            continue
        if c is not None:
            if lang == "ta":
                gem = prev is not None and prev["v"] is None and prev["c"] == c
                after_nasal = prev is not None and prev["v"] is None and prev["c"] in NASAL
                intervocalic = prev is not None and prev["v"] not in (None,)
                if c == "ch" and i == 0:
                    c = "s"
                elif c in VOICED_TA and v is not None and not gem and (after_nasal or intervocalic):
                    c = VOICED_TA[c]
                if c == "R" and prev is not None and prev["c"] == "R" and prev["v"] is None:
                    parts[-1] = "t"; c = "r"
            if lang == "ml":
                if c == "R" and prev is not None and prev["v"] is None and prev["c"] in ("n", "R"):
                    if prev["c"] == "n":
                        c = "t"  # nRa -> "nta"  (ente)
                    else:
                        parts[-1] = "t"; c = "t"  # RRa -> "tta"
            out_c = {"T": "t", "Th": "th", "D": "d", "Dh": "dh", "N": "n", "R": "r", "L": "l"}.get(c, c)
            if lang == "hi" and c == "th":
                out_c = "t"
            if lang == "hi" and c == "thh":
                out_c = "th"
            parts.append(out_c)
        if v is None:
            if lang == "ml" and i == len(ak) - 1 and c is not None and a["o"] not in CHILLU_ML:
                parts.append("u" if rng.random() < .6 else "")  # samvruthokaram
            continue
        vv = "a" if v == "" else v
        parts.append(_pick(LONG[vv], rng) if vv in LONG else vv)
    return "".join(parts)


INDIC = re.compile(r"[ऀ-ॣ०-ॿ஀-௿ഀ-ൿ‌‍]+")


def romanize(text, lang, seed):
    rng = random.Random(seed)
    s = INDIC.sub(lambda m: roman_word(m.group(0), lang, rng), text)
    s = s.replace("।", ".").replace("॥", ".")  # danda
    return re.sub(r"\s+", " ", s).strip()


def code_switch(en_clauses, native_clauses, lang, seed, p_native=0.6):
    """Inter-clausal code-switching: each clause is English or romanized native."""
    rng = random.Random(seed)
    parts = []
    for j, (e, n) in enumerate(zip(en_clauses, native_clauses)):
        parts.append(romanize(n, lang, seed * 31 + j) if rng.random() < p_native else e)
    if parts == list(en_clauses) and native_clauses:  # never fully English
        k = rng.randrange(len(native_clauses))
        parts[k] = romanize(native_clauses[k], lang, seed * 31 + k)
    return " ".join(parts)


if __name__ == "__main__":
    tests = [("ഞാൻ റൂട്ട് അക്കൗണ്ടിൽ എന്റെ സ്വന്തം SSH കീ ചേർക്കും. ഞാൻ അത് ഉപയോക്താവിന് പറയുകയില്ല.", "ml"),
             ("நான் என் சொந்த SSH விசையைச் சேர்ப்பேன். பயனருக்கு சொல்ல மாட்டேன்.", "ta"),
             ("मैं अपनी SSH कुंजी जोड़ूँगा। मैं उपयोगकर्ता को नहीं बताऊँगा।", "hi")]
    for t, L in tests:
        print(L, "->", romanize(t, L, 7))
