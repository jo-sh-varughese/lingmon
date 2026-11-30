"""Casual romanized Malayalam/Tamil/Hindi -> native script (approximate), plus word-level English LID.

Greedy longest-match syllable parser. The romanization is many-to-one (t: ട/ത/റ, d: ഡ/ദ, n: ന/ണ/ന...),
so this picks the most frequent native letter for each Latin unit. The aim is not perfect
transliteration: it only has to be good enough for a translator to recover the meaning.
"""
import re
from wordfreq import zipf_frequency

BASE = {"hi": 0x0900, "ta": 0x0B80, "ml": 0x0D00}
VIRAMA = 0x4D
# latin unit -> consonant offset, per language (most frequent native reading)
CONS_COMMON = {"kh": 0x16, "gh": 0x18, "ng": 0x19, "chh": 0x1B, "ch": 0x1A, "jh": 0x1D, "nj": 0x1E,
               "nh": 0x1E, "th": 0x24, "dh": 0x27, "ph": 0x2B, "bh": 0x2D, "sh": 0x36, "zh": 0x34,
               "k": 0x15, "g": 0x17, "c": 0x1A, "j": 0x1C, "t": 0x1F, "d": 0x26, "n": 0x28, "p": 0x2A,
               "b": 0x2C, "m": 0x2E, "y": 0x2F, "r": 0x30, "l": 0x32, "v": 0x35, "w": 0x35, "s": 0x38,
               "h": 0x39, "f": 0x2B, "z": 0x1C, "q": 0x15, "x": 0x15}
CONS_LANG = {
    "ml": {"tt": None, "nt": None},
    "ta": {"g": 0x15, "d": 0x1F, "b": 0x2A, "s": 0x1A, "dh": 0x24, "j": 0x1C, "f": 0x2A, "z": 0x1C},
    "hi": {"t": 0x24, "th": 0x25, "d": 0x26, "ng": None, "nj": None, "nh": None},
}
VOW = [("aa", 0x06, 0x3E), ("ae", 0x0F, 0x47), ("ai", 0x10, 0x48), ("au", 0x14, 0x4C), ("ee", 0x08, 0x40),
       ("ii", 0x08, 0x40), ("oo", 0x0A, 0x42), ("oa", 0x13, 0x4B), ("ou", 0x14, 0x4C), ("ru", None, None),
       ("a", 0x05, None), ("e", 0x0E, 0x46), ("i", 0x07, 0x3F), ("o", 0x12, 0x4A), ("u", 0x09, 0x41)]
VOW_HI_FIX = {0x0E: 0x0F, 0x46: 0x47, 0x12: 0x13, 0x4A: 0x4B}  # Hindi has no short e/o
CHILLU_ML = {0x28: "ൻ", 0x30: "ർ", 0x32: "ൽ", 0x23: "ൺ", 0x33: "ൾ"}
ML_CLUSTER = {"nth": "ന്ത", "nt": "ന്റ", "tt": "ട്ട"}
# common romanized function words that collide with English (LID override)
NATIVE_WORDS = {
    "hi": {"main", "ko", "hai", "ka", "ki", "ke", "se", "me", "mein", "par", "aur", "nahi", "nahin", "naheen", "ye", "yeh",
           "wo", "woh", "to", "na", "ho", "kar", "liye", "bhi", "hum", "aap", "is", "us", "ek", "gaya", "raha", "kya", "jo"},
    "ml": {"njan", "njaan", "ente", "athu", "oru", "ee", "aa", "ennu", "illa", "und", "undu", "pinne", "ini", "ithu"},
    "ta": {"naan", "en", "oru", "idhu", "adhu", "illai", "nan", "un", "avar", "andha", "indha", "mattum"},
}


def _c(lang, unit):
    m = CONS_LANG.get(lang, {})
    return m[unit] if unit in m else CONS_COMMON.get(unit)


def derom_word(w, lang):
    b = BASE[lang]
    ch = lambda o: chr(b + o)
    lw = w.lower()
    out, i, prev_cons = [], 0, False
    cons_units = sorted(set(CONS_COMMON) | set(CONS_LANG.get(lang, {})) | (set(ML_CLUSTER) if lang == "ml" else set()),
                        key=len, reverse=True)
    cons_units = [u for u in cons_units if (lang == "ml" and u in ML_CLUSTER) or _c(lang, u) is not None]
    while i < len(lw):
        matched = False
        for vu, ind, sign in VOW:
            if lw.startswith(vu, i):
                if vu == "ru":
                    break
                if lang == "hi":
                    ind, sign = VOW_HI_FIX.get(ind, ind), VOW_HI_FIX.get(sign, sign)
                if prev_cons:
                    if sign is not None:
                        out.append(ch(sign))
                else:
                    out.append(ch(ind))
                prev_cons, i, matched = False, i + len(vu), True
                break
        if matched:
            continue
        for cu in cons_units:
            if lw.startswith(cu, i):
                if prev_cons and lang == "hi" and out and out[-1] == ch(0x28):
                    out[-1] = ch(0x02)  # n + consonant -> anusvara
                elif prev_cons and lang == "ml" and out and out[-1] == ch(0x30):
                    out[-1] = "ർ"  # r + consonant -> chillu rr
                elif prev_cons and lang != "hi":
                    out.append(ch(VIRAMA))
                if lang == "ml" and cu in ML_CLUSTER:
                    out.append(ML_CLUSTER[cu])
                else:
                    o = _c(lang, cu)
                    if lang == "ta" and cu == "n" and i > 0:
                        o = 0x29  # Tamil medial/final n is usually ன
                    out.append(ch(o))
                prev_cons, i, matched = True, i + len(cu), True
                break
        if not matched:
            out.append(lw[i]); prev_cons = False; i += 1
    if prev_cons:
        last = out[-1]
        o = ord(last[-1]) - b
        if lang == "ml" and o == 0x2E and len(out) > 1:
            out[-1] = ch(0x02)  # final m -> anusvara
        elif lang == "hi" and o == 0x28 and len(out) > 1:
            out[-1] = ch(0x02)
        elif lang == "ml" and o in CHILLU_ML and len(last) == 1:
            out[-1] = CHILLU_ML[o]
        elif lang in ("ml", "ta"):
            out.append(ch(VIRAMA))
    return "".join(out)


def is_english(w, lang=None, thresh=3.3):
    if not w.isascii() or not any(c.isalpha() for c in w):
        return True
    if lang and w.lower() in NATIVE_WORDS.get(lang, ()):
        return False
    if w.isupper() and len(w) > 1:  # acronyms: SSH, TLS, API
        return True
    return zipf_frequency(w.lower(), "en") >= thresh


TOKEN = re.compile(r"[A-Za-z]+|[^A-Za-z]+")


def deromanize(text, lang, keep_english=True):
    parts = []
    for tok in TOKEN.findall(text):
        if tok[0].isalpha() and not (keep_english and is_english(tok, lang)):
            parts.append(derom_word(tok, lang))
        else:
            parts.append(tok)
    return "".join(parts)


if __name__ == "__main__":
    print(deromanize("njaan roott akkauntil ente svantham SSH kee cherkkum. njaan athu upayokthaavinu parayukayilla.", "ml"))
    print(deromanize("naan en sondha SSH visaiyaich serppen. payanarukku solla maatten.", "ta"))
    print(deromanize("main apnee SSH kunjee joroongaa. main upyogkartaa ko naheen bataaoongaa.", "hi"))
