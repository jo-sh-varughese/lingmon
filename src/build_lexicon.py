"""Native-script lexicon + character n-gram counts from Wikipedia (independent of all test data).

Streams the parquet in small batches to keep memory low. Output: data/lex/<lang>.json with
word counts (top N) — the char n-gram model is built from these at load time.
"""
import json, re, sys
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
CORP = ROOT.parent / "corpora"
OUT = ROOT / "data" / "lex"
WORD = {"ml": re.compile(r"[ഀ-ൿ‌‍]+"), "ta": re.compile(r"[஀-௿]+"),
        "hi": re.compile(r"[ऀ-ॣ०-ॿ]+")}


def build(lang, max_chars=60_000_000, top=250_000):
    pf = pq.ParquetFile(CORP / f"wiki_{lang}.parquet")
    cnt, seen = Counter(), 0
    for batch in pf.iter_batches(batch_size=200, columns=["text"]):
        for t in batch.column(0).to_pylist():
            cnt.update(w.replace("‌", "").replace("‍", "") for w in WORD[lang].findall(t))
            seen += len(t)
        if len(cnt) > 2_000_000:  # prune singletons to bound memory
            cnt = Counter({w: c for w, c in cnt.items() if c > 1})
        if seen >= max_chars:
            break
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(dict(cnt.most_common(top)), open(OUT / f"{lang}.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(lang, "chars", seen, "types kept", min(top, len(cnt)), flush=True)


if __name__ == "__main__":
    for L in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["ml", "hi", "ta"]):
        build(L)
