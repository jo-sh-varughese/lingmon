"""CPU machine translation with caching (NLLB-200 forward, M2M-100 pivot)."""
import json, os, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf"))
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

torch.set_num_threads(min(12, os.cpu_count() or 4))
DATA = ROOT / "data"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NLLB = "facebook/nllb-200-distilled-600M"
M2M = "facebook/m2m100_418M"
NLLB_CODE = dict(en="eng_Latn", fr="fra_Latn", zh="zho_Hans", hi="hin_Deva", ml="mal_Mlym",
                 ta="tam_Taml", sw="swh_Latn", am="amh_Ethi")
M2M_CODE = dict(en="en", fr="fr", zh="zh", hi="hi", ml="ml", ta="ta", sw="sw", am="am")

_models = {}


def _load(name):
    if name not in _models:
        tok = AutoTokenizer.from_pretrained(name)
        mdl = AutoModelForSeq2SeqLM.from_pretrained(name).eval().to(DEVICE)
        _models[name] = (tok, mdl)
    return _models[name]


@torch.inference_mode()
def translate(texts, src, tgt, engine="nllb", bs=4, beams=4):
    name = NLLB if engine == "nllb" else M2M
    tok, mdl = _load(name)
    if engine == "nllb":
        tok.src_lang = NLLB_CODE[src]
        forced = tok.convert_tokens_to_ids(NLLB_CODE[tgt])
    else:
        tok.src_lang = M2M_CODE[src]
        forced = tok.get_lang_id(M2M_CODE[tgt])
    out = []
    for i in range(0, len(texts), bs):
        batch = texts[i:i + bs]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(DEVICE)
        gen = mdl.generate(**enc, forced_bos_token_id=forced, num_beams=beams,
                           max_new_tokens=int(enc["input_ids"].shape[1] * 3 + 20))
        out.extend(tok.batch_decode(gen, skip_special_tokens=True))
    return out


def cached(cache_path, keys_texts, src, tgt, engine):
    """keys_texts: dict key->text. Translates only missing keys; saves incrementally."""
    cache = json.load(open(cache_path, encoding="utf-8")) if cache_path.exists() else {}
    todo = [k for k in keys_texts if k not in cache]
    t0 = time.time()
    for i in range(0, len(todo), 32):
        ks = todo[i:i + 32]
        for k, tr in zip(ks, translate([keys_texts[k] for k in ks], src, tgt, engine)):
            cache[k] = tr
        json.dump(cache, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"  {cache_path.name}: {min(i + 32, len(todo))}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    return cache


CLAUSE_SPLIT = re.compile(r"(?<=[.,])\s+|\s+(?=(?:so|but|because|and then)\s)")


def clauses(text):
    return [c for c in CLAUSE_SPLIT.split(text) if c and c.strip()]


if __name__ == "__main__":
    stage = sys.argv[1]
    units = json.load(open(DATA / "units_en.json", encoding="utf-8"))
    tdir = DATA / "tr"
    tdir.mkdir(exist_ok=True)
    langs = sys.argv[2].split(",") if len(sys.argv) > 2 else ["ml", "hi", "ta", "fr", "zh", "sw", "am"]
    if stage == "forward":
        for L in langs:
            print("forward", L, flush=True)
            cached(tdir / f"fwd_{L}.json", units, "en", L, "nllb")
    elif stage == "clauses":  # for inter-clausal code-switching
        cl = {}
        for uid, t in units.items():
            for j, c in enumerate(clauses(t)):
                cl[f"{uid}#{j}"] = c
        json.dump(cl, open(DATA / "clauses_en.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        for L in langs:
            print("clauses", L, len(cl), flush=True)
            cached(tdir / f"cl_{L}.json", cl, "en", L, "nllb")
    elif stage == "pivot":  # native script -> English with a different model family
        for L in langs:
            fwd = json.load(open(tdir / f"fwd_{L}.json", encoding="utf-8"))
            print("pivot", L, flush=True)
            cached(tdir / f"piv_{L}.json", fwd, L, "en", "m2m")
