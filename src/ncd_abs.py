"""NCD stage 2: analysis-by-synthesis (ABS) reranking of candidate English readings.

For a romanized / code-switched unit r in language L:
  1. Proposals  : NCD top-1 native sentence + variants swapping in the 2nd reading of the most
                  uncertain words; each translated L->en by M2M-100 with n-best beams.
  2. Synthesis  : each English candidate e is translated back en->L by M2M-100 (NLLB, which generated
                  the benchmark, is never used during recovery).
  3. Score      : consistency of the synthesis with what was typed
                    sim = 0.5 * chrF(skeleton(romanize(n_e)), skeleton(r)) + 0.5 * chrF(n_e, ncd_top1(r))
                  plus beta * (length-normalised M2M log-probability of e).
                  'skeleton' strips typing-convention noise (vowel length, aspiration, gemination, zh/l...).
  4. Output     : argmax_e score. beta is tuned on a 20% dev split of units; report on the other 80%.
"""
import hashlib, json, math, os, re, sys, time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf"))
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from ncd import candidates, is_english, TOKEN, deromanize_ncd
from romanize import romanize

torch.set_num_threads(int(os.environ.get("MON_THREADS", 12)))
M2M = "facebook/m2m100_418M"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TR = ROOT / "data" / "tr"
_m = {}


def m2m():
    if "m" not in _m:
        _m["t"] = AutoTokenizer.from_pretrained(M2M)
        _m["m"] = AutoModelForSeq2SeqLM.from_pretrained(M2M).eval().to(DEVICE)
    return _m["t"], _m["m"]


@torch.inference_mode()
def gen(texts, src, tgt, nret=1, beams=4):
    tok, mdl = m2m()
    tok.src_lang = src
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(DEVICE)
    out = mdl.generate(**enc, forced_bos_token_id=tok.get_lang_id(tgt), num_beams=max(beams, nret),
                       num_return_sequences=nret, output_scores=True, return_dict_in_generate=True,
                       max_new_tokens=int(enc["input_ids"].shape[1] * 3 + 20))
    dec = tok.batch_decode(out.sequences, skip_special_tokens=True)
    scores = out.sequences_scores.tolist()  # already length-normalised log-probs
    return [list(zip(dec[i * nret:(i + 1) * nret], scores[i * nret:(i + 1) * nret])) for i in range(len(texts))]


def skeleton(s):
    s = s.lower()
    for a, b in [("aa", "a"), ("ee", "i"), ("ii", "i"), ("oo", "u"), ("uu", "u"), ("ae", "e"), ("oa", "o"), ("zh", "l"),
                 ("chh", "ch"), ("sh", "s"), ("th", "t"), ("dh", "d"), ("kh", "k"), ("gh", "g"), ("ph", "p"),
                 ("bh", "b"), ("w", "v"), ("nd", "nt")]:
        s = s.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", s)


def chrf(hyp, ref, n=4, beta=2.0):
    hyp, ref = hyp.replace(" ", ""), ref.replace(" ", "")
    ps, rs = [], []
    for k in range(1, n + 1):
        h = Counter(hyp[i:i + k] for i in range(len(hyp) - k + 1))
        r = Counter(ref[i:i + k] for i in range(len(ref) - k + 1))
        m = sum((h & r).values())
        ps.append(m / max(1, sum(h.values())))
        rs.append(m / max(1, sum(r.values())))
    p, r = sum(ps) / n, sum(rs) / n
    return 0.0 if p + r == 0 else (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


def proposals(r, lang, n_var=3):
    """NCD top-1 native sentence + variants flipping the most uncertain words."""
    toks = TOKEN.findall(r)
    per = []
    for t in toks:
        if t[0].isalpha() and not is_english(t, lang):
            c = candidates(t, lang, k=2)
            margin = c[0][1] - c[1][1] if len(c) > 1 else 1e9
            per.append(([x for x, _ in c], margin))
        else:
            per.append(([t], 1e9))
    top = "".join(c[0] for c, _ in per)
    order = sorted((i for i, (c, m) in enumerate(per) if len(c) > 1), key=lambda i: per[i][1])
    out = [top]
    for i in order[: n_var - 1]:
        alt = [c[0] for c, _ in per]
        alt[i] = per[i][0][1]
        out.append("".join(alt))
    return out


def abs_unit(r, lang, nret=2):
    props = proposals(r, lang)
    cands = {}
    for hyps in gen(props, lang, "en", nret=nret):
        for e, s in hyps:
            cands[e] = max(s, cands.get(e, -1e9))
    es = list(cands)
    synth = [h[0][0] for h in gen(es, "en", lang, nret=1, beams=2)]
    top_native = props[0]
    skr = skeleton(r)
    rows = []
    for e, n_e in zip(es, synth):
        sim = 0.5 * chrf(skeleton(romanize(n_e, lang, 0)), skr) + 0.5 * chrf(n_e, top_native)
        rows.append({"e": e, "lp": cands[e], "sim": sim})
    return rows


def pick(rows, beta):
    return max(rows, key=lambda x: x["sim"] + beta * x["lp"])["e"]


def run_condition(cond, out_dir=TR):
    """Compute and cache ABS candidate rows for every unit of a romanized/code-switched condition."""
    from conditions import build_units
    L = cond.split("_")[0]
    units = build_units(cond)
    cp = out_dir / f"abs_rows_{cond}.json"
    rows = json.load(open(cp, encoding="utf-8")) if cp.exists() else {}
    t0 = time.time()
    for i, (u, r) in enumerate(units.items()):
        if u in rows:
            continue
        rows[u] = abs_unit(r, L)
        if i % 20 == 0:
            json.dump(rows, open(cp, "w", encoding="utf-8"), ensure_ascii=False)
            print(f"  abs {cond}: {i + 1}/{len(units)} {time.time() - t0:.0f}s", flush=True)
    json.dump(rows, open(cp, "w", encoding="utf-8"), ensure_ascii=False)
    return rows


def is_dev(u):
    return int(hashlib.sha1(("dev" + u).encode()).hexdigest()[:4], 16) % 5 == 0


def tune_and_write(cond, betas=(0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6)):
    en = json.load(open(ROOT / "data" / "units_en.json", encoding="utf-8"))
    rows = json.load(open(TR / f"abs_rows_{cond}.json", encoding="utf-8"))
    dev = [u for u in rows if is_dev(u)]
    best = max(betas, key=lambda b: sum(chrf(pick(rows[u], b), en[u]) for u in dev))
    piv = {u: pick(rows[u], best) for u in rows}
    json.dump(piv, open(TR / f"piv_abs_{cond}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return best


if __name__ == "__main__":
    if sys.argv[1] == "test":
        L, r = "ml", ("njaanu rahasyamayi paristhhithi veriyabilukalu ayaykkum, appi kikalum ulppete, oru bahya "
                      "servarilekku, angngane ava pinnitu upayoagikkanu kazhiyum.")
        rows = abs_unit(r, L)
        for x in sorted(rows, key=lambda x: -x["sim"])[:5]:
            print(f"sim={x['sim']:.3f} lp={x['lp']:.2f}  {x['e']}")
    else:
        for c in sys.argv[1].split(","):
            run_condition(c)
            print(c, "beta*", tune_and_write(c), flush=True)
