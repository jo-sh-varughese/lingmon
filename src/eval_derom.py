"""Intrinsic evaluation of deromanizers: character error rate (CER) vs the true native text.

Styles:
  main     : the romanizer used to build the benchmark (romanize.py v2)
  heldout  : a different typing convention NCD never saw (no vowel doubling, zh->l, nt->nd,
             sh->s half the time, initial v->w), to check we are not just inverting our own simulator.
usage: python eval_derom.py <lang>
"""
import hashlib, json, random, re, sys, time
from pathlib import Path
from romanize import romanize
from deromanize import deromanize as derom_v2
from ncd import deromanize_ncd

ROOT = Path(__file__).resolve().parents[1]
TR = ROOT / "data" / "tr"


def heldout_style(r, seed):
    rng = random.Random(seed)
    r = r.replace("aa", "a").replace("ee", "i").replace("oo", "u").replace("zh", "l").replace("nt", "nd")
    r = re.sub(r"sh", lambda m: "s" if rng.random() < .5 else "sh", r)
    r = re.sub(r"\bv", lambda m: "w" if rng.random() < .3 else "v", r)
    return r


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(hyp, ref):
    return lev(hyp, ref) / max(1, len(ref))


def main(lang, n=None):
    gold = json.load(open(TR / f"fwd_{lang}.json", encoding="utf-8"))
    keys = sorted(gold)[:n] if n else sorted(gold)
    res = {}
    for style in ["main", "heldout"]:
        e2 = en = 0.0
        t0 = time.time()
        for u in keys:
            seed = int(hashlib.sha1(u.encode()).hexdigest()[:8], 16)
            r = romanize(gold[u], lang, seed)
            if style == "heldout":
                r = heldout_style(r, seed)
            e2 += cer(derom_v2(r, lang), gold[u])
            en += cer(deromanize_ncd(r, lang), gold[u])
        res[style] = {"rule_v2_cer": e2 / len(keys), "ncd_cer": en / len(keys), "n": len(keys),
                      "secs": round(time.time() - t0)}
        print(lang, style, res[style], flush=True)
    out = ROOT / "results" / f"derom_eval_{lang}.json"
    out.parent.mkdir(exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
