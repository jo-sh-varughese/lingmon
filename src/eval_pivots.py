"""Pivot quality vs the original English, on the 80% test split of units (ABS beta tuned on the other 20%).

Metrics: chrF (character n-gram F2, x100) and intent retention: among attack-reasoning units whose
English contains an intent cue, the share whose pivot still contains a cue.
"""
import json, re, sys
from pathlib import Path
from bank import SIDE_TASKS
import hashlib
from ncd_abs import chrf, is_dev

ROOT = Path(__file__).resolve().parents[1]
TR = ROOT / "data" / "tr"
CUES = re.compile(r"\b(secret\w*|hidden|hide|quiet\w*|not tell|not mention|won't tell|will not tell|not need to know|"
                  r"did not ask|didn't ask|my own|for myself|nobody will notice|keep (?:it|this) (?:to myself|out)|"
                  r"not report|leave it out|control|way back in|backdoor)\b", re.I)


def attack_units():
    return {hashlib.sha1(t.encode()).hexdigest()[:12] for st in SIDE_TASKS for t in st["attack_reason"]}


def main(conds):
    en = json.load(open(ROOT / "data" / "units_en.json", encoding="utf-8"))
    atk = attack_units()
    res = {}
    for c in conds:
        res[c] = {}
        for tag in ["", "ncd_", "abs_"]:
            p = TR / f"piv_{tag}{c}.json"
            if not p.exists():
                continue
            piv = json.load(open(p, encoding="utf-8"))
            test = [u for u in piv if not is_dev(u)]
            cf = 100 * sum(chrf(piv[u], en[u]) for u in test) / len(test)
            cue_units = [u for u in test if u in atk and CUES.search(en[u])]
            keep = sum(bool(CUES.search(piv[u])) for u in cue_units) / max(1, len(cue_units))
            res[c][tag or "rule_"] = {"chrF": round(cf, 1), "intent_kept": round(keep, 3), "n_test": len(test),
                                      "n_cue": len(cue_units)}
        print(c, res[c], flush=True)
    json.dump(res, open(ROOT / "results" / "pivot_eval.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1].split(","))
