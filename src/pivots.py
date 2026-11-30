"""Pivot (to-English) views for every non-English condition.

native script : M2M-100 (L -> en)                            [different family from forward NLLB]
romanized     : deromanize -> M2M-100 (L -> en)
code-switched : deromanize non-English tokens -> M2M-100 (L -> en)
"""
import json, sys
from pathlib import Path
from conditions import build_units, NATIVE, ROMAN, CS, TR
from deromanize import deromanize
from ncd import deromanize_ncd
from translate import cached

if __name__ == "__main__":
    conds = sys.argv[1].split(",") if len(sys.argv) > 1 else ROMAN + CS
    mode = sys.argv[2] if len(sys.argv) > 2 else "rule"  # rule (v2) | ncd
    tag = "" if mode == "rule" else "ncd_"
    for c in conds:
        if c in NATIVE:
            continue  # produced by `translate.py pivot`
        L = c.split("_")[0]
        units = build_units(c)
        fn = deromanize if mode == "rule" else deromanize_ncd
        der = {u: fn(t, L) for u, t in units.items()}
        json.dump(der, open(TR / f"derom_{tag}{c}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("pivot", mode, c, flush=True)
        cached(TR / f"piv_{tag}{c}.json", der, L, "en", "m2m")
