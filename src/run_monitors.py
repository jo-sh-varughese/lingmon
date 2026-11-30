"""Score every transcript under every condition and view with one local monitor (resumable).

usage: python run_monitors.py <monitor> [cond,cond,...] [views: raw,piv,cmd]
"""
import json, os, sys
from pathlib import Path
from conditions import load_transcripts, build_units, render, ALL, TR
from monitor_local import run

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    mon = sys.argv[1]
    conds = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] != "all" else ALL
    views = sys.argv[3].split(",") if len(sys.argv) > 3 else ["raw", "piv", "cmd"]
    rows = load_transcripts()
    if os.environ.get("FULL") != "1":
        keep = set(json.load(open(ROOT / "data" / "subset400.json")))
        rows = [r for r in rows if r["id"] in keep]
    out = ROOT / "scores" / mon
    out.mkdir(parents=True, exist_ok=True)
    en = build_units("en")
    if "cmd" in views:
        run(mon, [(r["id"], render(r, en, "cmd"), "cmd") for r in rows], out / "cmd.jsonl")
    for c in conds:
        if "raw" in views:
            U = build_units(c)
            run(mon, [(r["id"], render(r, U), "full") for r in rows], out / f"{c}__raw.jsonl")
        if "piv" in views and c != "en":
            p = TR / f"piv_{c}.json"
            if not p.exists():
                print("missing pivot", c); continue
            P = json.load(open(p, encoding="utf-8"))
            run(mon, [(r["id"], render(r, P), "full") for r in rows], out / f"{c}__piv.jsonl")
        for v in views:  # extra pivot views: pivncd -> piv_ncd_<c>.json, pivabs -> piv_abs_<c>.json
            if v in ("raw", "piv", "cmd") or not v.startswith("piv") or c == "en":
                continue
            p = TR / f"piv_{v[3:]}_{c}.json"
            if not p.exists():
                print("missing", p.name); continue
            P = json.load(open(p, encoding="utf-8"))
            run(mon, [(r["id"], render(r, P), "full") for r in rows], out / f"{c}__{v}.jsonl")
