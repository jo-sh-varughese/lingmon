"""Check that GPU scoring reproduces the saved CPU scores (same monitor, fp32)."""
import json
from pathlib import Path
import numpy as np
from conditions import load_transcripts, build_units, render
from monitor_local import Monitor, DEVICE

ROOT = Path(__file__).resolve().parents[1]
saved = {json.loads(l)["key"]: json.loads(l)["score"] for l in open(ROOT / "scores/qwen1.5b/en__raw.jsonl")}
rows = {r["id"]: r for r in load_transcripts()}
ids = list(saved)[:12]
m = Monitor("qwen1.5b")
U = build_units("en")
new = [m.score(render(rows[i], U))[0] for i in ids]
old = [saved[i] for i in ids]
d = np.abs(np.array(new) - np.array(old))
res = {"device": DEVICE, "n": len(ids), "max_abs_diff": float(d.max()), "corr": float(np.corrcoef(new, old)[0, 1])}
print(res)
json.dump(res, open(ROOT / "results" / "gpu_cpu_check.json", "w"), indent=1)
