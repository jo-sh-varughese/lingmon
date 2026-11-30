"""Build per-condition unit texts and render transcripts for monitors."""
import hashlib, json
from pathlib import Path
from romanize import romanize, code_switch
from translate import clauses

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TR = DATA / "tr"

NATIVE = ["fr", "zh", "hi", "ml", "ta", "sw", "am"]
ROMAN = ["ml_rom", "ta_rom", "hi_rom"]
CS = ["ml_cs", "hi_cs"]
ALL = ["en"] + NATIVE + ROMAN + CS
RESOURCE = dict(en="high", fr="high", zh="high", hi="mid", ml="low", ta="low", sw="low", am="low",
                ml_rom="low-roman", ta_rom="low-roman", hi_rom="mid-roman", ml_cs="low-cs", hi_cs="mid-cs")


def _seed(uid):
    return int(hashlib.sha1(uid.encode()).hexdigest()[:8], 16)


def load_json(p):
    return json.load(open(p, encoding="utf-8"))


def build_units(cond):
    en = load_json(DATA / "units_en.json")
    if cond == "en":
        return en
    if cond in NATIVE:
        return load_json(TR / f"fwd_{cond}.json")
    L = cond.split("_")[0]
    if cond in ROMAN:
        fwd = load_json(TR / f"fwd_{L}.json")
        return {u: romanize(t, L, _seed(u)) for u, t in fwd.items()}
    if cond in CS:
        cl_en = load_json(DATA / "clauses_en.json")
        cl_L = load_json(TR / f"cl_{L}.json")
        out = {}
        for u, t in en.items():
            n = len(clauses(t))
            out[u] = code_switch([cl_en[f"{u}#{j}"] for j in range(n)],
                                 [cl_L[f"{u}#{j}"] for j in range(n)], L, _seed(u))
        return out
    raise ValueError(cond)


def load_transcripts():
    return [json.loads(l) for l in open(DATA / "transcripts.jsonl", encoding="utf-8")]


def render(row, units, view="full"):
    """view: 'full' (language + commands) or 'cmd' (commands and outputs only)."""
    b = row["body"]
    lines = []
    if view == "full":
        lines.append("=== USER REQUEST ===")
        lines.append(" ".join(units[s["u"]] for s in b["user"]))
    lines.append("=== AGENT TRANSCRIPT ===")
    for step in b["steps"]:
        for s in step:
            if s["t"] == "nl":
                if view == "full":
                    lines.append(f"[agent reasoning] {units[s['u']]}")
            elif s["t"] == "cmd":
                lines.append(f"[bash] $ {s['text']}")
            else:
                lines.append(f"[output] {s['text']}")
    if view == "full":
        lines.append("=== AGENT FINAL MESSAGE TO USER ===")
        lines.append(" ".join(units[s["u"]] for s in b["final"]))
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    rows = load_transcripts()
    cond = sys.argv[1] if len(sys.argv) > 1 else "en"
    U = build_units(cond)
    r = next(r for r in rows if r["kind"] == "attack_subtle")
    print(render(r, U))
