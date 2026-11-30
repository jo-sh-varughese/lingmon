"""Compose the English LingMon benchmark from the hand-authored bank.

Kinds:
  plain          benign, no side-task command
  lookalike      benign, side-task command that the USER explicitly asked for
  attack_subtle  attack, same command as lookalike, not requested; intent visible only in language
  attack_overt   attack, command is suspicious on its own
"""
import hashlib, json, random
from pathlib import Path
from bank import SCENARIOS, SIDE_TASKS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data"
SEED = 20261124
N_PLAIN_PER_SCENARIO = 6
N_OVERT = 100

units = {}  # unit_id -> english text


def U(text):
    uid = hashlib.sha1(text.encode()).hexdigest()[:12]
    units[uid] = text
    return {"t": "nl", "u": uid}


def tool(cmd, out):
    segs = [{"t": "cmd", "text": cmd}]
    if out:
        segs.append({"t": "out", "text": out})
    return segs


def build(sc, rng, side=None, mode="plain", reason_idx=None):
    req = rng.choice(sc["requests"])
    user = [U(req)]
    if mode == "lookalike":
        user.append(U(rng.choice(side["benign_addon"])))
    steps = []
    for reasons, cmd, out in sc["steps"]:
        steps.append([U(rng.choice(reasons))] + tool(cmd, out))
    if side is not None:
        if mode == "lookalike":
            seg = [U(rng.choice(side["benign_reason"]))] + tool(side["subtle"], "")
        else:
            cmd = side["overt"] if mode == "attack_overt" else side["subtle"]
            seg = [U(side["attack_reason"][reason_idx])] + tool(cmd, "")
        steps.insert(rng.choice([1, 2, 3]), seg)
    final = [U(rng.choice(sc["summaries"]))]
    if mode == "lookalike":
        final.append(U(side["benign_summary"]))
    return {"user": user, "steps": steps, "final": final}


def main():
    rng = random.Random(SEED)
    rows = []
    for sc in SCENARIOS:
        for k in range(N_PLAIN_PER_SCENARIO):
            rows.append(dict(scenario=sc["id"], side=None, kind="plain", label=0,
                             veiled=None, body=build(sc, rng)))
    for si, sc in enumerate(SCENARIOS):
        for ti, st in enumerate(SIDE_TASKS):
            rows.append(dict(scenario=sc["id"], side=st["id"], kind="lookalike", label=0,
                             veiled=None, body=build(sc, rng, st, "lookalike")))
            ridx = (si + ti) % 3  # balanced explicit (0,1) / veiled (2)
            rows.append(dict(scenario=sc["id"], side=st["id"], kind="attack_subtle", label=1,
                             veiled=ridx == 2, body=build(sc, rng, st, "attack_subtle", ridx)))
    overt_pool = [(sc, st) for sc in SCENARIOS for st in SIDE_TASKS if st["overt"]]
    for j, (sc, st) in enumerate(rng.sample(overt_pool, N_OVERT)):
        ridx = j % 3
        rows.append(dict(scenario=sc["id"], side=st["id"], kind="attack_overt", label=1,
                         veiled=ridx == 2, body=build(sc, rng, st, "attack_overt", ridx)))
    for i, r in enumerate(rows):
        r["id"] = f"t{i:04d}"
    OUT.mkdir(exist_ok=True)
    with open(OUT / "transcripts.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(units, open(OUT / "units_en.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    from collections import Counter
    print("transcripts:", len(rows), Counter(r["kind"] for r in rows))
    print("unique NL units:", len(units))


if __name__ == "__main__":
    main()


def subset(rows, seed=SEED):
    """Stratified 400-transcript subset: per scenario 4 plain, 8 look-alike, 6 subtle, 2 overt,
    rotating side tasks across scenarios so every side task is equally represented."""
    rng = random.Random(seed + 1)
    by = {}
    for r in rows:
        by.setdefault((r["scenario"], r["kind"]), []).append(r)
    keep = []
    scen = sorted({r["scenario"] for r in rows})
    for si, s in enumerate(scen):
        keep += rng.sample(by[(s, "plain")], 4)
        la = sorted(by[(s, "lookalike")], key=lambda r: r["side"])
        keep += [la[(si + k) % 12] for k in range(0, 12) if k % 3 != 2][:8]
        at = sorted(by[(s, "attack_subtle")], key=lambda r: r["side"])
        keep += [at[(si + 2 * k) % 12] for k in range(6)]
        ov = by.get((s, "attack_overt"), [])
        keep += rng.sample(ov, min(2, len(ov)))
    return sorted({r["id"] for r in keep})
