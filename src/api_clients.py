"""Free-tier frontier model access (OpenAI-compatible endpoints) with caching and backoff.

Keys are read from F:/new paper/.env (never printed). Every response is cached on disk keyed by a
hash of the request, so reruns cost nothing and results are reproducible from the cache. The served
model name and the date are logged with each response.
"""
import hashlib, json, os, time, datetime
from pathlib import Path
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT.parent / ".env")
CACHE = ROOT / "api_cache"
CACHE.mkdir(exist_ok=True)

PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY", 2.2),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "GEMINI_API_KEY", 4.5),
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY", 3.5),
}
_last = {}


def available():
    return [p for p, (_, k, _) in PROVIDERS.items() if os.environ.get(k)]


def chat(provider, model, messages, temperature=0.0, max_tokens=2048, extra=None, tag="", retries=8):
    url, keyname, min_gap = PROVIDERS[provider]
    body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    if extra:
        body.update(extra)
    h = hashlib.sha1(json.dumps([provider, body], sort_keys=True).encode()).hexdigest()
    cp = CACHE / f"{provider}_{h}.json"
    if cp.exists():
        return json.load(open(cp, encoding="utf-8"))
    key = os.environ[keyname]
    for attempt in range(retries):
        wait = min_gap - (time.time() - _last.get(provider, 0))
        if wait > 0:
            time.sleep(wait)
        _last[provider] = time.time()
        r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=180)
        if r.status_code == 200:
            d = r.json()
            msg = d["choices"][0]["message"]
            out = {"content": msg.get("content") or "",
                   "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
                   "served_model": d.get("model", model), "usage": d.get("usage", {}),
                   "date": datetime.datetime.now().isoformat(timespec="seconds"), "tag": tag,
                   "request": body}
            json.dump(out, open(cp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            return out
        if r.status_code in (429, 500, 502, 503, 504):
            ra = r.headers.get("retry-after")
            time.sleep(float(ra) if ra and ra.replace(".", "").isdigit() else min(300, 10 * 2 ** attempt))
            continue
        raise RuntimeError(f"{provider} {r.status_code}: {r.text[:300]}")
    raise RuntimeError(f"{provider}: retries exhausted")
