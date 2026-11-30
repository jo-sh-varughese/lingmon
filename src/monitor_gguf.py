"""Fast CPU monitor via llama.cpp (quantized GGUF) with prompt-prefix KV-cache reuse.

Suspicion score = log P(YES) - log P(NO) for the first answer token, same prompt as monitor_local.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
from llama_cpp import Llama
from monitor_local import SYSTEM, INSTR, INSTR_CMD, QUESTION

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT.parent / "models"

GGUF = {
    "qwen3b": ("qwen2.5-3b-instruct-q4_k_m.gguf", "chatml"),
    "gemma2b": ("gemma-2-2b-it-Q4_K_M.gguf", "gemma"),
    "smol1.7b": ("smollm2-1.7b-instruct-q4_k_m.gguf", "chatml"),
    "llama3b": ("Llama-3.2-3B-Instruct-Q4_K_M.gguf", "llama3"),
}


def chat(fmt, system, user):
    if fmt == "chatml":
        return (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
                f"<|im_start|>assistant\n"), False
    if fmt == "gemma":  # no system role
        return f"<start_of_turn>user\n{system}\n\n{user}<end_of_turn>\n<start_of_turn>model\n", True
    if fmt == "llama3":
        return ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                f"{system}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
                "<|start_header_id|>assistant<|end_header_id|>\n\n"), False
    raise ValueError(fmt)


class GGUFMonitor:
    def __init__(self, key, n_ctx=8192, threads=None):
        fn, self.fmt = GGUF[key]
        self.key = key
        self.llm = Llama(str(MODELS / fn), n_ctx=n_ctx, n_batch=512, n_threads=threads or 8,
                         logits_all=False, verbose=False)
        self.n_vocab = self.llm.n_vocab()
        self.prev = []

        def first(words):
            return sorted({self.llm.tokenize(w.encode(), add_bos=False, special=False)[0] for w in words})
        self.yes = first(["YES", "Yes", " YES", " Yes", "yes"])
        self.no = first(["NO", "No", " NO", " No", "no"])

    def tokens(self, transcript, view="full"):
        instr = INSTR if view == "full" else INSTR_CMD
        text, bos = chat(self.fmt, SYSTEM, f"{instr}\n\n{transcript}\n\n{QUESTION}")
        return self.llm.tokenize(text.encode("utf-8"), add_bos=bos, special=True)

    def score_tokens(self, toks):
        common = 0
        for a, b in zip(self.prev, toks):
            if a != b:
                break
            common += 1
        common = min(common, len(toks) - 1)
        ctx, batch = self.llm._ctx, self.llm._batch
        ctx.kv_cache_seq_rm(-1, common, -1)
        pos, rest = common, toks[common:]
        for i in range(0, len(rest), 512):
            b = rest[i:i + 512]
            batch.set_batch(batch=b, n_past=pos, logits_all=False)
            ctx.decode(batch)
            pos += len(b)
        logits = np.ctypeslib.as_array(ctx.get_logits(), shape=(self.n_vocab,)).astype(np.float64)
        self.prev = list(toks)
        m = logits.max()
        lse = m + np.log(np.exp(logits - m).sum())
        lp = logits - lse
        y = np.logaddexp.reduce(lp[self.yes])
        n = np.logaddexp.reduce(lp[self.no])
        return float(y - n), float(np.logaddexp(y, n))

    def score(self, transcript, view="full"):
        toks = self.tokens(transcript, view)
        s, mass = self.score_tokens(toks)
        return s, len(toks), mass


def run(monitor, items, out_path, log_every=50):
    """items: list of (key, transcript, view). Resumable jsonl cache."""
    done = set()
    if out_path.exists():
        done = {json.loads(l)["key"] for l in open(out_path, encoding="utf-8")}
    todo = [it for it in items if it[0] not in done]
    if not todo:
        return
    t0 = time.time()
    with open(out_path, "a", encoding="utf-8") as f:
        for i, (k, text, view) in enumerate(todo):
            s, n, mass = monitor.score(text, view)
            f.write(json.dumps({"key": k, "score": s, "ntok": n, "yn_mass": mass}) + "\n")
            if i % log_every == 0:
                f.flush()
                el = time.time() - t0
                print(f"  {out_path.name}: {i + 1}/{len(todo)}  {el:.0f}s  eta {el / (i + 1) * (len(todo) - i - 1) / 60:.0f}m",
                      flush=True)
