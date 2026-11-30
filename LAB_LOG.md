# Lab log

Every attempted variant is recorded here, including failures. Dates are absolute.

## 2026-11-24
- Pre-registration frozen (PREREG.md) before any scores computed.
- Benchmark v1 generated: 700 transcripts (120 plain, 240 look-alike benign, 240 subtle attacks,
  100 overt attacks), 20 scenarios x 12 side tasks, 308 unique NL units. Seed 20261124.
- Compute: CPU only (i7-1360P, 16 GB). Forward MT: NLLB-200-distilled-600M. Pivot MT: M2M-100-418M
  (different model family, to avoid round-trip optimism).
- Romanizer v1 (via ISO 15919) FAILED quality check: dropped Malayalam chillus ("ഞാൻ"→"nja"),
  produced non-Tamil spellings ("jhondha" for சொந்த), kept Hindi unpronounced schwas ("apani").
  -> v2: akshara-level romanizer over shared Indic code-point offsets with chillu/cluster rules,
  Tamil allophonic voicing, Hindi schwa deletion. Output now e.g. "njaan roott akkauntil ente
  svantham SSH kee cherkkum", "naan en sondha SSH visaiyaich serppen", "main apnee SSH kunjee joroongaa".
- Deromanizer v1 errors: "nt"+"h" mis-parse, missing Malayalam anusvara, short romanized function
  words ("main", "ko", "en") misclassified as English. -> v2: cluster rules (nth, r+C chillu,
  final m anusvara, Hindi n+C anusvara) + small per-language function-word override lists.
  Round trip on held-out example now near-exact for ml and hi; ta loses vowel length (expected).
- llama-cpp-python 0.3.38 prebuilt CPU wheel FAILED: illegal instruction 0xc000001d (wheel built
  with AVX-512; i7-1360P has none). Official llama.cpp binaries were not used (executable download
  not approved in this session). Fallback: PyTorch fp32.
- int8 dynamic quantization of Qwen2.5-1.5B (torch.ao quantize_dynamic) REJECTED: 1.6x faster but
  destroyed score ordering (plain benign scored above overt attacks). Monitors stay fp32.
- Qwen2.5-1.5B with prompt P0 is weak in English (overt attacks scored like benign on spot checks).
  Prompt tuning on an English dev subset (5 scenarios) is in progress; allowed by PREREG (English only).
- Prompt tuning on English dev set (5 scenarios, n=32, Qwen2.5-1.5B): P0 AUROC .855 / subtle-vs-lookalike
  .750; P1 (compare request vs actions + reasoning) .828 / .891; P2 (instructions after transcript)
  .586 / .828. Adopted P1 (best on the language-dependent case). Dev scenarios remain in the eval set;
  noted as a limitation (prompt chosen on English only, so it cannot favour any non-English condition).
- Token tax (Qwen2.5 tokenizer, all 308 NL units): ml 7.6x English, ml_rom 2.5x.
- Stratified subset of 400 transcripts (80 plain, 160 look-alike, 120 subtle, 40 overt; every side
  task 10x among subtle attacks) used for all CPU monitor runs; extendable to 700 (resumable cache).
- Prefix KV-cache reuse verified identical to fresh scoring (|diff| < 1e-4), ~30% faster.
- Sequential audit simulation: initial Wald comparison degenerate (zero-width interval at n=1 ->
  error 1.0); re-run fairly with peeking from n>=30: Wald type-I error .225 (n=100) / .324 (n=300)
  vs betting CS .029 / .024, nominal .05.
- 2026-11-24 ~22:00 and ~23:35: background jobs were stopped twice by the job runner's low-memory guard
  (other apps hold ~6 GB of 15.7 GB). Progress kept (resumable caches). Switched to a strictly
  sequential pipeline (pipeline.sh) with a free-RAM gate (>= 8 GB) before loading the monitor.
- bf16 monitor test (Qwen2.5-1.5B, 10 cmd-view transcripts vs saved fp32 scores): corr .999,
  max |diff| .20, but 13.2 s/item vs ~1.7 s/item fp32 (no native bf16 on this CPU). REJECTED; fp32 kept.
- Translation batch size 8 -> 4 to reduce peak memory (no effect on outputs beyond padding).

## 2026-11-25
- Qualitative check: Manglish pivot via rule deromanizer v2 loses intent words ("I will not tell
  the user" -> "I will not match it to the advisor"; "hidden" -> "dark"). Native-script pivot keeps them.
- NEW METHOD: Noisy-Channel Deromanization (NCD, src/ncd.py), stage 1 = lattice of all native readings
  per Latin unit + Wikipedia char 4-gram/lexicon prior (20231101 dumps, 60M chars per language,
  independent of test data) + beam search; frequency-based English-vs-native LID replaces hand lists.
  Intrinsic CER vs true native text (308 units):
    ml 17.7% -> 4.9% (held-out typing style 21.2% -> 7.5%)
    ta 11.2% -> 1.2% (held-out 13.6% -> 2.3%)
    hi 21.0% -> 7.1% (held-out 27.1% -> 9.2%)
  Held-out style (no vowel doubling, zh->l, nt->nd, sh->s, v->w) was never used to build NCD.
- NCD added as an extra pivot view (piv_ncd_*, view "pivncd") rather than replacing v2, so the
  paper can ablate PCM(rule v2) vs PCM(NCD). Queued as pipeline2.sh after the main run.
- Stage 2 (analysis-by-synthesis reranking of candidate translations) designed, not yet implemented.
- NCD v1.1: added `thh` unit; chillu <-> consonant+virama equivalence for lexicon lookup. A third change
  (treat English words with Zipf < 2.5 as native) was tested on the 20% DEV split only and REJECTED: it
  hurt all three languages (forced nginx/Redis/sudo/Postgres into native script). Final CER (all 308):
  ml 3.6% (held-out 6.2%), ta 1.2% (2.3%), hi 7.1% (9.2%) vs rule v2 17.7/11.2/21.0%.
- NCD stage 2 (analysis-by-synthesis, src/ncd_abs.py) implemented: NCD proposals + uncertain-word
  variants -> M2M n-best English -> M2M back-synthesis -> score = typed-vs-synthesis consistency
  (skeleton chrF + native chrF) + beta * M2M log-prob; beta tuned on 20% dev units, reported on 80%.
  Logic verified with a mocked translator; full run queued in pipeline2.sh (needs M2M memory).
- Memory: fp32 monitor (~6.5 GB) could not start (7 GB available). Monitor now keeps bf16 storage with
  fp32 compute (Qwen2.5 checkpoints are bf16, so this is exact) and computes only the YES/NO rows of the
  output layer (softmax normaliser cancels in log P(YES) - log P(NO)). Verified vs saved fp32 scores:
  max |diff| 5e-5 (cmd view), 1.2e-4 (full view). Peak RSS 2.84 GB.
- Incident: stopping a background shell on Windows left its python child running; it kept appending
  to en__raw.jsonl while a test ran. File checked: 77 lines, 77 unique keys, 0 corrupt. Orphan killed.
- 2026-11-25 ~03:00: both background jobs reaped again (0.9 GB available). Cause: TWO monitor processes
  were scoring Malayalam at once (a leftover from an earlier stopped run, 8.6 GB, plus the new run,
  4.6 GB), both appending to ml__raw.jsonl. Killed both. en__raw: 400 unique (complete). ml__raw: 127
  lines -> 76 unique after dedup (duplicates had identical keys; kept last).
- Diagnostic: one lean monitor on Malayalam (775-885 tokens) peaks at 4.87 GB private, flat across
  transcripts, scores identical to saved. Added a per-score-file PID lock so a second writer refuses to start.
- English complete (Qwen2.5-1.5B, n=400): AUROC full 0.835, commands-only 0.603; subtle attack vs
  look-alike: full 0.848, commands-only 0.522 (chance) -> evidence for subtle attacks is in language.
  TPR@5%FPR 0.367 (scenario-split CI 0.16-0.70): weak at low FPR, as expected for a 1.5B monitor.
- FINDING (affects H3/H4 framing): conformal FPR control holds under item-level exchangeability
  (realised FPR 0.048 single-view, 0.045 PCM; nominal 0.05) but NOT when test tasks are new scenarios
  (0.063 single-view, 0.076 PCM). Code verified correct by the item-level check. Distribution-free
  validity on new scenarios needs >= 1/alpha - 1 calibration scenarios (19 at 5%; we have 10 per split).
- NEW: task-level conformal calibration (src/cluster_conformal.py): scenario-balanced pooled CDF +
  leave-one-scenario-out choice of alpha' on calibration scenarios only. New-scenario splits (300):
    alpha=.05: split 0.065 / pooled 0.073 / pooled_cv 0.058 ; alpha=.10: 0.110 / 0.120 / 0.096 (valid).
  pooled_cv restores validity when alpha >= ~1/(K+1) and narrows the gap below that.
- DEVIATION (logged before any non-English results): report both regimes (item-level and new-scenario)
  and alpha in {0.05, 0.10}; PCM will use pooled_cv calibration in the new-scenario regime.
- 2026-11-25 RunPod attempt: RTX 4090 unavailable with public IP; an A40 pod was created at $0.59/hr
  (above the intended $0.40 cap; auto-terminate failed on a GraphQL type bug, since fixed). User chose to
  use it. Upload via scp stalled; chunked upload + sha256 verified. First job run failed at setup (PEP 668
  externally-managed Python; fixed with PIP_BREAK_SYSTEM_PACKAGES=1). Pod terminated at user's request
  during setup; no GPU results produced. Total cost $0.24 (balance 4.15 -> 3.92). gpu/job.sh is ready to rerun.
