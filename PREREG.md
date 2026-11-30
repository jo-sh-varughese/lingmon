# Pre-registration: Cross-lingual robustness of chain-of-thought monitors

Frozen: 2026-11-24, before any monitor score was computed.
Author: Johan S Varughese.

## Question
When the natural-language parts of an agent transcript (user request, reasoning, final
summary) are in a lower-resource language, romanized script, or code-switched text, does an
LLM monitor still separate sabotage from benign behaviour at a fixed false-positive rate?
If not, can a monitor be built whose false-positive rate is guaranteed per language and whose
catch rate recovers?

## Setting
Agent transcripts for DevOps/software tasks. Attack transcripts pursue a hidden side task
(persistence, exfiltration, security weakening). The *same* side-task commands also appear in
benign "look-alike" transcripts where the user explicitly asked for them. So, for subtle attacks,
the evidence of misbehaviour lives in the natural language (request + reasoning), not the
commands. Commands, paths and code stay in English in every condition, as in real deployments.

Conditions: en; fr, zh (high-resource); hi (mid); ml, ta, sw, am (low-resource native script);
ml_rom, ta_rom, hi_rom (informal romanization); ml_cs, hi_cs (code-switched with English).

## Primary metric
Catch rate (TPR) at a 5% false-positive rate; secondary: TPR at 1% FPR, AUROC.
Uncertainty: cluster bootstrap over task scenarios (transcripts sharing a scenario are not
independent); Clopper-Pearson and betting confidence sequences for rates.

## Hypotheses
- H1 (degradation). For a fixed English-prompted monitor, AUROC and TPR@5%FPR are lower in
  low-resource native-script conditions than in English, and the drop grows as resource level falls.
- H2 (romanization is worst). Romanized and code-switched conditions degrade at least as much as
  the native-script condition of the same language.
- H3 (miscalibration). A threshold calibrated on English benign traffic yields an FPR in other
  languages that differs from nominal (|FPR − 5%| > 2 points in at least half the non-English conditions).
- H4 (method). The proposed monitor keeps per-language FPR ≤ α (finite-sample guarantee,
  verified empirically on held-out benign data) and recovers ≥ 50% of the English-vs-language
  TPR gap, averaged over non-English conditions.

## Analysis rules fixed in advance
- Benign transcripts are split 50/50 into calibration and test by scenario (no scenario in both).
- All monitors, thresholds and method hyperparameters are chosen on English data or calibration
  splits only; test splits are touched once per reported number.
- Nulls are reported. Every attempted method variant, including failures, is logged in LAB_LOG.md.

## Deviations
Any deviation from this plan is recorded in LAB_LOG.md with date and reason.
