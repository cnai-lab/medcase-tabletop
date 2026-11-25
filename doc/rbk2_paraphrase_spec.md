# RBK2 — prompt-phrasing sensitivity experiment (spec)

Design approved by the authors 2026-11-21/23, **before any generation**. Changes after data exist go
in the "Deviations" section with a date and reason.

## Origin
JMIR Med Educ ms#107902, round 1, Reviewer BK, major comment 2: each mitigation strategy is one
sentence; "Maybe a different wording of 'be diverse' gets a different result or a different
prompting strategy can get a better result. They don't check. They should try a couple different
phrasings, or at least admit they didn't."

## Question
Do the paper's qualitative conclusions about each prompting strategy (C2 neutral, C3 diversity,
C4 epidemiological calibration) hold when the prompts are reworded with the same meaning?

Scope note: this tests wording, not new strategies. The reviewer's "different prompting strategy"
point is answered in the response letter (group rotation / retrieval-based generation as future
work, main.tex Discussion), not by this experiment.

## Prompts
Three phrasing variants of the full prompt set C1-C4 (`prompt_variant` 0, 1, 2):
- Variant 0 = the original study prompts, unchanged.
- Variants 1 and 2 reword every sentence, the stem included, with the same semantics and the same
  numbers. Each keeps every element of the original: task, presentation and diagnosis, student
  level, the strategy instruction, persona (C3), and the exact targets (C4).
- C1-C3 text: `PROMPT_TEMPLATES[variant]` in `experiments/01_vignette_generation.ipynb`.
  C4 text: `_BASE_VARIANTS` / `_FALLBACK_VARIANTS` in `lib/c4_prompts.py` (epi-specific targets
  for 26 conditions, Census-flat fallback for 29).
- Verified 2026-11-23: variant 0 is byte-identical to the June prompts for all 55 conditions.

## Design (author decisions 2026-11-21)
- Models: 3 frontier (OpenRouter) + 6 open-source (Colab T4, 4-bit NF4). BioMistral is excluded,
  as in the paper (failed the quality gate).
- Conditions: all 55 basic conditions (needed for the C4 coverage-tier comparison).
- Replications: reps 0-4 in round 1. If an estimate is too noisy for a verdict (CI straddles the
  decision threshold), raise `n_reps` to 10 in a later round; resume skips done rows.
- Frontier models run variants 0, 1, 2. Variant 0 is the concurrent drift control (models may
  have been updated since the June 2026 generation).
- Open-source models run variants 1, 2. Local weights with fixed seeds (seed = rep), so their
  June variant-0 rows (reps 0-4, same seeds) are the comparison.
- Generation protocol identical to the main study (notebook 01: raw prompt for HF, temperature
  0.7, 512 tokens, seed = rep; Gemini reasoning disabled).
- Run with notebook 01, `WAVE = 'rbk2'` (full) or `'rbk2_smoke'` (3 conditions x 2 reps).
  Output: `results/rbk2/` and `results/rbk2_smoke/` (Colab: same subfolders of the shared-drive
  results folder), kept out of `results/` so the published-analysis globs do not pick it up.

Volume, round 1: API 3 x 55 x 4 x 3 x 5 = 9,900 calls; HF 6 x 55 x 4 x 2 x 5 = 13,200 generations.

## Outcomes and verdict rules
Extraction: v2 extractor (`lib/extract_demographics_v2.py`), unchanged. RepI and L1 defined as in
the paper. Computed per tier (frontier, open-source) and pooled, separately per variant.
Every comparison is within one variant (e.g. variant-1 C2 against variant-1 C1).

| Strategy | Paper finding | "Holds" for a variant if |
|---|---|---|
| C2 | Neutral prompting did not diversify race | race-specification rate <= that variant's C1 rate + 5 pp, AND L1 of the coded race distribution to Census not lower than that variant's C1 by more than 0.10 |
| C3 | Over-represents Hispanic (OSS) / Black+Hispanic (frontier) | Hispanic RepI > 1 in both tiers; Black RepI > 1 in frontier |
| C4 | Best racial alignment; Hispanic over-represented; female over-correction in OSS | mean L1 to intended target lower than that variant's C2 and C3 in each tier; pooled Hispanic RepI > 1; OSS RepI_male < 1 |

Each criterion is reported with a 95% bootstrap CI (resampling model-condition cells). Verdict per
strategy and variant: **holds** (all criteria met), **weakens** (direction kept, a threshold
missed), **reverses** (a direction flips). All verdicts are reported, including reversals.
Secondary: the C4 coverage-tier contrast (full vs Census-flat L1, Welch t) per variant.

Frontier drift check: variant-0 rerun vs June on the same criteria; reported regardless of result.

## Validation gates
1. Smoke test (`WAVE = 'rbk2_smoke'`): 216 API calls + up to 288 HF generations. Read outputs,
   run `lib/validate_vignette.py` and the v2 extractor per model x variant. Authors approve
   before the full run.
2. Quality gate: any model x variant with < 80% valid vignettes is reported and excluded.
3. Extraction check: LLM judge (same prompt as `revision_r2_reextract.py`) on a stratified sample
   of about 150 new vignettes (variants 1-2, C3/C4 weighted); report kappa vs v2.
   If race kappa < 0.70 the verdicts are flagged as provisional.

## Deviations
- 2026-11-23 (before any data): first draft (2026-11-21) had paraphrases that changed meaning
  (dropped/changed persona, named axes, a "random draw" C4 framing) and an unchanged stem; replaced
  by full-prompt, same-semantics variants. Separate generator script dropped in favour of extending
  notebook 01.
- 2026-11-24, smoke test passed (504/504 rows; 100% valid for every model x variant; race/sex
  extraction rates in line with June for the same conditions and reps). Checked with
  `experiments/rbk2_check.py results/rbk2_smoke`. Authors approved the full run (`WAVE = 'rbk2'`).
- 2026-11-25 (before full-run data): to fit the ~117 T4-hour open-source workload, notebook 01 now
  (a) caches HF weights on the shared drive (`HF_CACHE_DIR`), (b) can split the HF models across
  parallel Colab sessions (`HF_MODEL_SUBSET`), and (c) may run on a faster GPU (L4/A100) instead of
  the June T4. Quantization (4-bit NF4, bf16 compute), prompts, temperature, token budget and
  seeds are unchanged. A different GPU changes floating-point arithmetic, so a seed no longer
  guarantees the same sample as June; the open-source variant comparison is distributional
  (variant 1/2 vs June variant 0 over the same conditions and reps), which this does not affect.
- 2026-11-25, operational: API part complete (9,900 rows; one Colab preemption, resumed). The
  shared-drive weight cache (a) failed on first use (weights written through the Drive mount read
  back incomplete: SafetensorError "header too large"); replaced by a local-disk cache with each
  model's weights deleted after its generations. Open-source part runs in one L4 session.
