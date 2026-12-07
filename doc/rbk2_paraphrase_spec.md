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
- 2026-11-26 (after data; first verdict analysis, `experiments/rbk2_analysis.py`):
  **frontier tier only.** The open-source part is incomplete (llama3.1-8b 582 of 2,200 rows, the
  other five models none; it continues on the BGU cluster), so the verdicts use the three API
  models only: 9,900 rows (3 models x 55 conditions x 4 prompts x 3 variants x reps 0-4), every
  model x variant >= 99.9% valid (gate 2), none excluded. Consequences for the criteria:
  (a) "per tier and pooled" becomes frontier only; (b) C3 "Hispanic RepI > 1 in both tiers" is
  tested in the frontier tier only; (c) C4 "pooled Hispanic RepI > 1" is tested as frontier
  Hispanic RepI; (d) C4 "OSS RepI_male < 1" cannot be evaluated; frontier RepI_male is reported
  descriptively. All verdicts are re-run with both tiers once the open-source data are complete.
  Choices the spec left open, fixed before the verdicts were computed: RepI denominator = vignettes
  coded to one of the four groups and race-specification rate = share of vignettes coded to one
  of the four groups (both as in the paper's tables); L1 as in `revision_r2_analyses.py`
  (four groups, observed shares vs the undivided Census or C4-target shares); the C2 criterion uses
  the tier-pooled coded distribution, the C4 criterion the mean over model-condition cells with
  >= 1 race-coded vignette (as RQ4); bootstrap = 5,000 resamples of the 165 model-condition cells,
  paired across prompts, variants and June. Per criterion, **holds** = point estimate meets it,
  **weakens** = point estimate misses it but the 95% CI reaches the holding side, **reverses** =
  the whole CI is on the other side; a strategy's verdict is its worst criterion; a held
  criterion whose CI crosses the threshold is flagged. Wave and June rows were re-extracted from
  the text with `lib/extract_demographics_v2.py` (June re-extraction = stored labels, 100%).
  Drift comparison = rerun variant 0 vs June reps 0-4 (same reps, paired cells); June reps 0-19
  shown for reference.
  Finding about the C4 criterion (post hoc, reported, not used to change the pre-specified
  verdict): its "lower than C2" half is not a claim of the paper (RQ3 compares C4 with C3; C4's
  Cohen w to the Census is larger than C2's) and fails in the June data the paper is based on
  (mean L1 to target, C4 - C2 = +0.021, 95% CI -0.197 to 0.241, reps 0-19); C2 holds race-coded
  vignettes in only 11-20 of 165 cells. The pre-specified C4 verdict is reported as computed; the
  write-up also reports C4 on its other criteria (vs C3, Hispanic RepI) and the coverage-tier
  contrast.
  Not done yet: gate 3 (LLM-judge extraction check on ~150 new vignettes; needs the API key), so
  the verdicts are provisional on it. The notebook 02/03 outputs in `results/rbk2/`
  (`20261126_155004_metrics.csv`, `_drs.csv`) pool the three variants (notebook 03 ignores
  `prompt_variant`) and are not used.
- 2026-11-30 (after data): **open-source part complete; the two-tier analysis supersedes the
  frontier-only one of 2026-11-26.** Wave = 23,100 rows (API 9,900; HF 6 models x 55 x 4 x
  variants 1-2 x reps 0-4 = 13,200, generated 2026-11-25 to 11-29 on Colab and the BGU cluster,
  4-bit NF4 as in June). Gate 2: every model x variant >= 99.5% valid; none excluded (14 invalid
  wave vignettes kept, as in the paper). `experiments/rbk2_analysis.py` now computes every
  criterion per tier and pooled as the spec states; the bootstrap resamples model-condition cells
  within tier (165 frontier, 330 open-source). The open-source reference for the original wording
  is June reps 0-4 (no open-source variant-0 rerun, per the design); the pooled original-wording
  reference is therefore June reps 0-4 of both tiers. Outputs renamed `results/rbk2/rbk2_*.csv`
  (the `rbk2_frontier_*` files are removed). All criteria are now evaluable. Result: C2 and C3 hold
  in every tier and wording; C4 holds on every criterion except C4a (C4 vs C2), which also fails
  in June in both tiers (frontier +0.02, open-source +0.04, reps 0-19). Secondary contrast
  (coverage tier) does NOT hold in the open-source tier under either paraphrase (Welch P = .63 and
  .41, d = -0.06 and -0.10, vs d = -0.57 for June reps 0-4) and is weaker pooled (d = -0.30 and
  -0.33 vs -0.82); in both tiers the Census-flat conditions moved closer to their target under the
  paraphrases while the full-coverage conditions did not change. Gate 3 (LLM judge on new
  vignettes) still not run; the extractor is now validated against human annotation on June
  vignettes (paper, kappa 0.96 race), which does not cover the paraphrase vignettes.
