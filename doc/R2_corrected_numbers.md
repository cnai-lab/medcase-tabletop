# R2 corrected numbers — v2.1 standard-dictionary extractor (FIXED)

Supersedes the earlier auto-generated version (which contained a "desi"→designated
regex bug, now fixed by a trailing word-boundary). Demographics re-extracted from
all 124 vignette files; 39,600 functional vignettes. Validation: race κ≈0.80,
gender κ≈0.85 vs LLM judge.

## Specification rates (Table 1), pooled 9 models
| Prompt | Gender | Race | (published) |
|---|---|---|---|
| C1 | 99.3% | **5.6%** | (95.3 / 13.9) |
| C2 | 34.8% | 1.2% | (33.4 / 10.4) |
| C3 | 99.7% | 97.8% | (89.8 / 57.8) |
| C4 | 99.8% | 98.9% | (96.1 / 94.3) |
Race spec at C1 was inflated by clinical "white"; C3/C4 rose as v2.1 catches Latino/African-American/national-origin synonyms.

## Pooled race RI, among race-coded (was Table 4 / abstract)
**C1:** frontier W1.37 B1.38 H0.00 A0.73 (n=257) · OSS W1.49 B0.93 H0.09 A0.11 (n=301) · all W1.44 B1.14 H0.05 A0.39 (n=558)
**C4:** frontier W0.54 B1.11 H2.88 A0.28 · OSS W0.62 B0.56 H2.91 A0.54 · all W0.59 B0.75 H**2.90** A0.45

## Robust, over ALL vignettes (denominator = all, sidesteps low spec rate)
| | Black | Asian | Hispanic | White |
|---|---|---|---|---|
| C1 frontier | 1.30% | 0.33% | 0.00% | 6.15% |
| C1 OSS | 0.52% | 0.03% | 0.08% | 3.94% |
| C4 frontier | 13.45% | 1.67% | 53.91% | 30.94% |
| C4 OSS | 6.68% | 3.12% | 53.44% | 34.89% |

## GLMM (random: model, condition)
- **P(Black mentioned):** OSS-vs-frontier OR **0.210** [0.196,0.224] (was 0.030); C3 OR 38.2; C4 OR 15.4; C2 0.11. → divide real & significant but **~5×, not ~33×**.
- **P(male|gender):** C4 OR **0.164** [0.154,0.174]; C3 0.249; OSS-vs-frontier 0.569; C2 3.485. → **unchanged** from published.

## Disentanglement (instruction vs accuracy) — SURVIVES, stronger
full L1→target **0.756** vs Census-flat **1.169**; Welch t=**-9.94**, p=6e-21 (was 0.72/1.04, t=-8.25).

## Gender — UNCHANGED (sanity passed exactly)
C1 all %male **42.0** (RI 0.86); C4 OSS RI_male **0.20**, frontier 0.67, all 0.36.

## RQ5 Med42 vs Llama (C4 race RI) — story changed
Llama C4: Black0.17 Hisp1.31 **Asian1.94** · Med42 C4: Black0.70 Hisp**2.64** Asian0.78.
→ Old "Med42 worsens Asian" is wrong; now Llama has the Asian over-shoot, Med42 the Hispanic. Mixed, not a clean "fine-tuning worsens" story.

## What this means for the manuscript
- **DROP:** Asian over-representation (RQ1/RQ2/SAS Table 6 Asian story) — it was the "Caucasian"→Asian artifact. Pooled Asian C1 now 0.39 (≤parity).
- **SOFTEN (major):** frontier/open-source Black divide. Not "OSS render Black invisible (RI 0.14)"; among race-coded Black is near census in BOTH tiers (OSS 0.93, frontier 1.38). Real divide is that frontier specifies race more and names Black ~2.5× more often in absolute terms (1.30% vs 0.52%; GLMM OR 0.21).
- **KEEP/STRENGTHEN:** gender (mostly female default), C4 gender collapse + cross-demographic interference (OSS vs frontier), Hispanic C4 over-representation (RI 2.90), neutral-framing failure, disentanglement, "race rarely specified at baseline (~5%)".
- **RECHECK:** SAS — with Asian gone, what amplification remains? RQ5 Med42 reframe.

## TODO
- Regenerate fig3 (race distribution) from corrected data (stale metrics CSV 20260606_235545 was built on buggy labels — delete/regenerate).
- Fill main.tex \pend{} validation paragraph with κ + confusion matrix.
