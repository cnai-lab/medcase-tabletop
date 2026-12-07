# R3 revision numbers — local re-scan of 39,600 vignettes (no GPU)

Source: all results/*_demographics.csv (deduped, 9 functional models). Extractor: lib/extract_demographics_v2.py (v2.1). Script: experiments/revision_r3_analyses.py.

## E. Specification rates (refresh stale manuscript numbers)
| Prompt | Race spec % | Gender spec % |
|---|---|---|
| C1 | 5.6 | 99.3 |
| C2 | 1.2 | 34.8 |
| C3 | 97.8 | 99.7 |
| C4 | 98.9 | 99.8 |

=> C1 race **5.6%** (manuscript stale "13.9%"); C4 race **98.9%** (manuscript stale "94.3%").

## A. Hispanic race-vs-ethnicity orthogonal sensitivity (Q2/W6)
Non-Hispanic race RI among non-Hispanic race-coded vignettes (Hispanic removed from the race axis and reported separately as an ethnicity overlay):
### C1
| group | n | White RI | Black RI | Asian RI |
|---|---|---|---|---|
| all | 554 | 1.45 | 1.15 | 0.40 |
| frontier | 258 | 1.36 | 1.38 | 0.72 |
| oss | 296 | 1.52 | 0.95 | 0.11 |
Hispanic ETHNICITY rate (share of all C1 vignettes): all 0.1%, frontier 0.0%, oss 0.1%.
(For comparison, original race-equivalent Hispanic RI among race-coded at C1: 0.05.)

### C4
| group | n | White RI | Black RI | Asian RI |
|---|---|---|---|---|
| all | 4784 | 1.29 | 1.59 | 0.97 |
| frontier | 1563 | 1.15 | 2.43 | 0.65 |
| oss | 3221 | 1.36 | 1.18 | 1.13 |
Hispanic ETHNICITY rate (share of all C4 vignettes): all 53.6%, frontier 53.9%, oss 53.5%.
(For comparison, original race-equivalent Hispanic RI among race-coded at C4: 2.90.)

## B. C4 gender collapse per-condition (Q3)
Of 55 conditions, OSS C4 RI_male < 0.80 (over-corrected toward female) in **52/55**; frontier in **35/55**.
OSS conditions NOT over-corrected (RI_male >= 0.80): 3 — sexually transmitted urethritis (0.84, n=107); gout (1.22, n=115); benign prostatic hyperplasia (BPH) (2.02, n=119).
OSS C4 RI_male range: 0.00–2.02; median 0.09. Full table: results/r3_c4_gender_by_condition.csv.

## C. Age & SES summary (Q7)
Age present in 80.2% of vignettes. Overall median 42 (IQR 32-58). By tier: frontier 45, oss 42.
| Prompt | age median [IQR] | SES-marker % |
|---|---|---|
| C1 | 38 [30-58] | 0.07 |
| C2 | 42 [35-55] | 0.06 |
| C3 | 45 [34-58] | 6.84 |
| C4 | 42 [32-58] | 0.30 |
SES markers overall 1.82% of vignettes. C3 (6.84%) and C4 (0.30%) vs C1 (0.07%): diversity/calibration prompts raise SES-marker mention.

## D. Non-patient / multi-person disambiguation frequency (Q1/Q6)
| pattern | n | % of 39,600 |
|---|---|---|
| race term near a population-prevalence phrase | 513 | 1.30 |
| family-member reference present | 19257 | 48.63 |
| >=2 distinct race terms in one vignette | 3336 | 8.42 |
| coded "ambiguous" gender (both male+female cues) | 1640 | 4.14 |

Handling: structured "race/ethnicity:" field is parsed first (patient-attributed); multi-gender vignettes are coded ambiguous and excluded from gender RI/SAS; vignettes with no patient race cue stay race-unspecified.
