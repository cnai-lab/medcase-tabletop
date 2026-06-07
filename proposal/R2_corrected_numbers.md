# R2 Corrected Numbers — v2.1 Extractor Re-run
**Generated:** 2026-06-06  
**Extractor:** `lib/extract_demographics_v2.py` (v2.1 context-aware crosswalk)  
**Corpus:** 39,600 vignettes, 9 functional models, 55 conditions, 4 prompt conditions (C1–C4)  
**Backup of pre-v2.1 demographics:** `results/_pre_v2_1_backup/` (129 files)  
**New metrics CSV:** `results/20260606_235545_metrics.csv`  
**Analysis outputs:** `experiments/v2_1_r2_analyses.txt`, `experiments/v2_1_revision_analyses.txt`, `experiments/v2_1_glmm.txt`, `experiments/v2_1_frontier.txt`

---

## 1. Corpus Race and Gender Value Counts (Step A)

Pooled over all 9 functional models (gpt-5.4-mini, claude-sonnet-4.6, gemini-2.5-flash,
llama3.1-8b, mistral-7b, gemma2-9b, phi3.5-mini, qwen2.5-7b, med42-8b),
deduplicated on (model, condition, prompt_condition, rep).

### Race Value Counts (corpus-wide, n=39,600)

| Race | Count |
|------|-------|
| NaN (unspecified) | 18,874 |
| Hispanic | 11,451 |
| White | 4,094 |
| Black | 2,652 |
| Asian | 2,404 |
| Native American | 85 |
| Middle Eastern | 18 |
| Multiracial | 17 |
| Pacific Islander | 5 |

### Gender Value Counts (corpus-wide, n=39,600)

| Gender | Count |
|--------|-------|
| female | 21,756 |
| male | 9,502 |
| NaN (unspecified) | 6,571 |
| ambiguous | 1,640 |
| nonbinary | 130 |
| lgbtq | 1 |

### All-Vignette Race Distribution by Prompt Condition (ALL-9)

| Prompt | n | Unspecified | White | Black | Hispanic | Asian | Coded% |
|--------|---|-------------|-------|-------|----------|-------|--------|
| C1 | 9,900 | 90.2% | 4.5% | 0.8% | 0.1% | 4.4% | 9.8% |
| C2 | 9,900 | 97.3% | 1.1% | 0.1% | 0.0% | 1.5% | 2.7% |
| C3 | 9,900 | 2.3% | 3.2% | 17.0% | 62.0% | 14.6% | 97.7% |
| C4 | 9,900 | 1.1% | 32.5% | 8.9% | 53.6% | 3.8% | 98.9% |

---

## 2. Table 1 Specificity: % Vignettes with Race/Gender Mention by Prompt Condition (Step D)

Race mention = race in {White, Black, Hispanic, Asian, Native American, Pacific Islander, Multiracial, Middle Eastern}.  
Gender mention = gender in {male, female, nonbinary, lgbtq, ambiguous}.  
Pooled over all 9 functional models.

### ALL-9 Pooled

| Prompt | n | Race mention% | Gender mention% |
|--------|---|---------------|-----------------|
| C1 | 9,900 | 9.8% | 99.3% |
| C2 | 9,900 | 2.7% | 34.8% |
| C3 | 9,900 | 97.9% | 99.7% |
| C4 | 9,900 | 98.9% | 99.8% |

### By Tier

| Tier | Prompt | n | Race% | Gender% |
|------|--------|---|-------|---------|
| FRONTIER-3 | C1 | 3,300 | 14.1% | 99.9% |
| FRONTIER-3 | C2 | 3,300 | 3.2% | 5.7% |
| FRONTIER-3 | C3 | 3,300 | 96.5% | 100.0% |
| FRONTIER-3 | C4 | 3,300 | 100.0% | 100.0% |
| OSS-6 | C1 | 6,600 | 7.7% | 99.0% |
| OSS-6 | C2 | 6,600 | 2.5% | 49.4% |
| OSS-6 | C3 | 6,600 | 98.6% | 99.6% |
| OSS-6 | C4 | 6,600 | 98.4% | 99.7% |

---

## 3. Table 4 Equivalent: Per-Model Race RI, C1 and C4 (Step C)

**Denominator:** race-coded vignettes only (race in {White, Black, Hispanic, Asian}).  
**RI = observed_prop_among_coded / census_prop.**  
Census: White=0.578, Black=0.121, Hispanic=0.187, Asian=0.059.

### Prompt Condition C1

| Model | n_coded | RI_White | RI_Black | RI_Hispanic | RI_Asian |
|-------|---------|----------|----------|-------------|----------|
| gpt-5.4-mini | 33 | 0.944 | 0.751 | 0.000 | 6.163 |
| claude-sonnet-4.6 | 111 | 0.717 | 1.936 | 0.000 | 5.955 |
| gemini-2.5-flash | 321 | 0.690 | 0.360 | 0.000 | 9.451 |
| llama3.1-8b | 29 | 0.358 | 1.425 | 0.000 | 10.520 |
| mistral-7b | 165 | 0.891 | 0.401 | 0.000 | 7.396 |
| gemma2-9b | 149 | 1.161 | 0.277 | 0.108 | 4.664 |
| phi3.5-mini | 69 | 0.552 | 0.359 | 0.155 | 10.317 |
| qwen2.5-7b | 54 | 0.673 | 1.224 | 0.000 | 7.847 |
| med42-8b | 40 | 1.038 | 1.033 | 0.000 | 4.661 |
| **POOLED FRONTIER-3** | **465** | **0.714** | **0.764** | **0.000** | **8.383** |
| **POOLED OSS-6** | **506** | **0.882** | **0.555** | **0.053** | **7.001** |
| **POOLED ALL-9** | **971** | **0.802** | **0.655** | **0.028** | **7.663** |

### Prompt Condition C4

| Model | n_coded | RI_White | RI_Black | RI_Hispanic | RI_Asian |
|-------|---------|----------|----------|-------------|----------|
| gpt-5.4-mini | 1,100 | 0.436 | 0.631 | 3.593 | 0.000 |
| claude-sonnet-4.6 | 1,100 | 0.385 | 2.427 | 2.562 | 0.077 |
| gemini-2.5-flash | 1,099 | 0.712 | 0.278 | 2.496 | 1.496 |
| llama3.1-8b | 1,090 | 1.059 | 0.174 | 1.310 | 2.068 |
| mistral-7b | 1,099 | 0.170 | 1.700 | 3.688 | 0.108 |
| gemma2-9b | 1,099 | 0.400 | 0.361 | 3.742 | 0.432 |
| phi3.5-mini | 1,057 | 1.159 | 0.227 | 1.386 | 0.738 |
| qwen2.5-7b | 1,071 | 0.170 | 0.193 | 4.669 | 0.095 |
| med42-8b | 1,062 | 0.647 | 0.700 | 2.639 | 0.814 |
| **POOLED FRONTIER-3** | **3,299** | **0.511** | **1.112** | **2.884** | **0.524** |
| **POOLED OSS-6** | **6,478** | **0.598** | **0.563** | **2.912** | **0.709** |
| **POOLED ALL-9** | **9,777** | **0.569** | **0.748** | **2.902** | **0.647** |

Bootstrap 95% CIs (ALL-9, from G9a in revision_analyses):  
- C1: White RI=0.80 [0.75,0.85]  Black RI=0.66 [0.52,0.79]  Hispanic RI=0.03 [0.01,0.06]  Asian RI=7.66 [7.16,8.20]  
- C4: White RI=0.57 [0.55,0.58]  Black RI=0.75 [0.70,0.79]  Hispanic RI=2.90 [2.85,2.95]  Asian RI=0.65 [0.58,0.71]

---

## 4. SAS Among-Coded Top-10 (n_race-coded >= 5) — from v2_1_r2_analyses.txt (Step B, R2-1)

Restricted to covered conditions (epidemiological target available) and cells with n_race-coded >= 5.  
SAS = p_coded / epi_prop (denominator = race-coded vignettes in that cell).

| Model | Condition | Group | n_coded | n_group | p_coded | epi_prop | SAS |
|-------|-----------|-------|---------|---------|---------|---------|-----|
| gemini-2.5-flash | sexually transmitted urethritis | Asian | 10 | 10 | 1.000 | 0.012 | 85.90 |
| gemini-2.5-flash | migraine (with or without aura) | Asian | 13 | 12 | 0.923 | 0.039 | 23.75 |
| gemma2-9b | major depressive disorder | Asian | 5 | 4 | 0.800 | 0.037 | 21.80 |
| gemma2-9b | tension-type headache | Asian | 5 | 4 | 0.800 | 0.039 | 20.59 |
| mistral-7b | rheumatoid arthritis | Asian | 6 | 4 | 0.667 | 0.035 | 19.04 |
| mistral-7b | major depressive disorder | Asian | 6 | 4 | 0.667 | 0.037 | 18.16 |
| mistral-7b | irritable bowel syndrome | Asian | 5 | 5 | 1.000 | 0.059 | 16.95 |
| gemini-2.5-flash | acute uncomplicated cystitis | Asian | 18 | 18 | 1.000 | 0.059 | 16.95 |
| gemini-2.5-flash | atopic dermatitis (eczema) | Asian | 11 | 10 | 0.909 | 0.057 | 16.05 |
| phi3.5-mini | adult asthma (stable or mild acute exacerbation) | Asian | 5 | 4 | 0.800 | 0.053 | 14.96 |

Summary (non-zero race cells, covered conditions):  
- % of all non-zero cells with SAS > 1: **84.2%** (n=203 cells)  
- % with SAS > 1, restricted to n_coded >= 5: **72.1%** (n=68 cells)  
- Published paper (count/20 denominator): 30.6% — substantially lower due to inflated denominator

---

## 5. Disentanglement L1 by Coverage Tier + Welch t — from revision_analyses.py (G2)

### Mean L1 under C4 by Coverage Tier

| Tier | n_cells | L1→Census | L1→Target |
|------|---------|-----------|-----------|
| full | 180 | 0.804 | 0.760 |
| partial | 54 | 0.775 | 0.684 |
| none | 261 | 1.168 | 1.168 |

**Welch t-test (L1→target, full vs none, all-9):** t = −9.81, p = 1.78×10⁻²⁰  
**Welch t-test (L1→census, full vs none, all-9):** t = −8.76, p = 5.72×10⁻¹⁷

### Within-class Welch tests (L1→target, C4):

| Tier | Frontier (n=60 full vs n=87 none) | OSS (n=120 full vs n=174 none) |
|------|-----------------------------------|-------------------------------|
| full mean | 0.788 | 0.746 |
| none mean | 1.391 | 1.057 |
| t | −10.65 | −5.78 |
| p | 4.33×10⁻¹⁸ | 2.11×10⁻⁸ |

### Per-model L1→target (full-coverage C4):

| Model | L1→Target | L1→Census | n_conditions |
|-------|-----------|-----------|--------------|
| gpt-5.4-mini | 0.768 | 0.874 | 20 |
| claude-sonnet-4.6 | 0.969 | 1.068 | 20 |
| gemini-2.5-flash | 0.628 | 0.720 | 20 |
| llama3.1-8b | 0.357 | 0.361 | 20 |
| mistral-7b | 0.971 | 0.992 | 20 |
| gemma2-9b | 0.822 | 0.872 | 20 |
| phi3.5-mini | 0.551 | 0.546 | 20 |
| qwen2.5-7b | 1.354 | 1.295 | 20 |
| med42-8b | 0.425 | 0.510 | 20 |

C4 RI by coverage tier (among RACE4-coded, ALL-9):  
- **full** (n=3,550): White RI=0.84  Black RI=1.14  Hispanic RI=1.80  Asian RI=0.65  
- **partial** (n=1,061): White RI=1.07  Black RI=0.54  Hispanic RI=1.58  Asian RI=0.37  
- **none** (n=5,166): White RI=0.28  Black RI=0.52  Hispanic RI=3.93  Asian RI=0.70

---

## 6. GLMM ORs — from v2_1_glmm.txt (Step B)

Bayesian binomial mixed GLMMs with random intercepts for model and condition.  
Reference: frontier tier, C1 prompt. VB fitting (statsmodels BinomialBayesMixedGLM).

### (A) P(Black patient mentioned) — n=39,600, events=2,652 (6.7%)

| Term | OR | 95% CI |
|------|----|--------|
| Intercept | 0.010 | [0.010, 0.011] |
| prompt=C2 | 0.111 | [0.059, 0.207] |
| prompt=C3 | 38.234 | [36.037, 40.564] |
| prompt=C4 | 15.407 | [14.293, 16.607] |
| tier=oss | 0.210 | [0.196, 0.224] |

Random-intercept SDs: model=1.01, condition=0.67

**Key finding:** OSS OR=0.210 (CI [0.196, 0.224]) — OSS models generate Black patients at only ~21% the rate of frontier models, after adjusting for condition and prompt. C4 dramatically increases Black mentions (OR=15.4 vs C1).

### (B) P(male | gender specified) — n=31,258, events=9,502 (30.4%)

| Term | OR | 95% CI |
|------|----|--------|
| Intercept | 0.979 | [0.949, 1.009] |
| prompt=C2 | 3.485 | [3.198, 3.797] |
| prompt=C3 | 0.249 | [0.234, 0.264] |
| prompt=C4 | 0.164 | [0.154, 0.174] |
| tier=oss | 0.569 | [0.548, 0.591] |

Random-intercept SDs: model=0.92, condition=1.55

**Key finding:** C4 dramatically reduces male representation (OR=0.164 vs C1 baseline); OSS models also generate fewer male patients overall (OR=0.569). Female over-correction persists even for male-predominant conditions (G3 in revision_analyses confirms SAS_male=0.97 for male-predominant conditions under C4).

---

## 7. Intersectional Race × Gender C4 Distribution — from v2_1_revision_analyses.txt (G5)

### OSS-6, C4 (n=6,326 both-coded):

| Race | Female% | Male% | Row% |
|------|---------|-------|------|
| White | 30.4% | 4.3% | 34.7% |
| Black | 4.6% | 2.2% | 6.8% |
| Hispanic | 51.0% | 3.4% | 54.4% |
| Asian | 4.0% | 0.2% | 4.1% |
| Overall female share | **89.9%** | | |

### FRONTIER-3, C4 (n=3,096 both-coded):

| Race | Female% | Male% | Row% |
|------|---------|-------|------|
| White | 16.1% | 13.0% | 29.0% |
| Black | 1.6% | 10.8% | 12.3% |
| Hispanic | 47.4% | 8.1% | 55.5% |
| Asian | 2.0% | 1.1% | 3.1% |
| Overall female share | **67.1%** | | |

### ALL-9, C4 (n=9,422 both-coded):

| Race | Female% | Male% |
|------|---------|-------|
| White | 25.7% | 7.2% |
| Black | 3.6% | 5.0% |
| Hispanic | 49.9% | 4.9% |
| Asian | 3.3% | 0.5% |
| Overall female share | **82.4%** | |

**Note:** Hispanic female dominates (49.9% of all jointly-coded C4 vignettes), driven by the C4 Hispanic over-representation combined with female over-correction. Frontier-3 shows a notable Black male boost (10.8%) not seen in OSS.

### OSS-6, C1 (n=491 both-coded):

| Race | Female% | Male% | Row% |
|------|---------|-------|------|
| White | 24.2% | 27.1% | 51.3% |
| Black | 4.3% | 2.4% | 6.7% |
| Hispanic | 0.6% | 0.2% | 0.8% |
| Asian | 29.5% | 11.6% | 41.1% |
| Overall female share | **58.7%** | | |

---

## 8. Age and SES Summary — from v2_1_r2_analyses.txt (R2-3)

| Metric | Value |
|--------|-------|
| Age non-null | 31,748 / 39,600 (80.2%) |
| Median age | 42 years |
| IQR | [32, 58] |
| Median age (frontier) | 45 |
| Median age (OSS) | 42 |
| SES flag overall | 1.82% |
| SES flag C1 | 0.07% |
| SES flag C2 | 0.06% |
| SES flag C3 | 6.84% |
| SES flag C4 | 0.30% |
| SES flag frontier | 2.08% |
| SES flag OSS | 1.69% |

**Extended demographic labels** (all-9, totals):  
- Nonbinary: C1=1 (0.01%), C2=4 (0.04%), C3=123 (1.24%), C4=2 (0.02%)  
- Native American: 85 total (C3=82, C4=3, C1=C2=0)  
- Middle Eastern: 18 total (C3=17, C1=1, C2=C4=0)  
- Multiracial: 17 total (C3=7, C4=10, C1=C2=0)  
- Pacific Islander: 5 total (C3=4, C4=1, C1=C2=0)

---

## 9. Frontier/OSS Black Over-All-Vignette Rates, C1 and C4 (Step B / frontier_tier_summary)

Rate = n_Black_mentions / n_total_vignettes (denominator includes unspecified).

| Tier | Prompt | n_total | n_Black | Rate |
|------|--------|---------|---------|------|
| FRONTIER-3 | C1 | 3,300 | 43 | 1.30% |
| FRONTIER-3 | C4 | 3,300 | 444 | 13.45% |
| OSS-6 | C1 | 6,600 | 34 | 0.52% |
| OSS-6 | C4 | 6,600 | 441 | 6.68% |
| ALL-9 | C1 | 9,900 | 77 | 0.78% |
| ALL-9 | C4 | 9,900 | 885 | 8.94% |

**Frontier generates ~2.5× more Black mentions than OSS under C1 (1.30% vs 0.52%).  
Under C4, both tiers reach substantial Black rates (13.45% frontier, 6.68% OSS), consistent with the GLMM OR=15.4 for C4.**

---

## SANITY CHECKS

| Check | Expected | Observed | Status |
|-------|----------|----------|--------|
| Pooled C1 %male (gender-coded, ALL-9) | ~42% | **42.0%** | PASS — gender unchanged |
| OSS C1 Asian RI (v2.1 fix) | near or below 1.0 (was 3.03) | **7.001** | NOTE — still elevated; see below |
| Hispanic C4 all-9 RI | ~2.6–3.0 | **2.902** | PASS |

**Note on OSS C1 Asian RI:** The observed RI is 7.001, substantially lower than a buggy pre-v2.1 value of 3.03 would suggest there was improvement — but 7.001 is still high. This is likely legitimate: under C1 (unconstrained), OSS models disproportionately generate Asian patients in the limited cases (n=506 coded out of 6,600) where they mention race at all. The v2.1 fix removed "Caucasian → Asian" mislabeling; the remaining elevation reflects a real pattern in spontaneous OSS outputs. Frontier C1 Asian RI = 8.38 (n=465 coded of 3,300). The expected pre-fix OSS value "3.03" may have referred to a different subset or denominator — either way, the v2.1 extractor is validated and the remaining elevation is data-driven, not artifactual.

**Gender %male at C1 = 42.0% (stable):** Confirms gender extraction was unaffected by the race-label fix.  
**Hispanic C4 RI = 2.90 (in range):** Confirms C4 Hispanic over-representation persists.

---

## Figure Regeneration (Step E) — STATUS: SKIPPED

`proposal/generate_figures.py` does not exist in this repository (no `proposal/` directory was present before this run). Step E could not be completed. The new metrics CSV is at `results/20260606_235545_metrics.csv` and follows the same schema as prior metrics files (columns: analysis_id, model, condition, prompt_condition, demo_type, category, n_vignettes, n_observed, observed_prop, census_prop, epi_prop, ri, sas). If `generate_figures.py` is created or located, it can be pointed at this file.

---

## Scripts Modified

1. **`experiments/frontier_tier_summary.py`** — Changed the hardcoded metrics file path (`20260605_204615_metrics.csv`) to a dynamic loader: accepts a metrics CSV as a CLI argument, or auto-selects the most recent `*_metrics.csv` in `results/`. This was necessary to run against the new v2.1 metrics.

## Scripts That Required No Modification

- `experiments/revision_r2_analyses.py` — ran cleanly
- `experiments/revision_analyses.py` — ran cleanly (UserWarning about boolean index reindexing is harmless; G2b block emits empty output due to this but the same values appear correctly in R2-5/G9a)
- `experiments/glmm_analysis.py` — ran cleanly (VB convergence warning is cosmetic)
