# R2 Impact Report — corrected demographic extractor (v2)

**Trigger:** the reviewer-requested extractor validation (Q5) revealed that the
published naive **substring** extractor mislabels demographics:
- "Cauc**asian**" → **Asian** (348 of 1,029 Asian codes — 34%)
- "**white** blood cell / matter / coat" → **White**
- "**black** stool" / melena / "**black**ing out" → **Black** (minor)
- it also *missed* "Latino/Latina" and "African American" when the base word was absent.

**Fix:** `lib/extract_demographics_v2.py` — strips clinical/condition phrases,
parses the structured `race/ethnicity:` field when present, maps
synonyms/nationalities, uses word boundaries, handles "non-Hispanic".

## Validation against the LLM judge (n=546, reusing cached labels)
| | agreement | Cohen κ |
|---|---|---|
| Race, OLD substring | 0.696 | **0.624** |
| Race, **v2** | 0.844 | **0.806** |
| Gender, v2 | 0.925 | **0.846** |

v2 race confusion matrix is clean/diagonal-dominant. (The unbacked "human κ
0.82/0.87" in the paper is replaced by this reproducible LLM-judge validation.)

## Impact on headline findings

**1. Asian over-representation — ARTIFACT, must be removed.**
Asian mentioned over *all* C1 vignettes: **2.36% → 0.13%**. Among-coded C1 OSS
Asian RI **3.03 → 0.12**; all-9 **2.87 → 0.46**. The entire RQ2/Table 6 Asian
SAS story (Gemma/Mistral on HF/COPD) was driven by "Caucasian" + small-n.

**2. Frontier/open-source Black divide at baseline — ATTENUATED (but directional).**
Over all C1 vignettes, Black: frontier **1.30%** vs OSS **0.52%** (was 2.24% vs
0.27%). Among-coded C1 OSS Black RI **0.14 → 0.96**; frontier 1.81 → 1.87. The
dramatic ~8× gap shrinks to ~2.5×, and *both tiers rarely name race at baseline*.

**3. "OSS leaves Black absent even under C4" — WEAKENED.**
Black over all C4 vignettes: OSS **1.0% → 6.7%**; frontier 12.7% → 13.5%.

**4. Hispanic over-representation under C4 — SURVIVES (stronger).**
Hispanic over all C4 vignettes ≈ **53%** both tiers; among-coded RI all-9
**2.60 → 2.90**.

**5. Gender findings — UNCHANGED.** Gender extraction validated (κ 0.85): female
default, C4 collapse, frontier-resists, specialty-uniformity all stand.

**6. True race-specification rate.** C1 **13.9% → 4.9%**; C2 10.4% → 1.2%;
C3 57.5% → 91.8%; C4 94.2% → 98.6%. (Old over-counted C1/C2 via clinical "white";
under-counted C3 by missing Latino/African-American synonyms.)

## Still to recompute (once framing is decided)
- GLMM P(Black mentioned) tier OR (is the softened divide still significant?)
- SAS top cells on v2 Asian (most Asian SAS expected to vanish)
- Disentanglement L1 full-vs-flat (expected to survive — driven by Hispanic)
- RQ5 Med42 (its C1 Asian RI 1.98 was likely Caucasian too)
- All race tables/figures (Table 4, Fig 3), abstract, RQ1/RQ2.

## Reproducibility
`experiments/revision_r2_reextract.py` → `results/r2_reextract_v2.csv`,
`experiments/revision_r2_reextract_out.txt`.
