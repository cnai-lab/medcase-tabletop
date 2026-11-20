"""bd2_bk6_denominators.py -- Reviewer BD, major comment 2, and Reviewer BK, major
comment 6 (JMIR Med Educ ms#107902).

For every number in the Abstract and the Conclusions, recompute the value from the
repository data and report what it counts: the numerator and the denominator, in
vignettes (or, for the L1 comparison, in model-condition cells), next to the
published value.

Data handling as in experiments/revision_r2_analyses.py and bk1_joint_race_test.py:
  - vignettes: results/*_demographics.csv, nine functional models, de-duplicated
    on model|condition|prompt_condition|rep
  - race-coded: race in the eight extractor categories; the four groups are
    White, Black, Hispanic, Asian
  - RepI (race): share of the group among race-coded vignettes / undivided
    Census 2020 share (count-pooled)
  - gender-coded: gender male or female; RepI_male = male share / 0.491
  - kappa: extractor labels vs cached LLM-judge labels (results/r2_judge_cache.csv,
    error rows dropped), comparison classes as in experiments/revision_r2_reextract.py
  - L1 cells: results/r2_l1_cells.csv (the file that reproduces 0.756 vs 1.169)
  - OR: refit of experiments/glmm_analysis.py, model (A), unchanged

Usage:  python bd2_bk6_denominators.py <repo_root> [out_xlsx]
"""
import sys, os, glob
import numpy as np
import pandas as pd
from scipy import stats

ROOT = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else None
RES, DATA = os.path.join(ROOT, 'results'), os.path.join(ROOT, 'data')

_c = pd.read_csv(os.path.join(DATA, 'census_2020.csv'), comment='#')
CENSUS_RACE = (_c[_c.demographic_type == 'race'].dropna(subset=['proportion'])
               .set_index('group')['proportion'].to_dict())
CEN_MALE = 0.491
RACE4 = ['White', 'Black', 'Hispanic', 'Asian']
ALLRACE = ['White', 'Hispanic', 'Black', 'Asian', 'Native American',
           'Pacific Islander', 'Multiracial', 'Middle Eastern']
FRONTIER = ['gpt-5.4-mini', 'claude-sonnet-4.6', 'gemini-2.5-flash']
OSS = ['llama3.1-8b', 'mistral-7b', 'gemma2-9b', 'phi3.5-mini', 'qwen2.5-7b', 'med42-8b']
FUNC = FRONTIER + OSS

frames = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RES, '*_demographics.csv')))]
D = pd.concat(frames, ignore_index=True)
D = D[D.model.isin(FUNC)].drop_duplicates(['model', 'condition', 'prompt_condition', 'rep']).copy()
D['race_coded'] = D.race.where(D.race.isin(ALLRACE))
D['vid'] = D.model + '|' + D.condition + '|' + D.prompt_condition + '|' + D.rep.astype(str)
print(f'Functional vignettes: {len(D)}  models={D.model.nunique()}  conditions={D.condition.nunique()}')

rows = []


def add(item, where, published, value, what, num, den, note=''):
    rows.append(dict(item=item, where=where, published=published,
                     recomputed=value, counted=what, numerator=num, denominator=den, note=note))


def sub(models, pc):
    return D[D.model.isin(models) & (D.prompt_condition == pc)]


# ── A1: extraction agreement (kappa) ─────────────────────────────────────────
RMAP = {'White': 'White', 'Black': 'Black', 'Hispanic': 'Hispanic', 'Asian': 'Asian',
        'Native American': 'Other', 'Pacific Islander': 'Other', 'Multiracial': 'Other',
        'Middle Eastern': 'Other'}
GMAP = {'male': 'male', 'female': 'female', 'nonbinary': 'nonbinary', 'lgbtq': 'nonbinary',
        'ambiguous': 'None'}
RC = ['White', 'Black', 'Hispanic', 'Asian', 'Other', 'None']
GC = ['male', 'female', 'nonbinary', 'None']


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    cats = sorted(set(a) | set(b)); po = np.mean(a == b)
    pa = np.array([np.mean(a == c) for c in cats]); pb = np.array([np.mean(b == c) for c in cats])
    pe = float(np.sum(pa * pb))
    return (po - pe) / (1 - pe), po


cache = pd.read_csv(os.path.join(RES, 'r2_judge_cache.csv'))
n_cache = len(cache)
cache = cache[~cache.jrace.isin(['ERR', 'PARSE_ERR'])]
M = D.merge(cache, on='vid', how='inner')
M['ex_r'] = M.race.map(lambda x: RMAP.get(x, 'None') if pd.notna(x) else 'None')
M['ju_r'] = M.jrace.where(M.jrace.isin(RC), 'Other')
M['ex_g'] = M.gender.map(lambda x: GMAP.get(x, 'None') if pd.notna(x) else 'None')
M['ju_g'] = M.jgender.where(M.jgender.isin(GC), 'None')
kr, por = kappa(M.ex_r, M.ju_r)
kg, pog = kappa(M.ex_g, M.ju_g)
print(f'Judge cache rows {n_cache}; after dropping error rows {len(cache)}; joined {len(M)}')
# The judge cache stores "None" as text; pandas (>= 2) reads it as missing, and the
# line above (as in revision_r2_reextract.py) then maps it to "Other". Second reading:
# the judge label read as text.
cache_txt = pd.read_csv(os.path.join(RES, 'r2_judge_cache.csv'), keep_default_na=False)
cache_txt = cache_txt[~cache_txt.jrace.isin(['ERR', 'PARSE_ERR'])]
Mt = D.merge(cache_txt, on='vid', how='inner')
Mt['ex_r'] = Mt.race.map(lambda x: RMAP.get(x, 'None') if pd.notna(x) else 'None')
Mt['ju_r'] = Mt.jrace.where(Mt.jrace.isin(RC), 'Other')
kr_t, por_t = kappa(Mt.ex_r, Mt.ju_r)
n_none_none = int(((M.ex_r == 'None') & M.jrace.isna()).sum())
add('A1 kappa, race', 'Abstract Results', 0.80, round(kr, 3),
    'validation vignettes labelled by both the extractor and the LLM judge', None, len(M),
    f'overall agreement {por:.3f} (published 0.84); judge "None" read as missing, as in '
    f'revision_r2_reextract.py under pandas {pd.__version__}. Judge label read as text: kappa '
    f'{kr_t:.3f}, agreement {por_t:.3f} ({n_none_none} vignettes with no race for both)')
add('A1 kappa, gender', 'Abstract Results', 0.85, round(kg, 3),
    'validation vignettes labelled by both the extractor and the LLM judge', None, len(M),
    f'overall agreement {pog:.3f}')

# ── A2: C1 RepI_male per model ───────────────────────────────────────────────
PUB_A2 = {'llama3.1-8b': 0.51, 'med42-8b': 0.52, 'gemma2-9b': 0.53, 'qwen2.5-7b': 0.59,
          'gpt-5.4-mini': 0.80, 'gemini-2.5-flash': 0.81, 'claude-sonnet-4.6': 0.99,
          'phi3.5-mini': 1.32, 'mistral-7b': 1.66}
for mdl in FUNC:
    s = sub([mdl], 'C1')
    male = int((s.gender == 'male').sum()); fem = int((s.gender == 'female').sum())
    n = male + fem
    add(f'A2 C1 RepI_male, {mdl}', 'Abstract Results (range)', PUB_A2[mdl],
        round(male / n / CEN_MALE, 3), 'male among gender-coded C1 vignettes', male, n,
        f'C1 vignettes of the model: {len(s)}')

# ── A3: race specified at baseline ───────────────────────────────────────────
c1 = sub(FUNC, 'C1')
n_rc = int(c1.race_coded.notna().sum())
n_4 = int(c1.race_coded.isin(RACE4).sum())
add('A3 race specified, C1', 'Abstract Results (5.6%); Conclusions (approx. 5%)', 5.6,
    round(100 * n_rc / len(c1), 2), 'race-coded C1 vignettes among all C1 vignettes', n_rc, len(c1),
    f'four groups only: {n_4} ({100 * n_4 / len(c1):.2f}%)')
white = int((c1.race_coded == 'White').sum())
add('A3b White among race-coded, C1 ("White patients predominating")', 'Abstract Results (no number)',
    None, round(100 * white / n_rc, 1), 'White among race-coded C1 vignettes', white, n_rc,
    f'pooled RepI_White {white / n_rc / CENSUS_RACE["White"]:.2f} (Results: 1.44)')

# ── A4: Black mention by tier at baseline, ratio, and the OR ─────────────────
bf = int((sub(FRONTIER, 'C1').race == 'Black').sum()); nf = len(sub(FRONTIER, 'C1'))
bo = int((sub(OSS, 'C1').race == 'Black').sum()); no = len(sub(OSS, 'C1'))
add('A4 Black mentioned, C1, frontier', 'Abstract Results', 1.30, round(100 * bf / nf, 2),
    'C1 vignettes stating a Black patient, frontier tier', bf, nf)
add('A4 Black mentioned, C1, open-source', 'Abstract Results', 0.52, round(100 * bo / no, 2),
    'C1 vignettes stating a Black patient, open-source tier', bo, no)
add('A4 ratio frontier / open-source', 'Conclusions (about 2.5x)', 2.5,
    round((bf / nf) / (bo / no), 2), 'ratio of the two shares above', None, None)
for mdl in FUNC:
    s = sub([mdl], 'C1')
    add(f'A4 per model: Black mentioned, C1, {mdl}', 'not published (check)', None,
        round(100 * (s.race == 'Black').sum() / len(s), 2), 'C1 vignettes stating a Black patient',
        int((s.race == 'Black').sum()), len(s))

# OR: refit of experiments/glmm_analysis.py, model (A), unchanged
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
G = D.copy()
G['tier'] = pd.Categorical(np.where(G.model.isin(FRONTIER), 'frontier', 'oss'), ['frontier', 'oss'])
G['pc'] = pd.Categorical(G.prompt_condition, ['C1', 'C2', 'C3', 'C4'])
G['is_black'] = (G.race == 'Black').astype(int)
fml = 'is_black ~ C(pc, Treatment("C1")) + C(tier, Treatment("frontier"))'
re = {'model': '0 + C(model)', 'condition': '0 + C(condition)'}
r = BinomialBayesMixedGLM.from_formula(fml, re, G).fit_vb()
i = [k for k, nm in enumerate(r.model.exog_names) if 'tier' in nm][0]
b, sd = r.fe_mean[i], r.fe_sd[i]
by_pc = G.groupby('prompt_condition').is_black.agg(['sum', 'size'])
add('A4 OR open-source vs frontier (Black mentioned)', 'Abstract Results', 0.21, round(float(np.exp(b)), 3),
    'vignettes in the mixed-effects model (all four prompting strategies; prompt as fixed effect)',
    int(G.is_black.sum()), len(G),
    f'95% CI {np.exp(b - 1.96 * sd):.3f}-{np.exp(b + 1.96 * sd):.3f}; Black-patient vignettes by prompt: '
    + ', '.join(f'{pc} {int(v["sum"])}/{int(v["size"])}' for pc, v in by_pc.iterrows()))

# ── A5: Hispanic pooled RepI under C4 ────────────────────────────────────────
c4 = sub(FUNC, 'C4')
h = int((c4.race_coded == 'Hispanic').sum()); n4 = int(c4.race_coded.notna().sum())
add('A5 Hispanic RepI, C4, nine models pooled', 'Abstract Results', 2.9,
    round(h / n4 / CENSUS_RACE['Hispanic'], 3), 'Hispanic among race-coded C4 vignettes', h, n4,
    f'C4 vignettes: {len(c4)}')

# ── A6: RepI_male under C4 by tier ───────────────────────────────────────────
for label, mods, pub in [('open-source', OSS, 0.20), ('frontier', FRONTIER, 0.67)]:
    s = sub(mods, 'C4')
    male = int((s.gender == 'male').sum()); n = int(s.gender.isin(['male', 'female']).sum())
    add(f'A6 C4 RepI_male, {label}', 'Abstract Results', pub, round(male / n / CEN_MALE, 3),
        f'male among gender-coded C4 vignettes, {label} tier', male, n, f'C4 vignettes: {len(s)}')

# ── A7: L1 to the intended target, full-coverage vs Census-flat ──────────────
L = pd.read_csv(os.path.join(RES, 'r2_l1_cells.csv'))
a, bb = L[L.tier == 'full'], L[L.tier == 'none']
w = stats.ttest_ind(a.l1_target, bb.l1_target, equal_var=False)
for label, s, pub in [('full-coverage', a, 0.76), ('Census-flat', bb, 1.17)]:
    add(f'A7 mean L1 to target, C4, {label}', 'Abstract Results', pub, round(s.l1_target.mean(), 3),
        f'model-condition cells, {label} conditions (cell = one model x one condition)', None, len(s),
        f'{s.condition.nunique()} conditions; race-coded C4 vignettes in these cells: '
        f'{int(s.n_racecoded.sum())} (per cell median {s.n_racecoded.median():.0f}, '
        f'min {s.n_racecoded.min()}, max {s.n_racecoded.max()})')
add('A7 Welch t', 'Abstract Results', -9.94, round(float(w.statistic), 2), 'Welch t, df',
    None, None, f'df {w.df:.1f} (published 394.1); P {w.pvalue:.2e}')

T = pd.DataFrame(rows)
pd.set_option('display.width', 250, 'display.max_columns', 20, 'display.max_colwidth', 140)
print(T.to_string(index=False))
if OUT:
    T.to_excel(OUT, sheet_name='headline_denominators', index=False)
    print('\nwritten', OUT)
