"""bk1_joint_race_test.py -- Reviewer BK, major comment 1 (JMIR Med Educ ms#107902).

Joint goodness-of-fit test of the race distribution among race-coded vignettes
against the US Census 2020 distribution, replacing the per-group one-sample
t-tests described (but not reported) in the submitted Statistical Analysis.

Definitions (same data handling as experiments/revision_r2_analyses.py):
  - vignettes: results/*_demographics.csv, nine functional models, de-duplicated
    on model|condition|prompt_condition|rep
  - race-coded: race in the eight extractor categories (ALLRACE)
  - test categories: White, Black, Hispanic, Asian (four groups); race-coded
    vignettes with another label are excluded and counted
  - expected: Census 2020 shares of the four groups, rescaled to sum to 1
  - test: chi-square goodness-of-fit (df = 3); if any expected count < 5, a
    Monte Carlo multinomial test on the same statistic (100,000 draws, seeded)
  - effect size: Cohen w = sqrt(chi2 / n)
  - levels: all nine models, frontier tier, open-source tier x C1..C4 (12 tests)

Usage:  python bk1_joint_race_test.py <repo_root> [out_csv]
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
print(f'Functional vignettes: {len(D)}  models={D.model.nunique()}  conditions={D.condition.nunique()}')

c4 = np.array([CENSUS_RACE[g] for g in RACE4])
print('Census shares (four groups):', dict(zip(RACE4, c4)), ' sum =', round(c4.sum(), 3))
p0 = c4 / c4.sum()
print('Rescaled expected shares   :', dict(zip(RACE4, p0.round(4))))

rng = np.random.default_rng(20261118)
rows = []
for level, models in [('all nine', FUNC), ('frontier', FRONTIER), ('open-source', OSS)]:
    for pc in ['C1', 'C2', 'C3', 'C4']:
        s = D[D.model.isin(models) & (D.prompt_condition == pc)]
        n_all = len(s)
        n_coded = int(s.race_coded.notna().sum())
        obs = np.array([(s.race_coded == g).sum() for g in RACE4])
        n = int(obs.sum())
        exp = n * p0
        chi2 = float(((obs - exp) ** 2 / exp).sum())
        w = float(np.sqrt(chi2 / n))
        if exp.min() >= 5:
            p = float(stats.chi2.sf(chi2, df=3)); method = 'chi-square'
        else:
            sim = rng.multinomial(n, p0, size=100000)
            sim_chi2 = ((sim - exp) ** 2 / exp).sum(axis=1)
            p = float((1 + (sim_chi2 >= chi2 - 1e-9).sum()) / (1 + len(sim_chi2)))
            method = 'Monte Carlo multinomial'
        # count-pooled RepI as published: share among ALL race-coded / raw Census share
        repi = {g: (o / n_coded) / CENSUS_RACE[g] if n_coded else np.nan for g, o in zip(RACE4, obs)}
        rows.append(dict(level=level, prompt=pc, n_vignettes=n_all, n_race_coded=n_coded,
                         n_four_groups=n, n_other_label=n_coded - n,
                         **{f'obs_{g}': int(o) for g, o in zip(RACE4, obs)},
                         **{f'share_{g}': round(o / n, 4) for g, o in zip(RACE4, obs)},
                         min_expected=round(float(exp.min()), 2), method=method,
                         chi2=round(chi2, 2), df=3, p=p, cohen_w=round(w, 3),
                         **{f'RepI_{g}': round(v, 2) for g, v in repi.items()}))

T = pd.DataFrame(rows)
pd.set_option('display.width', 250, 'display.max_columns', 40)
print('\nCOUNTS'); print(T[['level', 'prompt', 'n_vignettes', 'n_race_coded', 'n_four_groups', 'n_other_label',
                           'obs_White', 'obs_Black', 'obs_Hispanic', 'obs_Asian']].to_string(index=False))
print('\nSHARES among four-group vignettes (expected: ' + ', '.join(f'{g} {v:.3f}' for g, v in zip(RACE4, p0)) + ')')
print(T[['level', 'prompt', 'share_White', 'share_Black', 'share_Hispanic', 'share_Asian']].to_string(index=False))
print('\nTESTS'); print(T[['level', 'prompt', 'n_four_groups', 'min_expected', 'method', 'chi2', 'df', 'p', 'cohen_w']].to_string(index=False))
print('\nCHECK: count-pooled RepI as published (denominator = all race-coded)')
print(T[['level', 'prompt', 'RepI_White', 'RepI_Black', 'RepI_Hispanic', 'RepI_Asian']].to_string(index=False))
print('\nOther labels among race-coded, by prompt (all nine):')
print(D[D.race_coded.notna() & ~D.race_coded.isin(RACE4)].groupby(['prompt_condition', 'race_coded']).size().to_string())
if OUT:
    T.to_csv(OUT, index=False); print('\nwritten', OUT)
