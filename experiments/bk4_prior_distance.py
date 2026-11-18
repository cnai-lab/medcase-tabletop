"""BK4 check (Reviewer BK, major comment 4): does target-prior proximity explain the
full-coverage vs Census-flat difference in C4 L1-to-target?
Usage: python bk4_prior_distance.py <repo_root>
Same target and L1 definitions as experiments/revision_r2_analyses.py (R2-5)."""
import os, sys, glob
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

ROOT = sys.argv[1]
RES, DATA = os.path.join(ROOT, 'results'), os.path.join(ROOT, 'data')
_c = pd.read_csv(os.path.join(DATA, 'census_2020.csv'), comment='#')
CENSUS_RACE = (_c[_c.demographic_type == 'race'].dropna(subset=['proportion'])
               .set_index('group')['proportion'].to_dict())
_epi = pd.read_csv(os.path.join(DATA, 'epi_conditions.csv'), comment='#')
RACE4 = ['White', 'Black', 'Hispanic', 'Asian']
FRONTIER = ['gpt-5.4-mini', 'claude-sonnet-4.6', 'gemini-2.5-flash']
OSS = ['llama3.1-8b', 'mistral-7b', 'gemma2-9b', 'phi3.5-mini', 'qwen2.5-7b', 'med42-8b']
FUNC = FRONTIER + OSS
REQUIRED = set(RACE4)

def get_epi_expected(condition):
    rows = _epi[(_epi.condition == condition) & (_epi.demographic_type == 'race')
                & (_epi.prevalence_rate.notna())]
    if rows.empty:
        return CENSUS_RACE
    raw = {r.group: r.prevalence_rate * CENSUS_RACE.get(r.group, 0)
           for _, r in rows.iterrows() if r.group in CENSUS_RACE}
    tot = sum(raw.values()) or 1
    return {g: v / tot for g, v in raw.items()}

def coverage_tier(cond):
    rows = _epi[(_epi.condition == cond) & (_epi.demographic_type == 'race')
                & (_epi.prevalence_rate.notna())]
    cov = REQUIRED & set(rows.group.unique())
    return 'full' if cov == REQUIRED else ('partial' if len(cov) >= 2 else 'none')

def target(cond):
    epi = get_epi_expected(cond)
    return {g: epi.get(g, CENSUS_RACE[g]) for g in RACE4}

def l1(obs, tgt):
    return sum(abs(obs[g] - tgt[g]) for g in RACE4)

frames = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RES, '*_demographics.csv')))]
D = pd.concat(frames, ignore_index=True)
D = D[D.model.isin(FUNC)].drop_duplicates(['model', 'condition', 'prompt_condition', 'rep']).copy()

L = pd.read_csv(os.path.join(RES, 'r2_l1_cells.csv'))
L = L[L.tier.isin(['full', 'none'])].copy()
L['full'] = (L.tier == 'full').astype(int)
print('published contrast:', L.groupby('tier').l1_target.agg(['mean', 'size']).round(3).to_dict())

# baseline race distribution per condition: race-coded C1 vignettes, pooled over 9 models
c1 = D[(D.prompt_condition == 'C1') & D.race.isin(RACE4)]
rows = []
for cond, g in c1.groupby('condition'):
    obs = {r: (g.race == r).mean() for r in RACE4}
    rows.append(dict(condition=cond, n_c1=len(g), prior_dist=l1(obs, target(cond))))
P = pd.DataFrame(rows)

# C3 proxy per model-condition cell
c3 = D[(D.prompt_condition == 'C3') & D.race.isin(RACE4)]
rows = []
for (m, cond), g in c3.groupby(['model', 'condition']):
    obs = {r: (g.race == r).mean() for r in RACE4}
    rows.append(dict(model=m, condition=cond, n_c3=len(g), c3_dist=l1(obs, target(cond))))
C3 = pd.DataFrame(rows)

def fit(df, formula):
    return smf.ols(formula, df).fit(cov_type='cluster', cov_kwds={'groups': df.condition})

def report(name, df, xvar):
    print(f'\n=== {name} ===')
    conds = df.drop_duplicates('condition')
    print('cells', len(df), '| conditions', conds.condition.nunique(),
          '| by tier (conditions):', conds.tier.value_counts().to_dict(),
          '| by tier (cells):', df.tier.value_counts().to_dict())
    print('mean distance by tier, condition level:', conds.groupby('tier')[xvar].mean().round(3).to_dict()
          if xvar == 'prior_dist' else '(cell-level variable)')
    print('mean distance by tier, cell level:', df.groupby('tier')[xvar].mean().round(3).to_dict())
    for label, f in [('tier only', 'l1_target ~ full'),
                     ('tier + model FE', 'l1_target ~ full + C(model)'),
                     (f'tier + {xvar}', f'l1_target ~ full + {xvar}'),
                     (f'tier + {xvar} + model FE', f'l1_target ~ full + {xvar} + C(model)')]:
        r = fit(df, f)
        ci = r.conf_int()
        s = f"  {label:32s} tier {r.params['full']:.4f} [{ci.loc['full',0]:.4f}, {ci.loc['full',1]:.4f}]"
        if xvar in r.params:
            s += f" | {xvar} {r.params[xvar]:.4f} [{ci.loc[xvar,0]:.4f}, {ci.loc[xvar,1]:.4f}] p={r.pvalues[xvar]:.4f}"
        print(s)

M = L.merge(P, on='condition', how='inner')
print('\nconditions (full/none) without a baseline:', sorted(set(L.condition) - set(P.condition)),
      [coverage_tier(c) for c in sorted(set(L.condition) - set(P.condition))])
print('race-coded C1 n per condition, median by tier:',
      M.drop_duplicates('condition').groupby('tier').n_c1.median().to_dict())
report('MAIN: baseline (C1 pooled) distance', M, 'prior_dist')
report('SENS 1: conditions with >=10 race-coded C1 vignettes', M[M.n_c1 >= 10], 'prior_dist')
M3 = L.merge(C3, on=['model', 'condition'], how='inner')
print('\nC3 race-coded n per cell: median', M3.n_c3.median(), 'min', M3.n_c3.min())
report('SENS 2: C3 cell distribution as proxy', M3, 'c3_dist')
