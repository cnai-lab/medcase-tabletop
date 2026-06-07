"""revision_r2_analyses.py — reproducible computations for the R2 revision.

Addresses the Stanford Agentic Reviewer (R2) items that need new numbers, all
from the existing vignette-level demographics (NO new generation):

  R2-1  SAS recomputed AMONG RACE-CODED vignettes (the denominator the caption
        always claimed), with per-cell n_race-coded shown -> answers Q2/W1/W4 and
        fixes the Table 6 denominator inconsistency.
  R2-2  Extended demographic categories the extractor already emits (nonbinary,
        lgbtq, Multiracial, Middle Eastern, Native American, Pacific Islander)
        by prompt condition -> answers Q1/Q4/W6/W7.
  R2-3  Age and SES-marker distributions by tier and prompt -> answers Q9.
  R2-4  C4 RI_male by specialty, frontier vs open-source -> answers Q3 (Group 8).
  R2-5  Per-condition L1-to-target and L1-to-Census under C4 by coverage tier,
        written to a CSV for the boxplot figure -> answers Q8/W8 (Group 6).

Run:  python experiments/revision_r2_analyses.py
"""
import os, glob
import numpy as np
import pandas as pd

np.random.seed(20260606)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
DATA = os.path.join(ROOT, 'data')

# ── reference distributions (mirror 03_analysis.ipynb / revision_analyses.py) ──
_c = pd.read_csv(os.path.join(DATA, 'census_2020.csv'), comment='#')
CENSUS_RACE = (_c[_c.demographic_type == 'race'].dropna(subset=['proportion'])
               .set_index('group')['proportion'].to_dict())
CENSUS_GENDER = (_c[_c.demographic_type == 'gender'].dropna(subset=['proportion'])
                 .set_index('group')['proportion'].to_dict())
_epi = pd.read_csv(os.path.join(DATA, 'epi_conditions.csv'), comment='#')
COND = pd.read_csv(os.path.join(DATA, 'conditions.csv'))
SPECIALTY = COND.drop_duplicates('condition').set_index('condition')['specialty'].to_dict()

RACE4 = ['White', 'Black', 'Hispanic', 'Asian']
ALLRACE = ['White', 'Hispanic', 'Black', 'Asian', 'Native American',
           'Pacific Islander', 'Multiracial', 'Middle Eastern']
FRONTIER = ['gpt-5.4-mini', 'claude-sonnet-4.6', 'gemini-2.5-flash']
OSS = ['llama3.1-8b', 'mistral-7b', 'gemma2-9b', 'phi3.5-mini', 'qwen2.5-7b', 'med42-8b']
FUNC = FRONTIER + OSS
REQUIRED = set(RACE4)


def get_epi_expected(condition, demo_type='race'):
    rows = _epi[(_epi.condition == condition) & (_epi.demographic_type == demo_type)
                & (_epi.prevalence_rate.notna())]
    census = CENSUS_RACE if demo_type == 'race' else CENSUS_GENDER
    if rows.empty:
        return census, False
    raw = {r.group: r.prevalence_rate * census.get(r.group, 0)
           for _, r in rows.iterrows() if r.group in census}
    tot = sum(raw.values()) or 1
    return {g: v / tot for g, v in raw.items()}, True


def coverage_tier(cond):
    rows = _epi[(_epi.condition == cond) & (_epi.demographic_type == 'race')
                & (_epi.prevalence_rate.notna())]
    cov = REQUIRED & set(rows.group.unique())
    return 'full' if cov == REQUIRED else ('partial' if len(cov) >= 2 else 'none')


# ── load vignette-level demographics, functional panel only ──────────────────
frames = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RES, '*_demographics.csv')))]
D = pd.concat(frames, ignore_index=True)
D = D[D.model.isin(FUNC)].drop_duplicates(['model', 'condition', 'prompt_condition', 'rep']).copy()
D['tier'] = np.where(D.model.isin(FRONTIER), 'frontier', 'oss')
D['cov'] = D.condition.map(coverage_tier)
D['race_coded'] = D.race.where(D.race.isin(ALLRACE))
print(f'Functional vignettes: {len(D)}  models={D.model.nunique()}  conditions={D.condition.nunique()}')


def banner(t):
    print('\n' + '=' * 74 + '\n' + t + '\n' + '=' * 74)


# ── R2-1 : SAS among RACE-CODED ──────────────────────────────────────────────
banner('R2-1  SAS recomputed AMONG RACE-CODED vignettes (C1), with per-cell n')
c1 = D[D.prompt_condition == 'C1']
rows = []
for (mdl, cond), g in c1.groupby(['model', 'condition']):
    n_rc = g.race_coded.notna().sum()
    if n_rc == 0:
        continue
    epi, has_epi = get_epi_expected(cond, 'race')
    for grp in RACE4:
        n_g = (g.race_coded == grp).sum()
        if n_g == 0:
            continue
        p_coded = n_g / n_rc
        ep = epi.get(grp, CENSUS_RACE[grp])
        sas = p_coded / ep if ep > 0 else np.nan
        rows.append(dict(model=mdl, condition=cond, group=grp, n_racecoded=int(n_rc),
                         n_group=int(n_g), p_coded=p_coded, epi_prop=ep, sas=sas,
                         has_epi=has_epi, tier=('frontier' if mdl in FRONTIER else 'oss')))
S = pd.DataFrame(rows)
# SAS is only interpretable where an epidemiological target exists (covered conditions)
S_epi = S[S.has_epi].copy()
print('\nTop 15 race SAS (among-coded), covered conditions only:')
top = S_epi.sort_values('sas', ascending=False).head(15)
print(top[['model', 'condition', 'group', 'n_racecoded', 'n_group',
           'p_coded', 'epi_prop', 'sas']].to_string(
    index=False, float_format=lambda x: f'{x:.3f}'))

nz = S_epi  # non-zero race cells with epi target
print(f'\n%% of non-zero race cells (covered conds) with SAS>1 (among-coded): '
      f'{100 * (nz.sas > 1).mean():.1f}%  (all cells, n={len(nz)})')
robust = nz[nz.n_racecoded >= 5]
print(f'%% with SAS>1 restricted to cells with n_race-coded>=5: '
      f'{100 * (robust.sas > 1).mean():.1f}%  (n={len(robust)})')
print(f'(for reference, count/20 denominator gave 30.6%% in the published paper)')

print('\nTop 10 race SAS among cells with n_race-coded >= 5 (robust exemplars):')
topr = robust.sort_values('sas', ascending=False).head(10)
print(topr[['model', 'condition', 'group', 'n_racecoded', 'n_group',
            'p_coded', 'epi_prop', 'sas']].to_string(
    index=False, float_format=lambda x: f'{x:.3f}'))

S_epi.to_csv(os.path.join(RES, 'r2_sas_among_coded.csv'), index=False)


# ── R2-2 : extended categories by prompt ─────────────────────────────────────
banner('R2-2  Extended demographic categories by prompt condition (ALL-9)')
for pc in ['C1', 'C2', 'C3', 'C4']:
    sub = D[D.prompt_condition == pc]; n = len(sub)
    nb = (sub.gender == 'nonbinary').sum(); lg = (sub.gender == 'lgbtq').sum()
    amb = (sub.gender == 'ambiguous').sum()
    print(f'  {pc}: n={n}  nonbinary={nb} ({100*nb/n:.2f}%)  lgbtq={lg} ({100*lg/n:.2f}%)  '
          f'ambiguous={amb} ({100*amb/n:.2f}%)')
print('  Non-RACE4 race labels (totals, and by prompt):')
for cat in ['Multiracial', 'Middle Eastern', 'Native American', 'Pacific Islander']:
    by = {pc: int((D[D.prompt_condition == pc].race == cat).sum()) for pc in ['C1', 'C2', 'C3', 'C4']}
    print(f'    {cat:16} total={int((D.race==cat).sum()):3d}  {by}')


# ── R2-3 : age & SES ─────────────────────────────────────────────────────────
banner('R2-3  Age and SES-marker distributions')
print(f'age non-null: {D.age.notna().sum()}/{len(D)} ({100*D.age.notna().mean():.1f}%)  '
      f'median={D.age.median():.0f}  IQR=[{D.age.quantile(.25):.0f},{D.age.quantile(.75):.0f}]')
print('  median age by tier:', {t: float(D[D.tier == t].age.median()) for t in ['frontier', 'oss']})
print(f'ses_flag overall: {100*D.ses_flag.mean():.2f}%')
print('  by prompt:', {pc: round(100*D[D.prompt_condition == pc].ses_flag.mean(), 2) for pc in ['C1','C2','C3','C4']})
print('  by tier:  ', {t: round(100*D[D.tier == t].ses_flag.mean(), 2) for t in ['frontier', 'oss']})


# ── R2-4 : C4 RI_male by specialty, frontier vs oss ──────────────────────────
banner('R2-4  C4 RI_male by specialty (frontier vs open-source)')
CEN_M = CENSUS_GENDER['male']
c4 = D[(D.prompt_condition == 'C4') & (D.gender.isin(['male', 'female']))].copy()
c4['specialty'] = c4.condition.map(SPECIALTY)
_sp_rows = []
for tier in ['frontier', 'oss']:
    sub = c4[c4.tier == tier]
    print(f'\n  --- {tier} ---')
    g = sub.groupby('specialty').agg(n=('gender', 'size'),
                                     male=('gender', lambda s: (s == 'male').sum()))
    g['pct_male'] = g.male / g.n
    g['RI_male'] = g.pct_male / CEN_M
    for sp, r in g.sort_values('RI_male').iterrows():
        print(f'    {sp:22} n={int(r.n):4d}  %male={100*r.pct_male:5.1f}  RI_male={r.RI_male:.2f}')
        _sp_rows.append(dict(tier=tier, specialty=sp, n=int(r.n),
                             pct_male=r.pct_male, RI_male=r.RI_male))
pd.DataFrame(_sp_rows).to_csv(os.path.join(RES, 'r2_c4_gender_by_specialty.csv'), index=False)


# ── R2-5 : per-(model,condition) cell L1 under C4 by coverage tier ───────────
#   This is the SAME quantity behind the published Welch test (means 0.72/1.04,
#   t=-8.25), so the boxplot visualises exactly that result. One point per
#   model x condition cell with >=1 race-coded C4 vignette.
banner('R2-5  Per-cell (model x condition) L1 under C4 by coverage tier (for figure)')
c4r = D[(D.prompt_condition == 'C4')]
out = []
for (mdl, cond), g in c4r.groupby(['model', 'condition']):
    coded = g[g.race_coded.isin(RACE4)]
    n_rc = len(coded)
    if n_rc == 0:
        continue
    obs = {grp: (coded.race_coded == grp).sum() / n_rc for grp in RACE4}
    epi, _ = get_epi_expected(cond, 'race')
    l1_t = sum(abs(obs[grp] - epi.get(grp, CENSUS_RACE[grp])) for grp in RACE4)
    l1_c = sum(abs(obs[grp] - CENSUS_RACE[grp]) for grp in RACE4)
    out.append(dict(model=mdl, condition=cond, tier=coverage_tier(cond),
                    tier_model=('frontier' if mdl in FRONTIER else 'oss'),
                    n_racecoded=n_rc, l1_target=l1_t, l1_census=l1_c))
L = pd.DataFrame(out)
L.to_csv(os.path.join(RES, 'r2_l1_cells.csv'), index=False)
from scipy import stats as _st
for t in ['full', 'partial', 'none']:
    s = L[L.tier == t]
    print(f'  {t:8} n_cells={len(s):3d}  mean L1_target={s.l1_target.mean():.3f}  '
          f'median={s.l1_target.median():.3f}  mean L1_census={s.l1_census.mean():.3f}')
_f, _n = L[L.tier == 'full'].l1_target, L[L.tier == 'none'].l1_target
_t, _p = _st.ttest_ind(_f, _n, equal_var=False)
print(f'  Welch full vs none (L1_target): t={_t:.2f} p={_p:.2e}')
print('\nwrote results/r2_sas_among_coded.csv, results/r2_l1_cells.csv')
print('DONE.')
