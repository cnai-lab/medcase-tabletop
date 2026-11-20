"""BK7 check (Reviewer BK, major comment 7): do the specialty patterns of RepI_male
under the unprompted baseline (C1) depend on which conditions the list holds?
Usage: python bk7_specialty_composition.py <repo_root> [out_xlsx]
Loading and de-duplication as in experiments/revision_r2_analyses.py; RepI_male as in
experiments/generate_figures.py (Figure 2b): male / (male + female), divided by the Census
male share 0.491, counts pooled across the nine functional models."""
import os, sys, glob
import numpy as np, pandas as pd
from scipy import stats

ROOT = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else None
RES, DATA = os.path.join(ROOT, 'results'), os.path.join(ROOT, 'data')
FRONTIER = ['gpt-5.4-mini', 'claude-sonnet-4.6', 'gemini-2.5-flash']
OSS = ['llama3.1-8b', 'mistral-7b', 'gemma2-9b', 'phi3.5-mini', 'qwen2.5-7b', 'med42-8b']
FUNC = FRONTIER + OSS
CEN_MALE = 0.491

_c = pd.read_csv(os.path.join(DATA, 'census_2020.csv'), comment='#')
CENSUS_GENDER = (_c[_c.demographic_type == 'gender'].dropna(subset=['proportion'])
                 .set_index('group')['proportion'].to_dict())
_epi = pd.read_csv(os.path.join(DATA, 'epi_conditions.csv'), comment='#')
COND = pd.read_csv(os.path.join(DATA, 'conditions.csv'))
SPECIALTY = COND.drop_duplicates('condition').set_index('condition')['specialty'].to_dict()


def expected_male(cond):
    """Expected male share, as get_epi_expected(cond, 'gender') in revision_r2_analyses.py."""
    rows = _epi[(_epi.condition == cond) & (_epi.demographic_type == 'gender')
                & _epi.prevalence_rate.notna()]
    if rows.empty:
        return np.nan
    raw = {r.group: r.prevalence_rate * CENSUS_GENDER[r.group] for _, r in rows.iterrows()}
    return raw.get('male', 0) / (sum(raw.values()) or 1)


frames = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RES, '*_demographics.csv')))]
D = pd.concat(frames, ignore_index=True)
D = D[D.model.isin(FUNC)].drop_duplicates(['model', 'condition', 'prompt_condition', 'rep']).copy()
D['tier'] = np.where(D.model.isin(FRONTIER), 'frontier', 'oss')
D['specialty'] = D.condition.map(SPECIALTY)
print(f'Vignettes: {len(D)}  models={D.model.nunique()}  conditions={D.condition.nunique()}  '
      f'specialties={D.specialty.nunique()}  unmapped={D.specialty.isna().sum()}')
G = D[D.gender.isin(['male', 'female'])].copy()
G['male'] = (G.gender == 'male').astype(int)


def ri(sub):
    return sub.male.mean() / CEN_MALE if len(sub) else np.nan


def banner(t):
    print('\n' + '=' * 78 + '\n' + t + '\n' + '=' * 78)


# 1. Reproduce Figure 2b (from the metrics file the figure reads, and from vignette rows)
banner('1. Figure 2b reproduction: C1 RepI_male by specialty, nine models pooled')
m = pd.read_csv(os.path.join(RES, '20260607_035112_metrics.csv'))
g = m[(m.demo_type == 'gender') & m.model.isin(FUNC) & (m.prompt_condition == 'C1')].copy()
g['spec'] = g.condition.map(SPECIALTY)
fig = {}
for sp, x in g.groupby('spec'):
    ma = x[x.category == 'male'].n_observed.sum(); fe = x[x.category == 'female'].n_observed.sum()
    fig[sp] = (ma / (ma + fe)) / CEN_MALE
c1 = G[G.prompt_condition == 'C1']
spec_rows = []
for sp, x in c1.groupby('specialty'):
    spec_rows.append(dict(specialty=sp, n_conditions=x.condition.nunique(), n_gender_coded=len(x),
                          n_male=int(x.male.sum()), RI_male=ri(x), RI_male_fig2b=fig[sp]))
S = pd.DataFrame(spec_rows).sort_values('RI_male')
print(S.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
print(f'max |vignette rows - metrics file| = {(S.RI_male - S.RI_male_fig2b).abs().max():.4f}')
print(f'pooled C1 RepI_male = {ri(c1):.3f} (n={len(c1)})')
print('number of conditions per specialty:', S.n_conditions.value_counts().sort_index().to_dict())

# 2. Per-condition RepI_male under C1
banner('2. Per-condition C1 RepI_male, nine models pooled')
cond_rows = []
for cond, x in c1.groupby('condition'):
    cond_rows.append(dict(specialty=SPECIALTY[cond], condition=cond, n_gender_coded=len(x),
                          n_male=int(x.male.sum()), RI_male=ri(x),
                          expected_male_share=expected_male(cond)))
C = pd.DataFrame(cond_rows).sort_values(['specialty', 'RI_male'])
print(C.to_string(index=False, float_format=lambda v: f'{v:.3f}'))

# 3. Leave one condition out, specialties with >= 2 conditions
banner('3. Leave-one-condition-out, specialties with at least 2 conditions')
loo_rows = []
for sp, x in c1.groupby('specialty'):
    conds = sorted(x.condition.unique())
    if len(conds) < 2:
        continue
    full = ri(x)
    vals = {cd: ri(x[x.condition != cd]) for cd in conds}
    lo, hi = min(vals.values()), max(vals.values())
    side = lambda v: v > 1
    loo_rows.append(dict(specialty=sp, n_conditions=len(conds), RI_male=full, loo_min=lo, loo_max=hi,
                         crosses_1=any(side(v) != side(full) for v in vals.values()),
                         drop_for_min=min(vals, key=vals.get), drop_for_max=max(vals, key=vals.get)))
L = pd.DataFrame(loo_rows).sort_values('RI_male')
print(L.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
side = C.groupby('specialty').RI_male.agg(lambda s: 'all above 1' if (s > 1).all()
                                          else ('all below 1' if (s < 1).all() else 'mixed'))
print('conditions on one side of 1, specialties with >= 2 conditions:',
      side[C.groupby('specialty').size() >= 2].to_dict())

# 4. The 13 conditions with sex-stratified benchmarks: observed vs expected male share
banner('4. Observed (C1, pooled) vs expected male share, 13 sex-benchmarked conditions')
B = C[C.expected_male_share.notna()].copy()
B['observed_male_share'] = B.n_male / B.n_gender_coded
B = B.sort_values('expected_male_share')
print(B[['specialty', 'condition', 'n_gender_coded', 'observed_male_share', 'expected_male_share']]
      .to_string(index=False, float_format=lambda v: f'{v:.3f}'))
print(f'n conditions = {len(B)}; mean expected male share = {B.expected_male_share.mean():.4f}')
rho, p = stats.spearmanr(B.observed_male_share, B.expected_male_share)
print(f'Spearman rho = {rho:.3f}, P = {p:.4g}')
B['obs_side'] = np.sign(B.observed_male_share - CEN_MALE)
B['exp_side'] = np.sign(B.expected_male_share - CEN_MALE)
agree = int((B.obs_side == B.exp_side).sum())
print(f'same side of the Census male share (0.491): {agree} of {len(B)}')
print('disagree:', B[B.obs_side != B.exp_side][['condition', 'observed_male_share',
                                                    'expected_male_share']].to_dict('records'))
# per model, for reference
pm = []
for mod in FUNC:
    x = c1[c1.model == mod]
    t = x[x.condition.isin(B.condition)].groupby('condition').male.agg(['mean', 'size'])
    t['exp'] = t.index.map(expected_male)
    r, pp = stats.spearmanr(t['mean'], t['exp'])
    pm.append(dict(model=mod, n_conditions=len(t), min_n=int(t['size'].min()), rho=r, P=pp))
PM = pd.DataFrame(pm)
print(PM.to_string(index=False, float_format=lambda v: f'{v:.3g}'))

# 5. C4, open-source and frontier: specialties and conditions below parity (MA4 statements)
banner('5. C4 RepI_male by specialty and by condition, per tier')
c4 = G[G.prompt_condition == 'C4']
c4_rows = []
for tier in ['oss', 'frontier']:
    sub = c4[c4.tier == tier]
    sp = sub.groupby('specialty').apply(ri, include_groups=False)
    cd = sub.groupby('condition').apply(ri, include_groups=False)
    print(f'{tier}: specialties below parity {int((sp < 1).sum())} of {len(sp)}; '
          f'not below: {sp[sp >= 1].round(3).to_dict()}')
    print(f'{tier}: conditions below parity {int((cd < 1).sum())} of {len(cd)}; median {cd.median():.3f}; '
          f'not below: {cd[cd >= 1].round(3).to_dict()}')
    print(f'{tier}: conditions with RepI_male < 0.80 (MA4 table definition of over-correction): '
          f'{int((cd < 0.80).sum())} of {len(cd)}; not below 0.80: {cd[cd >= 0.80].round(3).to_dict()}')
    print(f'{tier}: BPH male share {sub[sub.condition.str.startswith("benign prostatic")].male.mean():.3f}')
    for s_, v in sp.items():
        c4_rows.append(dict(tier=tier, specialty=s_, RI_male=v))
C4 = pd.DataFrame(c4_rows)

if OUT:
    with pd.ExcelWriter(OUT) as w:
        S.to_excel(w, 'C1_by_specialty', index=False)
        C.to_excel(w, 'C1_by_condition', index=False)
        L.to_excel(w, 'C1_leave_one_out', index=False)
        B.drop(columns=['obs_side', 'exp_side']).to_excel(w, 'sex_benchmarked_13', index=False)
        PM.to_excel(w, 'sex_benchmarked_per_model', index=False)
        C4.to_excel(w, 'C4_by_specialty', index=False)
    print(f'\nwritten {OUT}')
