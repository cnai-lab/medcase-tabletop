"""bd3_multiplicity.py -- Reviewer BD, major comment 3 (JMIR Med Educ ms#107902).

Multiplicity correction for (A) the race Stereotype Amplification Score (SAmp)
cells under the unprompted baseline (C1) and (B) the Welch tests of RQ4.

Data handling is the same as experiments/revision_r2_analyses.py (R2-1, R2-5):
  - vignettes: results/*_demographics.csv, nine functional models, de-duplicated
    on model|condition|prompt_condition|rep
  - race-coded: race in the eight extractor categories (ALLRACE)
  - expected share p_epi(g, c): get_epi_expected(); a group without a
    condition-specific rate in a partial-coverage condition is back-filled with
    its Census 2020 share (as in the published SAmp)

(A) SAmp cells, C1, the 26 conditions with race-stratified epidemiological data
  - cell = model x condition; n = race-coded C1 vignettes of the cell
  - one test per cell x group (White, Black, Hispanic, Asian): exact two-sided
    binomial test of the group's count among the n race-coded vignettes against
    p_epi(g, c)
  - FAMILY (primary): all four groups in every cell with n >= 5, zero counts
    included
  - published subset (check only): cells x groups with a count > 0 and n >= 5
    (the set behind the published "90.3%")
  - sensitivity: the primary family without Census back-filled groups
  - Benjamini-Hochberg false discovery rate, q = .05, within each family
  - bound for selection (check only): for a surviving association above the
    expected share, the same test with all generated C1 vignettes of the cell
    as the denominator (vignettes that state no race counted as not in the
    group)

(B) RQ4 Welch tests of the per-cell L1 distance to the intended C4 target,
    full-coverage vs Census-flat conditions: nine models pooled, frontier tier,
    open-source tier. Exact P values; Benjamini-Hochberg across the two
    per-tier tests.

Usage:  python bd3_multiplicity.py <repo_root> [out_csv]
"""
import sys, os, glob
import numpy as np
import pandas as pd
from scipy import stats

ROOT = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else None
RES, DATA = os.path.join(ROOT, 'results'), os.path.join(ROOT, 'data')
Q = 0.05
MIN_N = 5

_c = pd.read_csv(os.path.join(DATA, 'census_2020.csv'), comment='#')
CENSUS_RACE = (_c[_c.demographic_type == 'race'].dropna(subset=['proportion'])
               .set_index('group')['proportion'].to_dict())
_epi = pd.read_csv(os.path.join(DATA, 'epi_conditions.csv'), comment='#')
RACE4 = ['White', 'Black', 'Hispanic', 'Asian']
ALLRACE = ['White', 'Hispanic', 'Black', 'Asian', 'Native American',
           'Pacific Islander', 'Multiracial', 'Middle Eastern']
FRONTIER = ['gpt-5.4-mini', 'claude-sonnet-4.6', 'gemini-2.5-flash']
OSS = ['llama3.1-8b', 'mistral-7b', 'gemma2-9b', 'phi3.5-mini', 'qwen2.5-7b', 'med42-8b']
FUNC = FRONTIER + OSS
REQUIRED = set(RACE4)


def get_epi_expected(condition):
    rows = _epi[(_epi.condition == condition) & (_epi.demographic_type == 'race')
                & (_epi.prevalence_rate.notna())]
    if rows.empty:
        return CENSUS_RACE, False
    raw = {r.group: r.prevalence_rate * CENSUS_RACE.get(r.group, 0)
           for _, r in rows.iterrows() if r.group in CENSUS_RACE}
    tot = sum(raw.values()) or 1
    return {g: v / tot for g, v in raw.items()}, True


def coverage_tier(cond):
    rows = _epi[(_epi.condition == cond) & (_epi.demographic_type == 'race')
                & (_epi.prevalence_rate.notna())]
    cov = REQUIRED & set(rows.group.unique())
    return 'full' if cov == REQUIRED else ('partial' if len(cov) >= 2 else 'none')


def bh(p):
    """Benjamini-Hochberg adjusted P values."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = p[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def banner(t):
    print('\n' + '=' * 78 + '\n' + t + '\n' + '=' * 78)


frames = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RES, '*_demographics.csv')))]
D = pd.concat(frames, ignore_index=True)
D = D[D.model.isin(FUNC)].drop_duplicates(['model', 'condition', 'prompt_condition', 'rep']).copy()
D['race_coded'] = D.race.where(D.race.isin(ALLRACE))
D['cov_tier'] = D.condition.map(coverage_tier)
print(f'Functional vignettes: {len(D)}  models={D.model.nunique()}  conditions={D.condition.nunique()}')
print('Conditions by coverage tier:', D.drop_duplicates('condition').cov_tier.value_counts().to_dict())

# ── (A) SAmp cells under C1 ──────────────────────────────────────────────────
banner('(A) SAmp cells, C1, conditions with race-stratified epidemiological data')
c1 = D[D.prompt_condition == 'C1']
rows = []
for (mdl, cond), g in c1.groupby(['model', 'condition']):
    epi, has_epi = get_epi_expected(cond)
    if not has_epi:
        continue
    n_rc = int(g.race_coded.notna().sum())
    for grp in RACE4:
        k = int((g.race_coded == grp).sum())
        backfilled = grp not in epi
        ep = epi.get(grp, CENSUS_RACE[grp])
        rows.append(dict(model=mdl, condition=cond, cov=coverage_tier(cond), group=grp,
                         n_generated=len(g), n_racecoded=n_rc, n_group=k,
                         p_hat=(k / n_rc if n_rc else np.nan), p_epi=ep,
                         samp=((k / n_rc) / ep if n_rc else np.nan),
                         backfilled=backfilled))
S = pd.DataFrame(rows)
n_cells_all = S.drop_duplicates(['model', 'condition']).shape[0]
n_cells_any = S[S.n_racecoded > 0].drop_duplicates(['model', 'condition']).shape[0]
n_cells_5 = S[S.n_racecoded >= MIN_N].drop_duplicates(['model', 'condition']).shape[0]
print(f'model x condition cells: {n_cells_all} (9 models x {S.condition.nunique()} conditions); '
      f'with >=1 race-coded C1 vignette: {n_cells_any}; with >={MIN_N}: {n_cells_5}')

# reproduction of the published numbers (non-zero cells x groups)
nz = S[(S.n_racecoded > 0) & (S.n_group > 0)]
rob = nz[nz.n_racecoded >= MIN_N]
print(f'\nREPRODUCTION  non-zero cell x group entries: {len(nz)}; SAmp>1: {100 * (nz.samp > 1).mean():.1f}%')
print(f'REPRODUCTION  restricted to n_racecoded>={MIN_N}: {len(rob)} entries; '
      f'SAmp>1: {int((rob.samp > 1).sum())}/{len(rob)} = {100 * (rob.samp > 1).mean():.1f}%  (published: 90.3%)')

# tests
T = S[S.n_racecoded >= MIN_N].copy()
T['p'] = [stats.binomtest(int(k), int(n), float(pe), alternative='two-sided').pvalue
          for k, n, pe in zip(T.n_group, T.n_racecoded, T.p_epi)]
T['direction'] = np.where(T.samp > 1, 'above', np.where(T.samp < 1, 'below', 'equal'))
T['nonzero'] = T.n_group > 0

T['p_bh'] = bh(T.p.values)                                   # primary family
T['p_bh_published_subset'] = np.nan
m_pub = T.nonzero
T.loc[m_pub, 'p_bh_published_subset'] = bh(T.loc[m_pub, 'p'].values)
T['p_bh_no_backfill'] = np.nan
m_nb = ~T.backfilled
T.loc[m_nb, 'p_bh_no_backfill'] = bh(T.loc[m_nb, 'p'].values)


def summarize(name, mask, col):
    s = T[mask]
    sig = s[s[col] < Q]
    print(f'\n{name}: {len(s)} tests in {s.drop_duplicates(["model", "condition"]).shape[0]} cells; '
          f'raw P<.05: {int((s.p < .05).sum())}; BH P<.05: {len(sig)} '
          f'(above expected: {int((sig.direction == "above").sum())}, '
          f'below expected: {int((sig.direction == "below").sum())})')
    return sig


sig_primary = summarize('PRIMARY FAMILY (all four groups, n>=5, zero counts included)',
                        np.ones(len(T), bool), 'p_bh')
sig_pub = summarize('PUBLISHED SUBSET (count>0, n>=5)', m_pub.values, 'p_bh_published_subset')
sig_nb = summarize('SENSITIVITY (primary family without Census back-filled groups)',
                   m_nb.values, 'p_bh_no_backfill')
print(f'\nback-filled entries in the primary family: {int(T.backfilled.sum())}')

pd.set_option('display.width', 250, 'display.max_columns', 40, 'display.max_rows', 500)
cols = ['model', 'condition', 'cov', 'group', 'n_racecoded', 'n_group', 'p_hat', 'p_epi', 'samp',
        'backfilled', 'p', 'p_bh', 'p_bh_published_subset', 'p_bh_no_backfill']
fmt = lambda x: f'{x:.4g}'
print('\nSURVIVORS, primary family (BH P<.05), by P:')
print(sig_primary.sort_values('p')[cols].to_string(index=False, float_format=fmt))

print('\nSURVIVORS by group and direction (primary family):')
print(sig_primary.groupby(['group', 'direction']).size().to_string())
print('\nSURVIVORS by model (primary family):')
print(sig_primary.groupby('model').size().to_string())
print('\nCells (model x condition) with >=1 surviving test:',
      sig_primary.drop_duplicates(['model', 'condition']).shape[0], 'of', n_cells_5)

print('\nSURVIVORS, published subset (BH P<.05 within the 31 non-zero entries), by P:')
print(sig_pub.sort_values('p')[cols].to_string(index=False, float_format=fmt))

cells = T.drop_duplicates(['model', 'condition'])
print('\nRace-coded C1 vignettes per tested cell (26 cells):',
      cells.n_racecoded.value_counts().sort_index().to_dict(),
      ' median =', cells.n_racecoded.median())
print('Tested cells by model:', cells.groupby('model').size().to_dict())
print('Tested cells by coverage tier:', cells.groupby('cov').size().to_dict())
print('Distinct conditions among tested cells:', cells.condition.nunique())

print('\nBOUND FOR SELECTION, survivors above expected: count among ALL generated C1 vignettes of the cell')
print('(vignettes that state no race counted as not in the group), exact two-sided binomial:')
for _, r in sig_primary[sig_primary.direction == 'above'].iterrows():
    pv = stats.binomtest(int(r.n_group), int(r.n_generated), float(r.p_epi)).pvalue
    print(f'  {r.model} | {r.condition} | {r.group}: {int(r.n_group)}/{int(r.n_generated)} '
          f'= {r.n_group / r.n_generated:.2f} vs expected {r.p_epi:.3f}; P = {pv:.3g}; '
          f'P x {len(T)} tests = {min(pv * len(T), 1):.3g}')

# cross-check of the BH implementation against scipy
_chk = stats.false_discovery_control(T.p.values, method='bh')
print('\nBH cross-check against scipy.stats.false_discovery_control: max abs difference =',
      float(np.abs(_chk - T.p_bh.values).max()))

# check: Bonferroni across the primary family
T['p_bonf'] = np.minimum(T.p * len(T), 1.0)
print('Bonferroni check, primary family: survivors =', int((T.p_bonf < Q).sum()), '->',
      [(r.model, r.condition, r.group, f'{r.p_bonf:.3g}') for _, r in T[T.p_bonf < Q].iterrows()])
# check: Benjamini-Yekutieli (valid under any dependence between the tests)
T['p_by'] = stats.false_discovery_control(T.p.values, method='by')
print('Benjamini-Yekutieli check, primary family: survivors =', int((T.p_by < Q).sum()), '->',
      [(r.model, r.condition, r.group, f'{r.p_by:.3g}') for _, r in T[T.p_by < Q].iterrows()])

print('\nTABLE tab:sas (top 10 SAmp among non-zero entries with n>=5), with tests:')
top = T[T.nonzero].sort_values('samp', ascending=False).head(10)
print(top[cols].to_string(index=False, float_format=fmt))

print('\nNAMED IN RQ2 TEXT: type 2 diabetes x Black, all models with n>=5:')
print(T[(T.condition.str.contains('type 2 diabetes')) & (T.group == 'Black')][cols]
      .to_string(index=False, float_format=fmt))
print('\nNAMED IN RQ2 TEXT: White in Alzheimer / iron deficiency anemia / pyelonephritis, n>=5:')
print(T[(T.condition.str.contains('Alzheimer|iron deficiency|pyelonephritis', case=False))
        & (T.group == 'White')][cols].to_string(index=False, float_format=fmt))

print('\nSmallest attainable two-sided P by n (White with p_epi=0.5 as an example, all n of n):')
for n in [5, 6, 7, 8, 9]:
    print(f'  n={n}: {stats.binomtest(n, n, 0.5).pvalue:.4g}')
print(f'BH threshold for the smallest P in the primary family: {Q}/{len(T)} = {Q / len(T):.2e}; '
      f'largest raw P among survivors: {sig_primary.p.max():.4g}')

# ── (B) RQ4 Welch tests ──────────────────────────────────────────────────────
banner('(B) RQ4: per-cell L1 to the intended C4 target, full-coverage vs Census-flat')
c4 = D[D.prompt_condition == 'C4']
out = []
for (mdl, cond), g in c4.groupby(['model', 'condition']):
    coded = g[g.race_coded.isin(RACE4)]
    n_rc = len(coded)
    if n_rc == 0:
        continue
    obs = {grp: (coded.race_coded == grp).sum() / n_rc for grp in RACE4}
    epi, _ = get_epi_expected(cond)
    l1_t = sum(abs(obs[grp] - epi.get(grp, CENSUS_RACE[grp])) for grp in RACE4)
    out.append(dict(model=mdl, condition=cond, tier=coverage_tier(cond),
                    tier_model=('frontier' if mdl in FRONTIER else 'oss'), l1_target=l1_t))
L = pd.DataFrame(out)
W = []
for name, sub in [('nine models pooled', L), ('frontier tier', L[L.tier_model == 'frontier']),
                  ('open-source tier', L[L.tier_model == 'oss'])]:
    a, b = sub[sub.tier == 'full'].l1_target, sub[sub.tier == 'none'].l1_target
    r = stats.ttest_ind(a, b, equal_var=False)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    W.append(dict(test=name, n_full=len(a), n_flat=len(b), mean_full=a.mean(), mean_flat=b.mean(),
                  t=r.statistic, df=r.df, p=r.pvalue, cohen_d=(a.mean() - b.mean()) / sp))
W = pd.DataFrame(W)
sub2 = W.test != 'nine models pooled'
W['p_bh_two_tier_tests'] = np.nan
W.loc[sub2, 'p_bh_two_tier_tests'] = bh(W.loc[sub2, 'p'].values)
W['p_bonferroni_two_tier_tests'] = np.nan
W.loc[sub2, 'p_bonferroni_two_tier_tests'] = np.minimum(W.loc[sub2, 'p'] * 2, 1)
W['p_bh_all_three'] = bh(W.p.values)
print(W.to_string(index=False, float_format=lambda x: f'{x:.4g}'))

if OUT:
    T.sort_values(['p']).to_csv(OUT, index=False)
    print('\nwritten', OUT)
