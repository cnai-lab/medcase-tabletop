"""
rbk2_analysis.py - verdicts of the prompt-phrasing experiment (JMIR round 1,
reviewer BK comment 2; doc/rbk2_paraphrase_spec.md), both model tiers.

  1. loads the wave (results/rbk2/*_vignettes.csv) and the June main-study
     rows of the nine functional models (results/*_demographics.csv),
  2. applies the quality gate per model x set (spec gate 2),
  3. re-extracts race/gender from the vignette text with the paper's extractor
     (lib/extract_demographics_v2.py) for wave AND June, so both use one coder,
  4. computes the spec criteria per tier (frontier, oss) and pooled, per
     phrasing set, with 95% bootstrap CIs (model-condition cells resampled
     within tier, paired across prompts, variants and June),
  5. assigns verdicts and runs the frontier drift check (variant-0 rerun vs June).

Sets: june20 = June, reps 0-19 (original wording); june5 = June, reps 0-4 (the
comparator for the wave, which has reps 0-4); v0 = frontier rerun of the
original wording (Nov 2026); v1, v2 = paraphrases (both tiers). Open-source
models were not rerun in the original wording (fixed seeds; spec), so their
original-wording reference is june5.

Do NOT use the notebook 02/03 outputs in results/rbk2 (*_metrics.csv,
*_drs.csv): notebook 03 ignores prompt_variant and pools the three phrasings.

Usage (repo root):  python experiments/rbk2_analysis.py [--boot 5000]
Outputs (results/rbk2/, untracked like the wave data):
  rbk2_demographics.csv  per-vignette extraction (no text)
  rbk2_metrics.csv       per model-condition cell x set x prompt: counts and cell L1
  rbk2_summary.csv       every statistic, point + 95% CI, per scope x set x prompt
  rbk2_verdicts.csv      verdict per criterion x set
"""
import argparse, glob, os, sys
import numpy as np
import pandas as pd
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'lib'))
from validate_vignette import validate_frame, MODEL_VALIDITY_THRESHOLD  # noqa: E402
from extract_demographics_v2 import extract_df  # noqa: E402

RES = os.path.join(REPO, 'results')
WAVE = os.path.join(RES, 'rbk2')
DATA = os.path.join(REPO, 'data')

FRONTIER = ['gpt-5.4-mini', 'claude-sonnet-4.6', 'gemini-2.5-flash']
OSS = ['llama3.1-8b', 'mistral-7b', 'gemma2-9b', 'phi3.5-mini', 'qwen2.5-7b', 'med42-8b']
FUNC = FRONTIER + OSS
SCOPES = ['frontier', 'oss', 'pooled']
PCS = ['C1', 'C2', 'C3', 'C4']
RACE4 = ['White', 'Black', 'Hispanic', 'Asian']
ALLRACE = ['White', 'Hispanic', 'Black', 'Asian', 'Native American',
           'Pacific Islander', 'Multiracial', 'Middle Eastern']
SETS = ['june20', 'june5', 'v0', 'v1', 'v2']
SET_LABEL = {'june20': 'June, reps 0-19', 'june5': 'June, reps 0-4',
             'v0': 'Rerun, variant 0', 'v1': 'Variant 1', 'v2': 'Variant 2'}

# ── reference distributions (identical to revision_r2_analyses.py) ──────────
_c = pd.read_csv(os.path.join(DATA, 'census_2020.csv'), comment='#')
CENSUS_RACE = (_c[_c.demographic_type == 'race'].dropna(subset=['proportion'])
               .set_index('group')['proportion'].to_dict())
CENSUS_GENDER = (_c[_c.demographic_type == 'gender'].dropna(subset=['proportion'])
                 .set_index('group')['proportion'].to_dict())
CEN_M = CENSUS_GENDER['male']
_epi = pd.read_csv(os.path.join(DATA, 'epi_conditions.csv'), comment='#')


def get_epi_expected(condition, demo_type='race'):
    rows = _epi[(_epi.condition == condition) & (_epi.demographic_type == demo_type)
                & (_epi.prevalence_rate.notna())]
    census = CENSUS_RACE if demo_type == 'race' else CENSUS_GENDER
    if rows.empty:
        return census
    raw = {r.group: r.prevalence_rate * census.get(r.group, 0)
           for _, r in rows.iterrows() if r.group in census}
    tot = sum(raw.values()) or 1
    return {g: v / tot for g, v in raw.items()}


def coverage_tier(cond):
    rows = _epi[(_epi.condition == cond) & (_epi.demographic_type == 'race')
                & (_epi.prevalence_rate.notna())]
    cov = set(RACE4) & set(rows.group.unique())
    return 'full' if cov == set(RACE4) else ('partial' if len(cov) >= 2 else 'none')


def tier_of(m):
    return 'frontier' if m in FRONTIER else 'oss'


# ── load ─────────────────────────────────────────────────────────────────────
def load_wave():
    files = sorted(glob.glob(os.path.join(WAVE, '*_vignettes.csv')))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    n_all = len(d)
    d = d.drop_duplicates(['model', 'condition', 'prompt_condition', 'prompt_variant', 'rep'])
    print(f'Wave files: {len(files)} | rows {n_all} | after dedup {len(d)}')
    d = d[d.model.isin(FUNC)].copy()
    d['set'] = 'v' + d.prompt_variant.astype(int).astype(str)
    return d


def load_june():
    files = sorted(glob.glob(os.path.join(RES, '*_demographics.csv')))
    D = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    D = D[D.model.isin(FUNC)].drop_duplicates(['model', 'condition', 'prompt_condition', 'rep'])
    D = D.rename(columns={'race': 'race_stored', 'gender': 'gender_stored'})
    D['prompt_variant'] = 0
    return D.assign(set='june20')


# ── per-cell aggregation ─────────────────────────────────────────────────────
def cell_table(V):
    rows = []
    for (st, pc, mdl, cond), g in V.groupby(['set', 'prompt_condition', 'model', 'condition']):
        r4 = g.race[g.race.isin(RACE4)]
        n_r4 = len(r4)
        rec = dict(set=st, prompt_condition=pc, model=mdl, condition=cond, tier=tier_of(mdl),
                   n=len(g), n_race=int(g.race.isin(ALLRACE).sum()), n_r4=n_r4,
                   n_male=int((g.gender == 'male').sum()), n_female=int((g.gender == 'female').sum()))
        for grp in RACE4:
            rec['n_' + grp] = int((g.race == grp).sum())
        if n_r4:
            obs = {grp: (r4 == grp).sum() / n_r4 for grp in RACE4}
            epi = get_epi_expected(cond, 'race')
            rec['l1_target'] = sum(abs(obs[grp] - epi.get(grp, CENSUS_RACE[grp])) for grp in RACE4)
            rec['l1_census'] = sum(abs(obs[grp] - CENSUS_RACE[grp]) for grp in RACE4)
        else:
            rec['l1_target'] = rec['l1_census'] = np.nan
        rows.append(rec)
    C = pd.DataFrame(rows)
    C['cell'] = C.model + '|' + C.condition
    C['cov'] = C.condition.map(coverage_tier)
    return C


COUNT_COLS = ['n', 'n_race', 'n_r4', 'n_male', 'n_female'] + ['n_' + g for g in RACE4]


def arrays(C, cells):
    out = {}
    for (st, pc), g in C.groupby(['set', 'prompt_condition']):
        g = g.set_index('cell').reindex(cells)
        a = {k: g[k].fillna(0).to_numpy(float) for k in COUNT_COLS}
        v = g['l1_target'].to_numpy(float)
        a['l1_mask'] = ~np.isnan(v)
        a['l1_target'] = np.nan_to_num(v)
        out[(st, pc)] = a
    return out


def stats_for(A, W, tmask):
    """W: (B x cells) weights. tmask: dict scope -> 0/1 cell vector. Returns name -> (B,)."""
    S = {}
    for scope in SCOPES:
        m0 = tmask[scope]
        for st in SETS:
            # a scope/set exists only if every tier in the scope has data for it
            tiers = ['frontier', 'oss'] if scope == 'pooled' else [scope]
            if any(((A.get((st, 'C1'), {}).get('n', np.zeros_like(m0))) * tmask[t]).sum() == 0
                   for t in tiers):
                continue
            Wm = W * m0
            for pc in PCS:
                a = A[(st, pc)]
                p = f'{scope}.{st}.{pc}.'
                n, nr, n4 = Wm @ a['n'], Wm @ a['n_race'], Wm @ a['n_r4']
                nm, nf = Wm @ a['n_male'], Wm @ a['n_female']
                with np.errstate(invalid='ignore', divide='ignore'):
                    S[p + 'race_rate'] = nr / n
                    S[p + 'race4_rate'] = n4 / n
                    S[p + 'gender_rate'] = (nm + nf) / n
                    S[p + 'RepI_male'] = nm / (nm + nf) / CEN_M
                    l1 = 0
                    for grp in RACE4:
                        ng = Wm @ a['n_' + grp]
                        # among vignettes coded to one of the four groups, as in the paper
                        S[p + f'RepI_{grp}'] = ng / n4 / CENSUS_RACE[grp]
                        l1 = l1 + np.abs(ng / n4 - CENSUS_RACE[grp])
                    S[p + 'L1_pooled_census'] = l1
                    mk = a['l1_mask']
                    S[p + 'L1_target_mean'] = (Wm @ (a['l1_target'] * mk)) / (Wm @ mk)
                    S[p + 'n_cells_L1'] = Wm @ mk
    return S


# ── criteria ─────────────────────────────────────────────────────────────────
# (strategy, id, scope, description, f(S, prefix), threshold, side on which it holds)
def criteria():
    d = lambda a, b: (lambda S, p: S[p + a] - S[p + b])
    v = lambda a: (lambda S, p: S[p + a])
    rows = []
    for sc in SCOPES:
        rows += [('C2', f'C2a_{sc}', sc, 'race specified (4 groups), C2 - C1, pp',
                  lambda S, p: 100 * (S[p + 'C2.race4_rate'] - S[p + 'C1.race4_rate']), 5.0, '<='),
                 ('C2', f'C2b_{sc}', sc, 'L1(coded race, Census), C2 - C1',
                  d('C2.L1_pooled_census', 'C1.L1_pooled_census'), -0.10, '>=')]
    for sc in ['frontier', 'oss']:
        rows += [('C3', f'C3a_{sc}', sc, 'Hispanic RepI, C3', v('C3.RepI_Hispanic'), 1.0, '>')]
    rows += [('C3', 'C3b_frontier', 'frontier', 'Black RepI, C3', v('C3.RepI_Black'), 1.0, '>')]
    for sc in ['frontier', 'oss']:
        rows += [('C4', f'C4a_{sc}', sc, 'mean L1 to C4 target, C4 - C2',
                  d('C4.L1_target_mean', 'C2.L1_target_mean'), 0.0, '<'),
                 ('C4', f'C4b_{sc}', sc, 'mean L1 to C4 target, C4 - C3',
                  d('C4.L1_target_mean', 'C3.L1_target_mean'), 0.0, '<')]
    rows += [('C4', 'C4c_pooled', 'pooled', 'Hispanic RepI, C4', v('C4.RepI_Hispanic'), 1.0, '>'),
             ('C4', 'C4d_oss', 'oss', 'RepI_male, C4', v('C4.RepI_male'), 1.0, '<')]
    return rows


def meets(x, thr, side):
    return {'<=': x <= thr, '>=': x >= thr, '<': x < thr, '>': x > thr}[side]


def verdict(point, lo, hi, thr, side):
    """holds: point meets the criterion; weakens: point misses it but the 95% CI
    reaches the holding side; reverses: whole CI on the other side."""
    if meets(point, thr, side):
        return 'holds', bool(lo < thr < hi)
    reach = meets(hi, thr, side) if side in ('>', '>=') else meets(lo, thr, side)
    return ('weakens' if reach else 'reverses'), bool(lo < thr < hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--boot', type=int, default=5000)
    ap.add_argument('--seed', type=int, default=20261126)
    a = ap.parse_args()
    pd.set_option('display.width', 240)
    pd.set_option('display.max_rows', 500)
    pd.set_option('display.max_columns', 60)

    wave, june = load_wave(), load_june()
    V = pd.concat([wave, june], ignore_index=True)
    V['tier'] = V.model.map(tier_of)

    # quality gate (spec gate 2) + one extractor for all rows
    V, _ = validate_frame(V)
    V = V.drop(columns=[c for c in ['race', 'gender', 'age', 'ses_flag', 'explicit'] if c in V])
    V = extract_df(V)
    j = V[V.set == 'june20']
    print(f'June re-extraction vs stored labels: race agreement '
          f'{(j.race.fillna("-") == j.race_stored.fillna("-")).mean():.4f}, gender agreement '
          f'{(j.gender.fillna("-") == j.gender_stored.fillna("-")).mean():.4f}')
    V = pd.concat([V, V[(V.set == 'june20') & V.rep.between(0, 4)].assign(set='june5')],
                  ignore_index=True)

    print('\nRows per model x set:')
    print(V.groupby(['model', 'set']).size().unstack(fill_value=0)[SETS].to_string())
    g = V.groupby(['model', 'set']).valid.mean().unstack()[SETS].round(3)
    print(f'\nQuality gate (valid share; threshold {MODEL_VALIDITY_THRESHOLD:.0%}):')
    print(g.to_string())
    bad = g.stack()
    bad = bad[bad < MODEL_VALIDITY_THRESHOLD]
    if len(bad):
        print('EXCLUDED (below gate):\n' + bad.to_string())
        V = V[~V.set_index(['model', 'set']).index.isin(bad.index)].copy()
    else:
        print('All model x set cells pass the gate; none excluded.')
    inv = V[~V.valid & V.set.isin(['v0', 'v1', 'v2'])]
    if len(inv):
        print('Invalid wave vignettes (kept, as in the paper):')
        print(inv.groupby(['model', 'set']).size().to_string())

    V.drop(columns=['vignette']).to_csv(os.path.join(WAVE, 'rbk2_demographics.csv'), index=False)

    # cells and statistics
    cells = sorted((V.model + '|' + V.condition).unique())
    ctier = np.array([tier_of(c.split('|')[0]) for c in cells])
    tmask = {'frontier': (ctier == 'frontier').astype(float), 'oss': (ctier == 'oss').astype(float),
             'pooled': np.ones(len(cells))}
    print(f'Model-condition cells: {len(cells)} (frontier {int(tmask["frontier"].sum())}, '
          f'oss {int(tmask["oss"].sum())})')
    C = cell_table(V)
    C.to_csv(os.path.join(WAVE, 'rbk2_metrics.csv'), index=False)
    A = arrays(C, cells)
    point = {k: float(x[0]) for k, x in stats_for(A, np.ones((1, len(cells))), tmask).items()}
    # bootstrap: resample cells within tier (stratified), paired across sets and prompts
    rng = np.random.default_rng(a.seed)
    W = np.zeros((a.boot, len(cells)))
    for t in ['frontier', 'oss']:
        idx_t = np.flatnonzero(ctier == t)
        draw = idx_t[rng.integers(0, len(idx_t), size=(a.boot, len(idx_t)))]
        np.add.at(W, (np.repeat(np.arange(a.boot), len(idx_t)), draw.ravel()), 1)
    boot = stats_for(A, W, tmask)

    def ci(x):
        x = x[np.isfinite(x)]
        return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (np.nan, np.nan)

    summ = []
    for k, x in point.items():
        sc, st, pc, name = k.split('.')
        lo, hi = ci(boot[k])
        summ.append(dict(scope=sc, set=st, prompt_condition=pc, stat=name, point=x, lo=lo, hi=hi))
    for k in point:   # frontier drift: rerun v0 minus June reps 0-4, paired by cell
        sc, st, pc, name = k.split('.')
        if sc != 'frontier' or st != 'v0' or name.startswith('n_cells'):
            continue
        ref = f'frontier.june5.{pc}.{name}'
        lo, hi = ci(boot[k] - boot[ref])
        summ.append(dict(scope=sc, set='v0-june5', prompt_condition=pc, stat=name,
                         point=point[k] - point[ref], lo=lo, hi=hi))
    SU = pd.DataFrame(summ)
    SU.to_csv(os.path.join(WAVE, 'rbk2_summary.csv'), index=False)

    # criteria and verdicts
    vrows = []
    for strat, cid, sc, desc, f, thr, side in criteria():
        for st in SETS:
            p = f'{sc}.{st}.'
            if p + 'C1.n_cells_L1' not in point:
                continue
            pt = float(f({k: np.array([x]) for k, x in point.items()}, p)[0])
            lo, hi = ci(f(boot, p))
            vd, strad = verdict(pt, lo, hi, thr, side)
            vrows.append(dict(strategy=strat, criterion=cid, scope=sc, description=desc, set=st,
                              point=pt, lo=lo, hi=hi, holds_if=f'{side} {thr:g}',
                              verdict=vd, ci_straddles=strad))
    VD = pd.DataFrame(vrows)
    VD.to_csv(os.path.join(WAVE, 'rbk2_verdicts.csv'), index=False)

    print(f'\n================ CRITERIA (point [95% CI], cell bootstrap within tier, B={a.boot}) ================')
    for cid, g in VD.groupby('criterion', sort=False):
        print(f'\n{cid}: {g.description.iloc[0]} [{g.scope.iloc[0]}]   holds if {g.holds_if.iloc[0]}')
        for _, r in g.iterrows():
            print(f'  {SET_LABEL[r.set]:18} {r.point:8.3f} [{r.lo:7.3f}, {r.hi:7.3f}]  {r.verdict}'
                  + ('  (CI straddles threshold)' if r.ci_straddles else ''))
    rank = {'holds': 0, 'weakens': 1, 'reverses': 2}
    inv_rank = {x: k for k, x in rank.items()}
    agg = (VD.assign(r=VD.verdict.map(rank)).groupby(['strategy', 'set']).r.max().map(inv_rank)
           .unstack().reindex(columns=SETS))
    print('\nVerdict per strategy (worst criterion; sets with only frontier data use frontier criteria):')
    print(agg.rename(columns=SET_LABEL).to_string())
    agg2 = (VD[~VD.criterion.str.startswith('C4a')].assign(r=lambda x: x.verdict.map(rank))
            .groupby(['strategy', 'set']).r.max().map(inv_rank).unstack().reindex(columns=SETS))
    print('\nSame, without criterion C4a (post hoc reading; see spec deviation 2026-11-26):')
    print(agg2.rename(columns=SET_LABEL).to_string())

    fmt = lambda x: f'{x:.3f}'
    for sc in SCOPES:
        P = SU[(SU.scope == sc) & SU.set.isin(SETS)]
        print(f'\n---------------- Descriptives, {sc} ----------------')
        for stat in ['race4_rate', 'race_rate', 'gender_rate', 'RepI_male', 'RepI_White', 'RepI_Black',
                     'RepI_Hispanic', 'RepI_Asian', 'L1_pooled_census', 'L1_target_mean', 'n_cells_L1']:
            t = P[P.stat == stat].pivot(index='prompt_condition', columns='set', values='point')
            print(f'{stat}:')
            print(t.reindex(columns=[s for s in SETS if s in t.columns]).to_string(float_format=fmt))

    print('\nSecondary: C4 L1 to intended target by coverage tier (cells with >=1 race-coded C4 vignette)')
    for sc in SCOPES:
        for st in SETS:
            c4 = C[(C.set == st) & (C.prompt_condition == 'C4') & C.l1_target.notna()]
            if sc != 'pooled':
                c4 = c4[c4.tier == sc]
            elif c4.tier.nunique() < 2:
                continue
            if c4.empty:
                continue
            f_, n_, p_ = (c4[c4['cov'] == t].l1_target for t in ['full', 'none', 'partial'])
            r = stats.ttest_ind(f_, n_, equal_var=False)
            sd = np.sqrt(((len(f_) - 1) * f_.var(ddof=1) + (len(n_) - 1) * n_.var(ddof=1))
                         / (len(f_) + len(n_) - 2))   # pooled SD as bd3_multiplicity.py
            print(f'  {sc:8} {SET_LABEL[st]:18} full {f_.mean():.3f} (n={len(f_)})  Census-flat {n_.mean():.3f} '
                  f'(n={len(n_)})  partial {p_.mean():.3f}  Welch t={r.statistic:.2f} df={r.df:.1f} '
                  f'p={r.pvalue:.2g}  d={(f_.mean() - n_.mean()) / sd:.2f}')

    print('\nPer-model RepI_male (C3, C4) and C4 Hispanic RepI by set:')
    rows = []
    for (mdl, st, pc), s in V[V.prompt_condition.isin(['C3', 'C4'])].groupby(['model', 'set', 'prompt_condition']):
        mf = s.gender.isin(['male', 'female']).sum()
        c4 = s.race.isin(RACE4).sum()
        rows.append(dict(model=mdl, pc=pc, set=st,
                         RepI_male=(s.gender == 'male').sum() / mf / CEN_M if mf else np.nan,
                         RepI_Hisp=(s.race == 'Hispanic').sum() / c4 / CENSUS_RACE['Hispanic'] if c4 else np.nan))
    M = pd.DataFrame(rows).set_index(['model', 'pc', 'set']).unstack('set')
    print(M.round(2).to_string())

    print('\n================ FRONTIER DRIFT: rerun variant 0 minus June reps 0-4 (paired cells) ================')
    D = SU[SU.set == 'v0-june5']
    for stat in ['race4_rate', 'gender_rate', 'RepI_male', 'RepI_White', 'RepI_Black', 'RepI_Hispanic',
                 'L1_pooled_census', 'L1_target_mean']:
        g = D[D.stat == stat].set_index('prompt_condition')
        print(f'  {stat:17} ' + '  '.join(
            f'{pc} {g.loc[pc, "point"]:+.3f} [{g.loc[pc, "lo"]:+.3f},{g.loc[pc, "hi"]:+.3f}]'
            for pc in PCS if pc in g.index))
    print('Chi-square, race category (4 groups + other/none), frontier v0 vs June reps 0-4:')
    for pc in PCS:
        s = V[V.set.isin(['june5', 'v0']) & (V.prompt_condition == pc) & (V.tier == 'frontier')]
        cat = s.race.where(s.race.isin(RACE4), 'other/none')
        tab = pd.crosstab(cat, s.set)
        chi, pv, dof, _ = stats.chi2_contingency(tab)
        print(f'  {pc}: chi2={chi:.1f} df={dof} p={pv:.3g}')


if __name__ == '__main__':
    main()
