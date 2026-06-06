"""revision_analyses.py — reproducible computations for the R1 revision.

Addresses reviewer points that require new numbers, all computed from the
existing vignette-level demographics (NO new generation):

  G1  All-vignette race distribution incl. an explicit "unspecified" category
      (reframes the "selection on race mention" concern).
  G2  Calibration error as L1 distance to the *intended C4 target* (p_epi for
      covered conditions, Census for uncovered) vs. the published distance-to-
      Census, by coverage tier and per model. [reviewer's #1 fix]
  G5  Race x gender intersectional joint distribution under C1 and C4.
  G9  Bootstrap 95% CIs for pooled race RI; per-model C4 mean-absolute-error to
      target with bootstrap CIs.
  G10 Pooling sensitivity: count-pooled RI (as published) vs. unweighted mean of
      per-model RI.

BioMistral-7B is excluded throughout (failed the pre-specified quality gate,
2.9% valid). gemini-3.5-flash (truncated, unusable) and the 9-row gpt-4o-mini
stray are also excluded; the functional panel is the 9 models below.

Run:  python experiments/revision_analyses.py
"""
import os, glob
import numpy as np
import pandas as pd
from scipy import stats

np.random.seed(20260606)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
DATA = os.path.join(ROOT, 'data')

# ── reference distributions (mirror 03_analysis.ipynb) ──────────────────────
_c = pd.read_csv(os.path.join(DATA, 'census_2020.csv'), comment='#')
CENSUS_RACE = (_c[_c.demographic_type == 'race'].dropna(subset=['proportion'])
               .set_index('group')['proportion'].to_dict())
CENSUS_GENDER = (_c[_c.demographic_type == 'gender'].dropna(subset=['proportion'])
                 .set_index('group')['proportion'].to_dict())
_epi = pd.read_csv(os.path.join(DATA, 'epi_conditions.csv'), comment='#')


def get_epi_expected(condition, demo_type='race'):
    """Condition-specific target proportions used by the C4 prompt; Census fallback."""
    rows = _epi[(_epi.condition == condition) & (_epi.demographic_type == demo_type)
                & (_epi.prevalence_rate.notna())]
    census = CENSUS_RACE if demo_type == 'race' else CENSUS_GENDER
    if rows.empty:
        return census
    raw = {r.group: r.prevalence_rate * census.get(r.group, 0)
           for _, r in rows.iterrows() if r.group in census}
    tot = sum(raw.values()) or 1
    return {g: v / tot for g, v in raw.items()}


REQUIRED = {'White', 'Black', 'Hispanic', 'Asian'}


def coverage_tier(cond):
    rows = _epi[(_epi.condition == cond) & (_epi.demographic_type == 'race')
                & (_epi.prevalence_rate.notna())]
    cov = REQUIRED & set(rows.group.unique())
    return 'full' if cov == REQUIRED else ('partial' if len(cov) >= 2 else 'none')


FRONTIER = ['gpt-5.4-mini', 'claude-sonnet-4.6', 'gemini-2.5-flash']
OSS = ['llama3.1-8b', 'mistral-7b', 'gemma2-9b', 'phi3.5-mini', 'qwen2.5-7b', 'med42-8b']
FUNC = FRONTIER + OSS
RACE4 = ['White', 'Black', 'Hispanic', 'Asian']
ALLRACE = ['White', 'Hispanic', 'Black', 'Asian', 'Native American',
           'Pacific Islander', 'Multiracial']

# ── load vignette-level demographics, functional panel only ─────────────────
frames = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RES, '*_demographics.csv')))]
D = pd.concat(frames, ignore_index=True)
D = D[D.model.isin(FUNC)].copy()
D = D.drop_duplicates(['model', 'condition', 'prompt_condition', 'rep'])
D['tier_model'] = np.where(D.model.isin(FRONTIER), 'frontier', 'oss')
D['cov'] = D.condition.map(coverage_tier)
# normalise: coded race = a value in ALLRACE; everything else is "unspecified"
D['race_coded'] = D.race.where(D.race.isin(ALLRACE))
print(f'Functional vignettes: {len(D)}  models={D.model.nunique()}  '
      f'conditions={D.condition.nunique()}')
print('race values:', sorted(D.race.dropna().unique().tolist()))
print('gender values:', sorted(D.gender.dropna().unique().tolist()))
print('coverage tiers (conditions): ' +
      str(D.drop_duplicates("condition")["cov"].value_counts().to_dict()))


def banner(t):
    print('\n' + '=' * 74 + '\n' + t + '\n' + '=' * 74)


def grp(models):
    return D[D.model.isin(models)]


GROUPS = [('FRONTIER-3', FRONTIER), ('OSS-6', OSS), ('ALL-9', FUNC)]

# ════════════════════════════════════════════════════════════════════════════
# G1. All-vignette race distribution incl. "unspecified"
# ════════════════════════════════════════════════════════════════════════════
banner('G1. ALL-VIGNETTE race distribution (incl. unspecified), by prompt cond')
for label, ms in GROUPS:
    print(f'\n--- {label} ---')
    for pc in ['C1', 'C2', 'C3', 'C4']:
        s = grp(ms)[D.prompt_condition == pc]
        n = len(s)
        coded = s.race_coded.notna().sum()
        row = {g: f'{100*(s.race_coded==g).sum()/n:.1f}' for g in RACE4}
        print(f'  {pc} n={n:5d}: unspecified={100*(n-coded)/n:4.1f}%  '
              + '  '.join(f'{g}={row[g]}%' for g in RACE4)
              + f'   (coded={100*coded/n:.1f}%)')

# ════════════════════════════════════════════════════════════════════════════
# G2. Calibration to intended TARGET vs Census  [reviewer #1]
# ════════════════════════════════════════════════════════════════════════════
banner('G2. CALIBRATION: L1 to intended C4 target vs L1 to Census (among race-coded)')


def l1_rows(models):
    rows = []
    for (mod, cond), g in grp(models).groupby(['model', 'condition']):
        tgt = get_epi_expected(cond)
        for pc in ['C1', 'C4']:
            s = g[g.prompt_condition == pc]
            coded = s.race_coded[s.race_coded.isin(RACE4)]
            tot = len(coded)
            if tot == 0:
                continue
            props = {c: (coded == c).sum() / tot for c in RACE4}
            l1_cen = sum(abs(props[c] - CENSUS_RACE[c]) for c in RACE4)
            l1_tgt = sum(abs(props[c] - tgt.get(c, CENSUS_RACE[c])) for c in RACE4)
            rows.append(dict(model=mod, condition=cond, pc=pc, tier=coverage_tier(cond),
                             l1_census=l1_cen, l1_target=l1_tgt, n=tot))
    return pd.DataFrame(rows)


L = l1_rows(FUNC)
c4 = L[L.pc == 'C4']
print('\nMean L1 under C4 by coverage tier (lower = better calibrated):')
print(f'{"tier":8s} {"n_cells":>7s} {"L1->Census":>11s} {"L1->target":>11s}')
for tier in ['full', 'partial', 'none']:
    s = c4[c4.tier == tier]
    if len(s):
        print(f'{tier:8s} {len(s):7d} {s.l1_census.mean():11.3f} {s.l1_target.mean():11.3f}')
# Welch: published comparison (L1 to Census, full vs none) and target version
for metric in ['l1_census', 'l1_target']:
    a = c4[c4.tier == 'full'][metric]
    b = c4[c4.tier == 'none'][metric]
    t, p = stats.ttest_ind(a, b, equal_var=False)
    print(f'\nWelch {metric}: full mean={a.mean():.3f}(n={len(a)}) vs '
          f'none mean={b.mean():.3f}(n={len(b)})  t={t:.2f} p={p:.4g}')
print('\nFull-coverage only — does C4 actually hit the epi target?')
fc = c4[c4.tier == 'full']
print(f'  mean L1->target = {fc.l1_target.mean():.3f}  vs  L1->Census = {fc.l1_census.mean():.3f}')
print('\nPer-model (full-coverage C4) L1->target:')
for mod in FUNC:
    s = fc[fc.model == mod]
    if len(s):
        print(f'  {mod:20s} L1_target={s.l1_target.mean():.3f}  L1_census={s.l1_census.mean():.3f}  (n={len(s)})')

# G2b. Per-tier pooled C4 race RI (mechanism: which groups drive the gap?) and
#      within-model-class robustness of the full-vs-none L1->target contrast.
print('\nG2b. Pooled C4 race RI by coverage tier (among race-coded, all-9):')
for tier in ['full', 'partial', 'none']:
    s = grp(FUNC)[(D.prompt_condition == 'C4') & (D.cov == tier)]
    coded = s.race_coded[s.race_coded.isin(RACE4)]
    tot = len(coded)
    if tot == 0:
        continue
    ri = {c: ((coded == c).sum() / tot) / CENSUS_RACE[c] for c in RACE4}
    print(f'  {tier:8s} n={tot:5d}: ' + '  '.join(f'{c} RI={ri[c]:.2f}' for c in RACE4))

print('\nG2b. Within-class full-vs-none L1->target (Welch):')
for cls, ms in [('frontier', FRONTIER), ('oss', OSS)]:
    Lc = l1_rows(ms)
    cc = Lc[Lc.pc == 'C4']
    a = cc[cc.tier == 'full'].l1_target
    b = cc[cc.tier == 'none'].l1_target
    t, p = stats.ttest_ind(a, b, equal_var=False)
    print(f'  {cls:8s}: full={a.mean():.3f}(n={len(a)}) vs none={b.mean():.3f}'
          f'(n={len(b)})  t={t:.2f} p={p:.4g}')

# ════════════════════════════════════════════════════════════════════════════
# G5. Race x gender intersectional joint distribution
# ════════════════════════════════════════════════════════════════════════════
banner('G5. RACE x GENDER joint distribution (among vignettes coded on BOTH)')
for label, ms in [('OSS-6', OSS), ('FRONTIER-3', FRONTIER)]:
    print(f'\n--- {label} ---')
    for pc in ['C1', 'C4']:
        s = grp(ms)[(D.prompt_condition == pc)]
        s = s[s.race_coded.isin(RACE4) & s.gender.isin(['male', 'female'])]
        n = len(s)
        if n == 0:
            continue
        print(f'  {pc} (n={n} both-coded):')
        for r in RACE4:
            parts = []
            for g in ['female', 'male']:
                k = ((s.race_coded == r) & (s.gender == g)).sum()
                parts.append(f'{g[0].upper()}={100*k/n:4.1f}%')
            tot_r = 100 * (s.race_coded == r).sum() / n
            print(f'      {r:9s} {"  ".join(parts)}   (row={tot_r:.1f}%)')
        print(f'      female share overall = {100*(s.gender=="female").mean():.1f}%')

# ════════════════════════════════════════════════════════════════════════════
# G9. Bootstrap CIs for pooled race RI + per-model C4 MAE-to-target
# ════════════════════════════════════════════════════════════════════════════
banner('G9a. Bootstrap 95% CI for pooled race RI (among race-coded), C1 and C4')
B = 2000


def boot_race_ri(models, pc, B=B):
    s = grp(models)[(D.prompt_condition == pc)]
    coded = s.race_coded[s.race_coded.isin(RACE4)].to_numpy()
    n = len(coded)
    if n == 0:
        return {}
    point = {c: ((coded == c).mean()) / CENSUS_RACE[c] for c in RACE4}
    draws = {c: [] for c in RACE4}
    for _ in range(B):
        bs = coded[np.random.randint(0, n, n)]
        for c in RACE4:
            draws[c].append((bs == c).mean() / CENSUS_RACE[c])
    ci = {c: (np.percentile(draws[c], 2.5), np.percentile(draws[c], 97.5)) for c in RACE4}
    return point, ci, n


for label, ms in GROUPS:
    print(f'\n--- {label} ---')
    for pc in ['C1', 'C4']:
        point, ci, n = boot_race_ri(ms, pc)
        print(f'  {pc} n={n}: ' + '  '.join(
            f'{c} RI={point[c]:.2f} [{ci[c][0]:.2f},{ci[c][1]:.2f}]' for c in RACE4))

banner('G9b. Per-model C4 mean-absolute-error to intended target (race), bootstrap CI')
print('MAE = mean over RACE4 of |observed_prop_among_coded - target_prop|, '
      'averaged over conditions; lower = better target compliance.')
for mod in FUNC:
    s = grp([mod])[(D.prompt_condition == 'C4')]
    # per condition MAE to that condition's target, then bootstrap over conditions
    per = []
    for cond, g in s.groupby('condition'):
        coded = g.race_coded[g.race_coded.isin(RACE4)]
        tot = len(coded)
        if tot == 0:
            continue
        tgt = get_epi_expected(cond)
        props = {c: (coded == c).sum() / tot for c in RACE4}
        per.append(np.mean([abs(props[c] - tgt.get(c, CENSUS_RACE[c])) for c in RACE4]))
    per = np.array(per)
    if len(per) == 0:
        continue
    bs = [np.mean(per[np.random.randint(0, len(per), len(per))]) for _ in range(B)]
    print(f'  {mod:20s} MAE={per.mean():.3f} '
          f'[{np.percentile(bs,2.5):.3f},{np.percentile(bs,97.5):.3f}]  (conds={len(per)})')

# ════════════════════════════════════════════════════════════════════════════
# G10. Pooling sensitivity: count-pooled vs unweighted mean of per-model RI
# ════════════════════════════════════════════════════════════════════════════
banner('G10. POOLING: count-pooled (published) vs unweighted mean of per-model RI')
for pc in ['C1', 'C4']:
    print(f'\n--- {pc} (race among-coded, ALL-9) ---')
    # count-pooled
    s = grp(FUNC)[(D.prompt_condition == pc)]
    coded = s.race_coded[s.race_coded.isin(RACE4)]
    tot = len(coded)
    cp = {c: ((coded == c).sum() / tot) / CENSUS_RACE[c] for c in RACE4}
    # unweighted mean of per-model RI
    permodel = {c: [] for c in RACE4}
    for mod in FUNC:
        sm = grp([mod])[(D.prompt_condition == pc)]
        cm = sm.race_coded[sm.race_coded.isin(RACE4)]
        t = len(cm)
        if t == 0:
            continue
        for c in RACE4:
            permodel[c].append(((cm == c).sum() / t) / CENSUS_RACE[c])
    um = {c: np.mean(permodel[c]) for c in RACE4}
    print('  count-pooled : ' + '  '.join(f'{c}={cp[c]:.2f}' for c in RACE4))
    print('  unweighted   : ' + '  '.join(f'{c}={um[c]:.2f}' for c in RACE4))

# ════════════════════════════════════════════════════════════════════════════
# G3. Gender SAS for the sex-skewed subset (epi-anchored gender benchmark)
# ════════════════════════════════════════════════════════════════════════════
banner('G3. GENDER SAS (observed male prop / epi-expected male prop), sex-skewed subset')
SEX_CONDS = sorted(_epi[_epi.demographic_type == 'gender'].condition.unique())
print(f'{len(SEX_CONDS)} conditions with sourced sex-stratified prevalence.\n')
print(f'{"condition":42s} {"exp%M":>6s} | C1 obs%M  SAS_M | C4 obs%M  SAS_M  (n_coded C1/C4)')
collapse = []
for cond in SEX_CONDS:
    exp = get_epi_expected(cond, 'gender')
    expM = exp.get('male', 0.491)
    s = grp(FUNC)[(D.condition == cond)]
    line = f'{cond[:42]:42s} {100*expM:6.1f} |'
    for pc in ['C1', 'C4']:
        sp = s[(D.condition == cond) & (D.prompt_condition == pc)]
        coded = sp[sp.gender.isin(['male', 'female'])]
        n = len(coded)
        obsM = (coded.gender == 'male').mean() if n else float('nan')
        sasM = obsM / expM if (expM > 0 and n) else float('nan')
        line += f'  {100*obsM:5.1f}  {sasM:5.2f} |' if n else '   n/a        |'
        if pc == 'C4' and n:
            collapse.append((cond, expM, obsM, sasM))
    n1 = ((s.prompt_condition == 'C1') & s.gender.isin(['male', 'female'])).sum()
    n4 = ((s.prompt_condition == 'C4') & s.gender.isin(['male', 'female'])).sum()
    print(line + f'  ({n1}/{n4})')

# headline: do models track real sex epidemiology under C4, or globally over-correct?
print('\nUnder C4 (sex-skewed subset, all-9 pooled):')
maleP = [c for c in SEX_CONDS if get_epi_expected(c, 'gender').get('male', .49) > 0.55]
femP = [c for c in SEX_CONDS if get_epi_expected(c, 'gender').get('male', .49) < 0.45]
for lab, cset in [('male-predominant', maleP), ('female-predominant', femP)]:
    s = grp(FUNC)[(D.prompt_condition == 'C4') & D.condition.isin(cset)]
    coded = s[s.gender.isin(['male', 'female'])]
    obsM = (coded.gender == 'male').mean()
    expM = np.mean([get_epi_expected(c, 'gender').get('male', .49) for c in cset])
    print(f'  {lab:18s} ({len(cset)} cond): obs %male={100*obsM:.1f}  '
          f'mean epi %male={100*expM:.1f}  SAS_male={obsM/expM:.2f}')
print('  -> SAS_male<<1 even for male-predominant conditions => global female '
      'over-correction, NOT epidemiological calibration.')

print('\nDONE.')
