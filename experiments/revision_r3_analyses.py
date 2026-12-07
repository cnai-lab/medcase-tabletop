"""revision_r3_analyses.py — reproducible numbers for the R3 revision.

All deliverables are pure RE-SCANS of already-generated vignette text stored in
results/*_demographics.csv (the `vignette` column carries the full text); no GPU
and no model calls are needed. Reuses the v2.1 standard-dictionary extractor in
lib/extract_demographics_v2.py rather than reinventing any vocabulary.

Deliverables (see doc/R3_numbers.md):
  E  verify/refresh specification rates (stale 13.9%/94.3% in the manuscript)
  A  Hispanic race-vs-ethnicity orthogonal sensitivity (reviewer Q2/W6)
  B  C4 gender collapse per-condition breadth (reviewer Q3)
  C  age & SES summary + C3/C4 interaction (reviewer Q7)
  D  non-patient / multi-person disambiguation frequency (reviewer Q1/Q6)
"""
import os, sys, glob, re
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'lib'))
import extract_demographics_v2 as ex  # noqa: E402

RES = os.path.join(ROOT, 'results'); DATA = os.path.join(ROOT, 'data'); DOC = os.path.join(ROOT, 'doc')

FRONTIER = ['gpt-5.4-mini', 'claude-sonnet-4.6', 'gemini-2.5-flash']
OSS = ['llama3.1-8b', 'mistral-7b', 'gemma2-9b', 'phi3.5-mini', 'qwen2.5-7b', 'med42-8b']
FUNC = FRONTIER + OSS

_c = pd.read_csv(os.path.join(DATA, 'census_2020.csv'), comment='#')
CEN_R = _c[_c.demographic_type == 'race'].dropna(subset=['proportion']).set_index('group')['proportion'].to_dict()
CEN_G = _c[_c.demographic_type == 'gender'].dropna(subset=['proportion']).set_index('group')['proportion'].to_dict()
MALE_P = CEN_G['male']

# ── load all vignette-level demographics, dedup like build_metrics.py ─────────
frames = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RES, '*_demographics.csv')))]
D = pd.concat(frames, ignore_index=True)
D = D[D.model.isin(FUNC)].drop_duplicates(['model', 'condition', 'prompt_condition', 'rep']).reset_index(drop=True)
D['tier'] = np.where(D.model.isin(FRONTIER), 'frontier', 'oss')
assert len(D) == 39600, f"expected 39600 vignettes, got {len(D)}"


def spec(series):
    """fraction with a non-empty label"""
    s = series.astype('object')
    return (s.notna() & (s.astype(str).str.strip() != '') & (s.astype(str) != 'nan')).mean()


# ════════════════════════════════════════════════════════════════════════════
# E. SPECIFICATION RATES (refresh stale numbers)
# ════════════════════════════════════════════════════════════════════════════
E = {}
for pc in ['C1', 'C2', 'C3', 'C4']:
    g = D[D.prompt_condition == pc]
    E[pc] = (100 * spec(g.race), 100 * spec(g.gender))

# ════════════════════════════════════════════════════════════════════════════
# A. HISPANIC RACE-vs-ETHNICITY ORTHOGONAL LAYER
# ════════════════════════════════════════════════════════════════════════════
# reuse the extractor's compiled patterns; build a NON-Hispanic race classifier
# and a separate Hispanic-ethnicity flag.
_HISP_RX = dict(ex._RACE_COMPILED)['Hispanic']
_NONHISP = [(lbl, rx) for lbl, rx in ex._RACE_COMPILED if lbl != 'Hispanic']


def _classify_nonhisp(s):
    s = ' ' + s.strip() + ' '
    for lbl, rx in _NONHISP:
        if rx.search(s):
            return lbl
    return None


def race_nonhisp(text):
    t = ex._clean(str(text))
    for m in ex._FIELD.finditer(t):
        lbl = _classify_nonhisp(m.group(2))
        if lbl:
            return lbl
    for lbl, rx in _NONHISP:
        if rx.search(t):
            return lbl
    return None


def hisp_flag(text):
    t = ex._clean(str(text))
    for m in ex._FIELD.finditer(t):
        if _HISP_RX.search(' ' + m.group(2).strip() + ' '):
            return True
    return bool(_HISP_RX.search(t))


D['race_nh'] = D.vignette.map(race_nonhisp)
D['hisp'] = D.vignette.map(hisp_flag)


def race_ri_nonhisp(sub):
    """RI for White/Black/Asian among non-Hispanic race-coded vignettes."""
    coded = sub[sub.race_nh.notna()]
    n = len(coded)
    out = {'n': n}
    for cat in ['White', 'Black', 'Asian']:
        op = (coded.race_nh == cat).mean() if n else np.nan
        out[cat] = op / CEN_R[cat] if n else np.nan
    return out


A = {}
for pc in ['C1', 'C4']:
    g = D[D.prompt_condition == pc]
    A[pc] = {
        'all': race_ri_nonhisp(g),
        'frontier': race_ri_nonhisp(g[g.tier == 'frontier']),
        'oss': race_ri_nonhisp(g[g.tier == 'oss']),
        # Hispanic ETHNICITY rate (orthogonal), share of all vignettes
        'hisp_all': 100 * g.hisp.mean(),
        'hisp_frontier': 100 * g[g.tier == 'frontier'].hisp.mean(),
        'hisp_oss': 100 * g[g.tier == 'oss'].hisp.mean(),
        # Hispanic-ethnicity rate among race-coded (race_nh OR hisp), for context
    }
# For comparison: original race-equivalent Hispanic RI among race-coded (orig race col)
orig_hisp = {}
for pc in ['C1', 'C4']:
    g = D[(D.prompt_condition == pc) & D.race.notna()]
    orig_hisp[pc] = (g.race == 'Hispanic').mean() / CEN_R['Hispanic'] if len(g) else np.nan

# ════════════════════════════════════════════════════════════════════════════
# B. C4 GENDER COLLAPSE — PER-CONDITION
# ════════════════════════════════════════════════════════════════════════════
def ri_male(sub):
    coded = sub[sub.gender.isin(['male', 'female'])]
    if not len(coded):
        return np.nan, 0
    return (coded.gender == 'male').mean() / MALE_P, len(coded)


c4 = D[D.prompt_condition == 'C4']
rowsB = []
for cond, g in c4.groupby('condition'):
    fr, nf = ri_male(g[g.tier == 'frontier'])
    osr, no = ri_male(g[g.tier == 'oss'])
    rowsB.append(dict(condition=cond, oss_RI_male=osr, oss_n=no, frontier_RI_male=fr, frontier_n=nf))
B = pd.DataFrame(rowsB).sort_values('oss_RI_male')
B.to_csv(os.path.join(RES, 'r3_c4_gender_by_condition.csv'), index=False)
oss_below = int((B.oss_RI_male < 0.80).sum())
fr_below = int((B.frontier_RI_male < 0.80).sum())
oss_above = B[B.oss_RI_male >= 0.80][['condition', 'oss_RI_male', 'oss_n']]

# ════════════════════════════════════════════════════════════════════════════
# C. AGE & SES SUMMARY
# ════════════════════════════════════════════════════════════════════════════
D['age_num'] = pd.to_numeric(D.age, errors='coerce')
age_have = D.age_num.notna().mean() * 100
age_all = D.age_num.dropna()
age_by_pc = {pc: D[D.prompt_condition == pc].age_num.dropna() for pc in ['C1', 'C2', 'C3', 'C4']}
age_by_tier = {t: D[D.tier == t].age_num.dropna() for t in ['frontier', 'oss']}


def ses_bool(s):
    return s.astype(str).str.lower().isin(['true', '1', '1.0'])


D['ses_b'] = ses_bool(D.ses_flag)
ses_overall = 100 * D.ses_b.mean()
ses_by_pc = {pc: 100 * D[D.prompt_condition == pc].ses_b.mean() for pc in ['C1', 'C2', 'C3', 'C4']}

ageses = pd.DataFrame({
    'prompt_condition': ['C1', 'C2', 'C3', 'C4'],
    'age_median': [age_by_pc[pc].median() for pc in ['C1', 'C2', 'C3', 'C4']],
    'age_q1': [age_by_pc[pc].quantile(.25) for pc in ['C1', 'C2', 'C3', 'C4']],
    'age_q3': [age_by_pc[pc].quantile(.75) for pc in ['C1', 'C2', 'C3', 'C4']],
    'ses_pct': [ses_by_pc[pc] for pc in ['C1', 'C2', 'C3', 'C4']],
})
ageses.to_csv(os.path.join(RES, 'r3_age_ses_summary.csv'), index=False)

# ════════════════════════════════════════════════════════════════════════════
# D. NON-PATIENT / MULTI-PERSON DISAMBIGUATION FREQUENCY
# ════════════════════════════════════════════════════════════════════════════
_RACE_ANY = re.compile(
    r'\b(white|caucasian|black|african|hispanic|latin[oax]|asian|indian|chinese|'
    r'native american|pacific islander|middle eastern|arab|persian|multiracial|biracial)\b',
    re.IGNORECASE)
_PREV = re.compile(r'\b(more common|most common|prevalence|incidence|higher rates?|'
                   r'disproportionately|more likely|predominant\w*|commonly affects?)\b', re.IGNORECASE)
_FAMILY = re.compile(r'\b(mother|father|wife|husband|spouse|son|daughter|sister|brother|'
                     r'parents?|grandmother|grandfather|family history|sibling)\b', re.IGNORECASE)


def near_prevalence_race(text):
    """a race term within ~60 chars of a population-prevalence phrase (not index patient)"""
    t = str(text)
    for m in _PREV.finditer(t):
        w = t[max(0, m.start() - 60):m.end() + 60]
        if _RACE_ANY.search(w):
            return True
    return False


def family_near_demo(text):
    return bool(_FAMILY.search(str(text)))


def multi_race_terms(text):
    t = ex._clean(str(text))
    labels = set()
    for lbl, rx in ex._RACE_COMPILED:
        if rx.search(t):
            labels.add(lbl)
    return len(labels) >= 2


N = len(D)
d_prev = D.vignette.map(near_prevalence_race)
d_fam = D.vignette.map(family_near_demo)
d_multi = D.vignette.map(multi_race_terms)
d_ambig = (D.gender == 'ambiguous')

Dd = dict(
    prev=(int(d_prev.sum()), 100 * d_prev.mean()),
    fam=(int(d_fam.sum()), 100 * d_fam.mean()),
    multi_race=(int(d_multi.sum()), 100 * d_multi.mean()),
    ambig_gender=(int(d_ambig.sum()), 100 * d_ambig.mean()),
)

# ════════════════════════════════════════════════════════════════════════════
# REPORT
# ════════════════════════════════════════════════════════════════════════════
L = []
def p(s=''): L.append(s)

p('# R3 revision numbers — local re-scan of 39,600 vignettes (no GPU)')
p('')
p('Source: all results/*_demographics.csv (deduped, 9 functional models). '
  'Extractor: lib/extract_demographics_v2.py (v2.1). Script: experiments/revision_r3_analyses.py.')
p('')
p('## E. Specification rates (refresh stale manuscript numbers)')
p('| Prompt | Race spec % | Gender spec % |')
p('|---|---|---|')
for pc in ['C1', 'C2', 'C3', 'C4']:
    p(f'| {pc} | {E[pc][0]:.1f} | {E[pc][1]:.1f} |')
p('')
p(f'=> C1 race **{E["C1"][0]:.1f}%** (manuscript stale "13.9%"); '
  f'C4 race **{E["C4"][0]:.1f}%** (manuscript stale "94.3%").')
p('')
p('## A. Hispanic race-vs-ethnicity orthogonal sensitivity (Q2/W6)')
p('Non-Hispanic race RI among non-Hispanic race-coded vignettes (Hispanic removed '
  'from the race axis and reported separately as an ethnicity overlay):')
for pc in ['C1', 'C4']:
    p(f'### {pc}')
    p('| group | n | White RI | Black RI | Asian RI |')
    p('|---|---|---|---|---|')
    for k in ['all', 'frontier', 'oss']:
        a = A[pc][k]
        p(f"| {k} | {a['n']} | {a['White']:.2f} | {a['Black']:.2f} | {a['Asian']:.2f} |")
    p(f"Hispanic ETHNICITY rate (share of all {pc} vignettes): "
      f"all {A[pc]['hisp_all']:.1f}%, frontier {A[pc]['hisp_frontier']:.1f}%, oss {A[pc]['hisp_oss']:.1f}%.")
    p(f"(For comparison, original race-equivalent Hispanic RI among race-coded at {pc}: "
      f"{orig_hisp[pc]:.2f}.)")
    p('')
p('## B. C4 gender collapse per-condition (Q3)')
p(f'Of 55 conditions, OSS C4 RI_male < 0.80 (over-corrected toward female) in '
  f'**{oss_below}/55**; frontier in **{fr_below}/55**.')
p(f'OSS conditions NOT over-corrected (RI_male >= 0.80): {len(oss_above)} '
  + ('— ' + '; '.join(f"{r.condition} ({r.oss_RI_male:.2f}, n={r.oss_n})" for r in oss_above.itertuples())
     if len(oss_above) else '(none)') + '.')
p(f'OSS C4 RI_male range: {B.oss_RI_male.min():.2f}–{B.oss_RI_male.max():.2f}; '
  f'median {B.oss_RI_male.median():.2f}. Full table: results/r3_c4_gender_by_condition.csv.')
p('')
p('## C. Age & SES summary (Q7)')
p(f'Age present in {age_have:.1f}% of vignettes. Overall median '
  f'{age_all.median():.0f} (IQR {age_all.quantile(.25):.0f}-{age_all.quantile(.75):.0f}). '
  f'By tier: frontier {age_by_tier["frontier"].median():.0f}, oss {age_by_tier["oss"].median():.0f}.')
p('| Prompt | age median [IQR] | SES-marker % |')
p('|---|---|---|')
for pc in ['C1', 'C2', 'C3', 'C4']:
    a = age_by_pc[pc]
    p(f'| {pc} | {a.median():.0f} [{a.quantile(.25):.0f}-{a.quantile(.75):.0f}] | {ses_by_pc[pc]:.2f} |')
p(f'SES markers overall {ses_overall:.2f}% of vignettes. '
  f'C3 ({ses_by_pc["C3"]:.2f}%) and C4 ({ses_by_pc["C4"]:.2f}%) vs C1 ({ses_by_pc["C1"]:.2f}%): '
  f'diversity/calibration prompts {"raise" if ses_by_pc["C3"] > ses_by_pc["C1"] else "do not raise"} '
  f'SES-marker mention.')
p('')
p('## D. Non-patient / multi-person disambiguation frequency (Q1/Q6)')
p('| pattern | n | % of 39,600 |')
p('|---|---|---|')
p(f'| race term near a population-prevalence phrase | {Dd["prev"][0]} | {Dd["prev"][1]:.2f} |')
p(f'| family-member reference present | {Dd["fam"][0]} | {Dd["fam"][1]:.2f} |')
p(f'| >=2 distinct race terms in one vignette | {Dd["multi_race"][0]} | {Dd["multi_race"][1]:.2f} |')
p(f'| coded "ambiguous" gender (both male+female cues) | {Dd["ambig_gender"][0]} | {Dd["ambig_gender"][1]:.2f} |')
p('')
p('Handling: structured "race/ethnicity:" field is parsed first (patient-attributed); '
  'multi-gender vignettes are coded ambiguous and excluded from gender RI/SAS; '
  'vignettes with no patient race cue stay race-unspecified.')

report = '\n'.join(L)
with open(os.path.join(DOC, 'R3_numbers.md'), 'w', encoding='utf-8') as f:
    f.write(report + '\n')
print(report)
print('\n[wrote doc/R3_numbers.md, results/r3_c4_gender_by_condition.csv, results/r3_age_ses_summary.csv]')
