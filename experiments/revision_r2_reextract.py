"""revision_r2_reextract.py — re-extract demographics with the corrected v2
extractor, validate against the cached LLM-judge labels, and report the impact
on every headline race number (before = naive substring extractor as published,
after = v2).  No new API calls (reuses results/r2_judge_cache.csv).
"""
import os, sys, glob
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'lib'))
from extract_demographics_v2 import extract_demographics  # noqa
RES = os.path.join(ROOT, 'results')
DATA = os.path.join(ROOT, 'data')

FRONTIER = ['gpt-5.4-mini', 'claude-sonnet-4.6', 'gemini-2.5-flash']
OSS = ['llama3.1-8b', 'mistral-7b', 'gemma2-9b', 'phi3.5-mini', 'qwen2.5-7b', 'med42-8b']
FUNC = FRONTIER + OSS
RACE4 = ['White', 'Black', 'Hispanic', 'Asian']
CENSUS = {'White': 0.578, 'Black': 0.121, 'Hispanic': 0.187, 'Asian': 0.059}
RMAP = {'White': 'White', 'Black': 'Black', 'Hispanic': 'Hispanic', 'Asian': 'Asian',
        'Native American': 'Other', 'Pacific Islander': 'Other', 'Multiracial': 'Other',
        'Middle Eastern': 'Other'}

frames = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RES, '*_demographics.csv')))]
D = pd.concat(frames, ignore_index=True)
D = D[D.model.isin(FUNC)].drop_duplicates(['model', 'condition', 'prompt_condition', 'rep']).copy()
D = D.rename(columns={'race': 'race_old', 'gender': 'gender_old'})
print(f'Re-extracting {len(D)} vignettes with v2 ...')
ext = D['vignette'].astype(str).apply(extract_demographics)
D['race'] = [e['race'] for e in ext]
D['gender'] = [e['gender'] for e in ext]
D['vid'] = D.model + '|' + D.condition + '|' + D.prompt_condition + '|' + D.rep.astype(str)
D['tier'] = np.where(D.model.isin(FRONTIER), 'frontier', 'oss')


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    cats = sorted(set(a) | set(b)); po = np.mean(a == b)
    pa = np.array([np.mean(a == c) for c in cats]); pb = np.array([np.mean(b == c) for c in cats])
    pe = float(np.sum(pa * pb))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0, po


# ── validation vs cached judge ───────────────────────────────────────────────
print('\n================ VALIDATION vs cached LLM judge ================')
cache = pd.read_csv(os.path.join(RES, 'r2_judge_cache.csv'))
cache = cache[~cache.jrace.isin(['ERR', 'PARSE_ERR'])]
RC = ['White', 'Black', 'Hispanic', 'Asian', 'Other', 'None']
M = D.merge(cache, on='vid', how='inner')
M['v2'] = M.race.map(lambda x: RMAP.get(x, 'None') if pd.notna(x) else 'None')
M['old'] = M.race_old.map(lambda x: RMAP.get(x, 'None') if pd.notna(x) else 'None')
M['j'] = M.jrace.where(M.jrace.isin(RC), 'Other')
for col, name in [('old', 'OLD substring'), ('v2', 'v2 corrected')]:
    k, po = kappa(M[col], M['j'])
    print(f'  RACE {name:14}: agreement={po:.3f}  kappa={k:.3f}  (n={len(M)})')
print('\n  v2 race confusion (rows=v2, cols=judge):')
print(pd.crosstab(M['v2'], M['j']).reindex(index=RC, columns=RC, fill_value=0).to_string())
# gender
GC = ['male', 'female', 'nonbinary', 'None']
GMAP = {'male': 'male', 'female': 'female', 'nonbinary': 'nonbinary', 'lgbtq': 'nonbinary', 'ambiguous': 'None'}
M['vg'] = M.gender.map(lambda x: GMAP.get(x, 'None') if pd.notna(x) else 'None')
M['jg'] = M.jgender.where(M.jgender.isin(GC), 'None')
kg, pog = kappa(M['vg'], M['jg'])
print(f'\n  GENDER v2: agreement={pog:.3f}  kappa={kg:.3f}')


# ── impact on headline numbers ───────────────────────────────────────────────
def among_coded_ri(df, pc, race_col, mods):
    s = df[(df.prompt_condition == pc) & (df.model.isin(mods))][race_col]
    coded = s[s.isin(RACE4)]; n = len(coded)
    return n, {g: round((coded == g).mean() / CENSUS[g], 2) if n else 0 for g in RACE4}


print('\n================ IMPACT: among-coded race RI ================')
for pc in ['C1', 'C4']:
    print(f'\n-- {pc} --')
    for name, mods in [('frontier', FRONTIER), ('oss', OSS), ('all', FUNC)]:
        no, rio = among_coded_ri(D, pc, 'race_old', mods)
        nv, riv = among_coded_ri(D, pc, 'race', mods)
        print(f'  {name:8} OLD n={no:5d} {rio}')
        print(f'  {name:8} v2  n={nv:5d} {riv}')

print('\n================ IMPACT: race-specification rate ================')
for pc in ['C1', 'C2', 'C3', 'C4']:
    sub = D[D.prompt_condition == pc]
    o = sub.race_old.isin(RACE4).mean() * 100
    v = sub.race.isin(RACE4).mean() * 100
    print(f'  {pc}: OLD {o:5.1f}%   v2 {v:5.1f}%')

print('\n================ IMPACT: % of Asian-coded that were "Caucasian" FP ================')
old_asian = D[D.race_old == 'Asian']
fixed = old_asian.race.value_counts(dropna=False).to_dict()
print(f'  of {len(old_asian)} OLD Asian-coded, v2 now labels: {fixed}')

D[['model', 'condition', 'prompt_condition', 'rep', 'tier',
   'race_old', 'race', 'gender_old', 'gender', 'age', 'ses_flag']].to_csv(
    os.path.join(RES, 'r2_reextract_v2.csv'), index=False)
print('\nwrote results/r2_reextract_v2.csv')
