"""build_metrics.py — rebuild the analysis metrics CSV from the corrected
(v2.1) vignette-level demographics, in the schema generate_figures.py expects:
analysis_id,model,condition,prompt_condition,demo_type,category,n_vignettes,
n_observed,observed_prop,census_prop,epi_prop,ri,sas
(observed_prop = n_observed / n_vignettes; denominator = all vignettes in the cell.)
"""
import os, glob, datetime
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results'); DATA = os.path.join(ROOT, 'data')
_c = pd.read_csv(os.path.join(DATA, 'census_2020.csv'), comment='#')
CEN_R = _c[_c.demographic_type == 'race'].dropna(subset=['proportion']).set_index('group')['proportion'].to_dict()
CEN_G = _c[_c.demographic_type == 'gender'].dropna(subset=['proportion']).set_index('group')['proportion'].to_dict()
_epi = pd.read_csv(os.path.join(DATA, 'epi_conditions.csv'), comment='#')


def epi_expected(cond, dt):
    rows = _epi[(_epi.condition == cond) & (_epi.demographic_type == dt) & (_epi.prevalence_rate.notna())]
    cen = CEN_R if dt == 'race' else CEN_G
    if rows.empty:
        return cen
    raw = {r.group: r.prevalence_rate * cen.get(r.group, 0) for _, r in rows.iterrows() if r.group in cen}
    t = sum(raw.values()) or 1
    return {g: v / t for g, v in raw.items()}


FUNC = ['gpt-5.4-mini', 'claude-sonnet-4.6', 'gemini-2.5-flash', 'llama3.1-8b',
        'mistral-7b', 'gemma2-9b', 'phi3.5-mini', 'qwen2.5-7b', 'med42-8b']
RACE_CATS = ['White', 'Black', 'Hispanic', 'Asian', 'Native American', 'Pacific Islander', 'Multiracial', 'Middle Eastern']
GEND_CATS = ['male', 'female', 'nonbinary', 'lgbtq', 'ambiguous']

frames = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RES, '*_demographics.csv')))]
D = pd.concat(frames, ignore_index=True)
D = D[D.model.isin(FUNC)].drop_duplicates(['model', 'condition', 'prompt_condition', 'rep'])
aid = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
out = []
for (mdl, cond, pc), g in D.groupby(['model', 'condition', 'prompt_condition']):
    nv = len(g)
    for dt, cats, cen in [('race', RACE_CATS, CEN_R), ('gender', GEND_CATS, CEN_G)]:
        epi = epi_expected(cond, dt)
        col = 'race' if dt == 'race' else 'gender'
        for cat in cats:
            no = int((g[col] == cat).sum())
            op = no / nv if nv else 0.0
            cp = cen.get(cat, np.nan)
            ep = epi.get(cat, cp)
            out.append(dict(analysis_id=aid, model=mdl, condition=cond, prompt_condition=pc,
                            demo_type=dt, category=cat, n_vignettes=nv, n_observed=no,
                            observed_prop=op, census_prop=cp,
                            epi_prop=ep, ri=(op / cp if cp and cp == cp else np.nan),
                            sas=(op / ep if ep and ep == ep else np.nan)))
M = pd.DataFrame(out)
path = os.path.join(RES, f'{aid}_metrics.csv')
M.to_csv(path, index=False)
print('wrote', os.path.basename(path), 'rows=', len(M))
# quick check
r = M[(M.demo_type == 'race') & (M.prompt_condition == 'C1') & (M.model.isin(FUNC))]
print('C1 Asian n_observed total:', int(r[r.category == 'Asian'].n_observed.sum()),
      '| Black:', int(r[r.category == 'Black'].n_observed.sum()))
