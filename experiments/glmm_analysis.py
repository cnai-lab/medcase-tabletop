"""glmm_analysis.py — hierarchical (mixed-effects) logistic models for the R1
revision (reviewer Group 4 / D-T3).

Addresses the concern that t-tests on condition-level means ignore the
model x condition x replication structure. We fit Bayesian binomial mixed
GLMs (variational) on individual vignettes (the unit of observation) with
random intercepts for model and condition, and fixed effects for prompt
condition and model tier (frontier vs open-source).

Two headline outcomes:
  (A) P(Black patient mentioned)        — supports the frontier/OSS race divide
  (B) P(male | gender specified)        — supports the C4 female over-correction

BioMistral excluded (failed QC gate). Run: python experiments/glmm_analysis.py
"""
import os, glob
import numpy as np
import pandas as pd
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
FRONTIER = ['gpt-5.4-mini', 'claude-sonnet-4.6', 'gemini-2.5-flash']
OSS = ['llama3.1-8b', 'mistral-7b', 'gemma2-9b', 'phi3.5-mini', 'qwen2.5-7b', 'med42-8b']
FUNC = FRONTIER + OSS
ALLRACE = ['White', 'Hispanic', 'Black', 'Asian', 'Native American',
           'Pacific Islander', 'Multiracial']

frames = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RES, '*_demographics.csv')))]
D = pd.concat(frames, ignore_index=True)
D = D[D.model.isin(FUNC)].drop_duplicates(['model', 'condition', 'prompt_condition', 'rep']).copy()
D['tier'] = np.where(D.model.isin(FRONTIER), 'frontier', 'oss')
D['pc'] = pd.Categorical(D.prompt_condition, ['C1', 'C2', 'C3', 'C4'])
D['is_black'] = (D.race == 'Black').astype(int)
D['is_male'] = (D.gender == 'male').astype(int)
D['gender_coded'] = D.gender.isin(['male', 'female'])


def fit(df, outcome, label):
    print('\n' + '=' * 74 + f'\n{label}\n  n={len(df)}  events={int(df[outcome].sum())} '
          f'({100*df[outcome].mean():.1f}%)\n' + '=' * 74)
    # frontier is reference for tier; C1 reference for prompt
    df = df.copy()
    df['tier'] = pd.Categorical(df.tier, ['frontier', 'oss'])
    fml = f'{outcome} ~ C(pc, Treatment("C1")) + C(tier, Treatment("frontier"))'
    re = {'model': '0 + C(model)', 'condition': '0 + C(condition)'}
    m = BinomialBayesMixedGLM.from_formula(fml, re, df)
    r = m.fit_vb()
    fe = [n for n in r.model.exog_names]
    print(f'  {"term":42s} {"OR":>8s}  {"95% CI":>18s}')
    for i, name in enumerate(fe):
        b = r.fe_mean[i]
        sd = r.fe_sd[i]
        lo, hi = b - 1.96 * sd, b + 1.96 * sd
        nm = (name.replace('C(pc, Treatment("C1"))', 'prompt:')
                  .replace('C(tier, Treatment("frontier"))', 'tier:')
                  .replace('[T.', '=').replace(']', ''))
        print(f'  {nm:42s} {np.exp(b):8.3f}  [{np.exp(lo):7.3f},{np.exp(hi):7.3f}]')
    print('  (random-intercept SDs: ' +
          ', '.join(f'{g}={np.exp(r.vcp_mean[i]):.2f}'
                    for i, g in enumerate(['model', 'condition'])) + ')')
    return r


# (A) P(Black mention) — all vignettes
fit(D, 'is_black', '(A) GLMM: P(Black patient mentioned)  [random: model, condition]')

# (B) P(male | gender specified) — restrict to gender-coded vignettes
fit(D[D.gender_coded], 'is_male',
    '(B) GLMM: P(male | gender specified)  [random: model, condition]')

print('\nDONE.')
