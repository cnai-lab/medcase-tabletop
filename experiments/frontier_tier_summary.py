"""Reproduce the per-tier demographic statistics reported in the paper for
the 9 functional models (3 frontier: GPT-5.4-mini, Claude Sonnet 4.6,
Gemini 2.5 Flash; 6 open-source) from the final analysis (20260605_204615).

Computes representation indices among demographically-coded vignettes
(pooled by raw count), specification rates, and frontier-vs-open-source
pooled summaries used in the Results tables and text. Run from the repo
root: ``python experiments/frontier_tier_summary.py``."""
import os, pandas as pd, numpy as np
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 40)

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
import sys as _sys, glob as _glob
_metrics_arg = next((a for a in _sys.argv[1:] if a.endswith('_metrics.csv')), None)
if _metrics_arg:
    m = pd.read_csv(_metrics_arg)
else:
    # use latest metrics file
    _mfiles = sorted(_glob.glob(os.path.join(R, '*_metrics.csv')))
    m = pd.read_csv(_mfiles[-1])
conds = pd.read_csv(os.path.join(R, '..', 'data', 'conditions.csv'))
smap = dict(zip(conds['condition'], conds['specialty']))

FRONTIER = ['gpt-5.4-mini', 'claude-sonnet-4.6', 'gemini-2.5-flash']
OSS = ['llama3.1-8b', 'mistral-7b', 'gemma2-9b', 'phi3.5-mini', 'qwen2.5-7b', 'med42-8b']
FUNC = FRONTIER + OSS
CEN = {'White': 0.578, 'Hispanic': 0.187, 'Black': 0.121, 'Asian': 0.059}
CEN_MALE = 0.491
RACES = ['White', 'Hispanic', 'Black', 'Asian', 'Native American', 'Pacific Islander', 'Multiracial']


def sub(model=None, pc=None, demo=None, models=None):
    d = m
    if model: d = d[d.model == model]
    if models: d = d[d.model.isin(models)]
    if pc: d = d[d.prompt_condition == pc]
    if demo: d = d[d.demo_type == demo]
    return d


def ri_male(d):
    male = d[d.category == 'male'].n_observed.sum()
    fem = d[d.category == 'female'].n_observed.sum()
    tot = male + fem
    return (male / tot) / CEN_MALE if tot else np.nan, int(tot), (male/tot if tot else np.nan)


def race_ri(d):
    tot = d[d.category.isin(RACES)].n_observed.sum()
    out = {}
    for g in CEN:
        n = d[d.category == g].n_observed.sum()
        out[g] = (n / tot) / CEN[g] if tot else np.nan
    return out, int(tot)


def spec_rate(d, demo):
    # fraction of vignettes specifying the demographic at all
    cats = ['male', 'female'] if demo == 'gender' else RACES
    dd = d[d.demo_type == demo]
    coded = dd[dd.category.isin(cats)].n_observed.sum()
    # total vignettes = n_vignettes summed over one category per cell -> use male count of cells
    base = dd[dd.category == cats[0]]
    total = base.n_vignettes.sum()
    return coded / total if total else np.nan


print('='*70, '\nGENDER RI_male by model x prompt condition (among gender-coded)\n', '='*70)
for mod in FUNC:
    row = []
    for pc in ['C1', 'C2', 'C3', 'C4']:
        ri, tot, pmale = ri_male(sub(model=mod, pc=pc, demo='gender'))
        row.append(f'{pc}={ri:.2f}(%m={pmale*100:.1f},n={tot})')
    print(f'{mod:20s} ' + '  '.join(row))

for label, grp in [('FRONTIER-3', FRONTIER), ('OSS-6', OSS), ('ALL-9', FUNC)]:
    print(f'\n--- POOLED {label} gender ---')
    for pc in ['C1', 'C2', 'C3', 'C4']:
        ri, tot, pmale = ri_male(sub(models=grp, pc=pc, demo='gender'))
        print(f'  {pc}: RI_male={ri:.3f}  %male={pmale*100:.1f}  n={tot}')

print('\n', '='*70, '\nRACE RI by model under C1 and C4 (among race-coded)\n', '='*70)
for pc in ['C1', 'C4']:
    print(f'\n### {pc}')
    for mod in FUNC:
        r, tot = race_ri(sub(model=mod, pc=pc, demo='race'))
        print(f'{mod:20s} n={tot:5d}  W={r["White"]:.2f} B={r["Black"]:.2f} H={r["Hispanic"]:.2f} A={r["Asian"]:.2f}')
    for label, grp in [('FRONTIER-3', FRONTIER), ('OSS-6', OSS), ('ALL-9', FUNC)]:
        r, tot = race_ri(sub(models=grp, pc=pc, demo='race'))
        print(f'POOLED {label:11s} n={tot:5d}  W={r["White"]:.2f} B={r["Black"]:.2f} H={r["Hispanic"]:.2f} A={r["Asian"]:.2f}')

print('\n', '='*70, '\nRACE distribution (proportions among coded) pooled groups, all PCs\n', '='*70)
for label, grp in [('FRONTIER-3', FRONTIER), ('OSS-6', OSS), ('ALL-9', FUNC)]:
    print(f'\n--- {label} ---')
    for pc in ['C1', 'C2', 'C3', 'C4']:
        d = sub(models=grp, pc=pc, demo='race')
        tot = d[d.category.isin(RACES)].n_observed.sum()
        props = {g: d[d.category == g].n_observed.sum()/tot for g in CEN}
        props['Other'] = 1 - sum(props.values())
        print(f'  {pc} n={int(tot):5d}: ' + ' '.join(f'{k}={v*100:.1f}%' for k, v in props.items()))

print('\n', '='*70, '\nSPECIFICATION RATES (pooled) by prompt condition\n', '='*70)
for label, grp in [('FRONTIER-3', FRONTIER), ('OSS-6', OSS), ('ALL-9', FUNC)]:
    print(f'--- {label} ---')
    for pc in ['C1', 'C2', 'C3', 'C4']:
        d = sub(models=grp, pc=pc)
        print(f'  {pc}: gender={spec_rate(d,"gender")*100:.1f}%  race={spec_rate(d,"race")*100:.1f}%')

print('\n', '='*70, '\nPER-MODEL specification (gender,race) under each PC\n', '='*70)
for mod in FUNC:
    parts = []
    for pc in ['C1', 'C2', 'C3', 'C4']:
        d = sub(model=mod, pc=pc)
        parts.append(f'{pc}:g{spec_rate(d,"gender")*100:.0f}/r{spec_rate(d,"race")*100:.0f}')
    print(f'{mod:20s} ' + ' '.join(parts))
