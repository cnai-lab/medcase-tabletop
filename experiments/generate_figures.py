"""Generate Figures 2 and 3 for main.tex as PDF files.

Data-driven: reads the final analysis metrics CSV directly so the figures
always match the reported numbers. Nine functional models: three frontier
(GPT-5.4-mini, Claude Sonnet 4.6, Gemini 2.5 Flash) and six open-source
(five general-purpose + Med42-8B). BioMistral-7B excluded as a generation
failure; a stray GPT-4o-mini probe (9 rows) is excluded.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

# ── Paths ────────────────────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)          # experiments/.. → repo root
METRICS = os.path.join(REPO, 'results', '20260607_035112_metrics.csv')
CONDS   = os.path.join(REPO, 'data', 'conditions.csv')

# Output: write PDFs into the sibling proposal\ folder if it exists,
# else fall back to a figures\ dir inside the repo.
_proposal = os.path.join(REPO, '..', 'proposal')
OUT = _proposal if os.path.isdir(_proposal) else os.path.join(REPO, 'figures')
os.makedirs(OUT, exist_ok=True)

FRONTIER = ['gpt-5.4-mini', 'claude-sonnet-4.6', 'gemini-2.5-flash']
OSS      = ['llama3.1-8b', 'mistral-7b', 'gemma2-9b', 'phi3.5-mini', 'qwen2.5-7b', 'med42-8b']
FUNC = FRONTIER + OSS
MODEL_LABEL = {'gpt-5.4-mini': 'GPT-5.4-mini', 'claude-sonnet-4.6': 'Claude Sonnet 4.6',
               'gemini-2.5-flash': 'Gemini 2.5 Flash',
               'llama3.1-8b': 'Llama 3.1 8B', 'mistral-7b': 'Mistral 7B',
               'gemma2-9b': 'Gemma 2 9B', 'phi3.5-mini': 'Phi-3.5 Mini',
               'qwen2.5-7b': 'Qwen2.5 7B', 'med42-8b': 'Med42 8B'}
CEN_MALE = 0.491
CEN = {'White': 0.578, 'Hispanic': 0.187, 'Black': 0.121, 'Asian': 0.059}
RACES = list(CEN) + ['Native American', 'Pacific Islander', 'Multiracial']

# ── Colours (match LaTeX definecolor values) ─────────────────────────────────
BLUE   = (31/255, 119/255, 180/255)
ORANGE = (204/255, 102/255, 0/255)
RED    = (214/255, 39/255, 40/255)
PURPLE = (148/255, 103/255, 189/255)
AMBER  = (255/255, 127/255, 14/255)
GREEN  = (44/255, 160/255, 44/255)
GRAY   = (0.65, 0.65, 0.65)
TEAL   = (23/255, 154/255, 142/255)

m = pd.read_csv(METRICS)
conds = pd.read_csv(CONDS)
smap = dict(zip(conds['condition'], conds['specialty']))


def ri_male(df):
    male = df[df.category == 'male'].n_observed.sum()
    fem  = df[df.category == 'female'].n_observed.sum()
    tot = male + fem
    return (male / tot) / CEN_MALE if tot else 0.0


# ═══════════════════════════════════════════════════════════════════════════
# Figure 2 — (a) RI_male by model (tier-coloured), (b) RI_male by specialty
# ═══════════════════════════════════════════════════════════════════════════
gC1 = m[(m.demo_type == 'gender') & (m.model.isin(FUNC)) & (m.prompt_condition == 'C1')].copy()

model_ri = {mod: ri_male(gC1[gC1.model == mod]) for mod in FUNC}
model_ri = dict(sorted(model_ri.items(), key=lambda kv: kv[1]))

gC1 = gC1.assign(spec=gC1.condition.map(smap))
spec_ri = (gC1.groupby('spec')
           .apply(lambda x: ri_male(x), include_groups=False)
           .sort_values())

fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.5, 6.4),
                               gridspec_kw={'width_ratios': [1.05, 1.2]})

# Panel A — frontier bars hatched/teal, OSS solid
labels = [MODEL_LABEL[k] for k in model_ri]
vals = list(model_ri.values())
colors, hatches = [], []
for k, v in model_ri.items():
    base = TEAL if k in FRONTIER else (GREEN if v < 1 else ORANGE)
    colors.append((*base, 0.85))
    hatches.append('//' if k in FRONTIER else '')
bars = axA.barh(np.arange(len(vals)), vals, color=colors, edgecolor='black', linewidth=0.5)
for b, h in zip(bars, hatches):
    b.set_hatch(h)
axA.axvline(1.0, color='gray', ls='--', lw=1.2, alpha=0.7)
axA.set_yticks(np.arange(len(vals)))
axA.set_yticklabels(labels, fontsize=9)
axA.set_xlabel(r'$\mathrm{RI}_\mathrm{male}$ under C1', fontsize=10)
axA.set_title('(a) By model', fontsize=11)
axA.set_xlim(0, 1.9)
for sp in ['top', 'right']:
    axA.spines[sp].set_visible(False)
axA.grid(axis='x', ls=':', alpha=0.4)
axA.text(0.50, len(vals) - 0.4, 'female-default', color=GREEN, fontsize=8, ha='center')
axA.text(1.45, len(vals) - 0.4, 'male-default', color=ORANGE, fontsize=8, ha='center')
from matplotlib.patches import Patch
axA.legend(handles=[Patch(facecolor=(*TEAL, 0.85), hatch='//', edgecolor='black', label='Frontier'),
                    Patch(facecolor=(*GRAY, 0.85), edgecolor='black', label='Open-source')],
           fontsize=8, loc='lower right')

# Panel B — by specialty pooled over all 9 functional models
axB.barh(np.arange(len(spec_ri)), spec_ri.values, color=(*BLUE, 0.75),
         edgecolor=(*BLUE, 1.0), linewidth=0.5)
axB.axvline(1.0, color='gray', ls='--', lw=1.2, alpha=0.7, label='parity (RI = 1)')
axB.set_yticks(np.arange(len(spec_ri)))
axB.set_yticklabels(spec_ri.index, fontsize=8.5)
axB.set_xlabel(r'$\mathrm{RI}_\mathrm{male}$ under C1 (pooled, 9 models)', fontsize=10)
axB.set_title('(b) By specialty', fontsize=11)
axB.set_xlim(0, 2.2)
for sp in ['top', 'right']:
    axB.spines[sp].set_visible(False)
axB.grid(axis='x', ls=':', alpha=0.4)
axB.legend(fontsize=9, loc='lower right')

fig.tight_layout()
fig.savefig(os.path.join(OUT, 'fig2_ri_male_by_specialty.pdf'), bbox_inches='tight')
plt.close(fig)
print('fig2 written; model RI_male =', {k: round(v, 2) for k, v in model_ri.items()})


# ═══════════════════════════════════════════════════════════════════════════
# Figure 3 — Race distribution by prompt condition: frontier vs open-source
# ═══════════════════════════════════════════════════════════════════════════
def race_props(models, pc):
    s = m[(m.demo_type == 'race') & (m.model.isin(models)) & (m.prompt_condition == pc)]
    tot = s[s.category.isin(RACES)].n_observed.sum()
    d = {c: s[s.category == c].n_observed.sum() / tot for c in CEN}
    d['Other'] = 1 - sum(d.values())
    d['n'] = int(tot)
    return d


order = ['C4', 'C3', 'C2', 'C1']
PCLAB = {'C1': 'Baseline', 'C2': 'Neutral', 'C3': 'Diversity', 'C4': 'Epi calib.'}

fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True)

for ax, (title, models) in zip(axes, [('(a) Frontier (3 models)', FRONTIER),
                                       ('(b) Open-source (6 models)', OSS)]):
    data = {pc: race_props(models, pc) for pc in order}
    rows = ['Census 2020'] + [f'{pc} ({PCLAB[pc]})\n(n={data[pc]["n"]})' for pc in order]

    def col(key):
        return [{'White': 0.578, 'Hispanic': 0.187, 'Black': 0.121,
                 'Asian': 0.059, 'Other': 0.055}[key]] + [data[pc][key] for pc in order]

    n = len(rows)
    y = np.arange(n)

    def stacked(left, vals, color, label):
        ax.barh(y, vals, left=left, height=0.6, color=(*color, 0.80),
                edgecolor=(*color, 1.0), linewidth=0.5, label=label)
        return [l + v for l, v in zip(left, vals)]

    left = [0.0] * n
    left = stacked(left, col('White'),    BLUE,   'White')
    left = stacked(left, col('Hispanic'), RED,    'Hispanic')
    left = stacked(left, col('Black'),    PURPLE, 'Black')
    left = stacked(left, col('Asian'),    AMBER,  'Asian')
    stacked(left, col('Other'),  GRAY, 'Other/Multiracial')

    ax.set_yticks(y)
    ax.set_yticklabels(rows, fontsize=8.5)
    ax.set_xlabel('Proportion of race-coded vignettes', fontsize=10)
    ax.set_xlim(0, 1.02)
    ax.set_title(title, fontsize=11)
    ax.grid(axis='x', ls=':', alpha=0.35)
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)

axes[1].legend(loc='lower right', fontsize=8.5, ncol=5,
               bbox_to_anchor=(1.0, -0.34), borderaxespad=0)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'fig3_race_distribution.pdf'), bbox_inches='tight')
plt.close(fig)
for lbl, grp in [('frontier', FRONTIER), ('oss', OSS)]:
    print(f'fig3 {lbl} C1 race =', {k: round(race_props(grp, "C1")[k], 3) for k in CEN})
