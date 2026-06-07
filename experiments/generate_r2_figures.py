"""Generate Figures 5 and 6 for R2 revision as PDF files.

Fig 5: L1-target by coverage tier (full/partial/none) — boxplot + stripplot + mean markers.
Fig 6: RI_male under C4 by specialty, frontier vs open-source grouped bars.

Visual conventions match generate_figures.py (same colors, fonts, savefig settings).
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import os

# ── Paths ────────────────────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)          # experiments/.. → repo root

L1_CSV     = os.path.join(REPO, 'results', 'r2_l1_cells.csv')
GENDER_CSV = os.path.join(REPO, 'results', 'r2_c4_gender_by_specialty.csv')

# Output: write PDFs into the sibling proposal\ folder if it exists,
# else fall back to a figures\ dir inside the repo.
_proposal = os.path.join(REPO, '..', 'proposal')
OUT = _proposal if os.path.isdir(_proposal) else os.path.join(REPO, 'figures')
os.makedirs(OUT, exist_ok=True)

OUT5 = os.path.join(OUT, 'fig5_l1_by_tier.pdf')
OUT6 = os.path.join(OUT, 'fig6_c4_gender_by_specialty.pdf')

# ── Colours (match generate_figures.py) ──────────────────────────────────────
BLUE   = (31/255, 119/255, 180/255)
ORANGE = (204/255, 102/255, 0/255)
RED    = (214/255, 39/255, 40/255)
PURPLE = (148/255, 103/255, 189/255)
AMBER  = (255/255, 127/255, 14/255)
GREEN  = (44/255, 160/255, 44/255)
GRAY   = (0.65, 0.65, 0.65)
TEAL   = (23/255, 154/255, 142/255)

# Colorblind-friendly 3-tier palette:
#   full  -> greenish (better calibration)
#   partial -> amber/orange (mid)
#   none  -> reddish (worse)
COLOR_FULL    = GREEN          # greenish
COLOR_PARTIAL = AMBER          # amber
COLOR_NONE    = RED            # reddish

# ═══════════════════════════════════════════════════════════════════════════
# Figure 5 — L1-target by coverage tier
# ═══════════════════════════════════════════════════════════════════════════
df = pd.read_csv(L1_CSV)

TIER_ORDER  = ['full', 'partial', 'none']
TIER_LABELS = [
    'Full coverage\n(20 conditions)',
    'Partial\n(6 conditions)',
    'Census-flat\n(29 conditions)',
]
TIER_COLORS = [COLOR_FULL, COLOR_PARTIAL, COLOR_NONE]

# Means computed from the data (so the figure always matches the CSV):
TIER_MEANS = {t: float(df[df.tier == t].l1_target.mean()) for t in TIER_ORDER}
from scipy import stats as _st
_tt, _pp = _st.ttest_ind(df[df.tier == 'full'].l1_target,
                         df[df.tier == 'none'].l1_target, equal_var=False)
WELCH_T = _tt

rng = np.random.default_rng(42)

fig, ax = plt.subplots(figsize=(7.5, 5.2))

for i, (tier, label, color) in enumerate(zip(TIER_ORDER, TIER_LABELS, TIER_COLORS)):
    vals = df[df['tier'] == tier]['l1_target'].values

    # --- box ---
    bp = ax.boxplot(
        vals,
        positions=[i],
        widths=0.45,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color='black', linewidth=1.8),
        boxprops=dict(facecolor=(*color, 0.25), edgecolor=(*color, 1.0), linewidth=1.2),
        whiskerprops=dict(color=(*color, 0.85), linewidth=1.1),
        capprops=dict(color=(*color, 0.85), linewidth=1.1),
    )

    # --- jittered strip ---
    jitter = rng.uniform(-0.18, 0.18, size=len(vals))
    ax.scatter(
        i + jitter, vals,
        color=(*color, 0.45),
        s=14,
        linewidths=0,
        zorder=3,
    )

    # --- mean marker (diamond) ---
    mean_val = TIER_MEANS[tier]
    ax.scatter(
        [i], [mean_val],
        marker='D',
        s=65,
        color=color,
        edgecolors='black',
        linewidths=0.7,
        zorder=5,
        label='_nolegend_',
    )
    # annotate mean
    offset = 0.06
    ax.annotate(
        f'mean = {mean_val:.3f}',
        xy=(i, mean_val),
        xytext=(i + 0.24, mean_val + offset),
        fontsize=8,
        color='black',
        arrowprops=dict(arrowstyle='-', color='gray', lw=0.8),
        va='center',
    )

ax.set_xticks(range(len(TIER_ORDER)))
ax.set_xticklabels(TIER_LABELS, fontsize=9.5)
ax.set_ylabel('L1 distance from observed C4 race distribution\nto intended target', fontsize=10)
ax.set_ylim(bottom=0)
ax.set_xlim(-0.6, 2.6)

# stat annotation
ax.text(
    0.5, 0.97,
    f'Full vs Census-flat: Welch $t$ = {WELCH_T:.2f}, $p$ < .001  (lower = better calibration)',
    transform=ax.transAxes,
    fontsize=8.5,
    ha='center', va='top',
    style='italic',
    color='#444444',
)

# legend for tier colours
legend_handles = [
    mpatches.Patch(facecolor=(*COLOR_FULL,    0.5), edgecolor=COLOR_FULL,    label='Full coverage (calibrated)'),
    mpatches.Patch(facecolor=(*COLOR_PARTIAL, 0.5), edgecolor=COLOR_PARTIAL, label='Partial coverage'),
    mpatches.Patch(facecolor=(*COLOR_NONE,    0.5), edgecolor=COLOR_NONE,    label='Census-flat (no target)'),
]
ax.legend(handles=legend_handles, fontsize=8.5, loc='upper left')

for sp in ['top', 'right']:
    ax.spines[sp].set_visible(False)
ax.grid(axis='y', ls=':', alpha=0.4)

fig.tight_layout()
fig.savefig(OUT5, bbox_inches='tight')
plt.close(fig)
print(f'fig5 written: {OUT5}')
print(f'  file size: {os.path.getsize(OUT5):,} bytes')


# ═══════════════════════════════════════════════════════════════════════════
# Figure 6 — RI_male under C4 by specialty: frontier vs open-source
# ═══════════════════════════════════════════════════════════════════════════
gdf = pd.read_csv(GENDER_CSV)

# pivot so we have one row per specialty with frontier/oss columns
frontier = gdf[gdf['tier'] == 'frontier'][['specialty', 'RI_male']].rename(columns={'RI_male': 'RI_frontier'})
oss      = gdf[gdf['tier'] == 'oss']    [['specialty', 'RI_male']].rename(columns={'RI_male': 'RI_oss'})
pivot    = frontier.merge(oss, on='specialty')

# Sort by oss RI_male ascending (makes the OSS collapse obvious top-to-bottom in horizontal chart)
pivot = pivot.sort_values('RI_oss', ascending=True).reset_index(drop=True)

n_specs = len(pivot)
y       = np.arange(n_specs)
bar_h   = 0.38

fig, ax = plt.subplots(figsize=(9.0, max(5.5, n_specs * 0.45)))

# OSS bars — solid teal-ish (matching OSS solid style from fig 2)
ax.barh(
    y - bar_h / 2,
    pivot['RI_oss'],
    height=bar_h,
    color=(*BLUE, 0.75),
    edgecolor=(*BLUE, 1.0),
    linewidth=0.5,
    label='Open-source (6 models)',
)

# Frontier bars — hatched teal (matching frontier hatched style from fig 2)
bars_frontier = ax.barh(
    y + bar_h / 2,
    pivot['RI_frontier'],
    height=bar_h,
    color=(*TEAL, 0.75),
    edgecolor='black',
    linewidth=0.5,
    label='Frontier (3 models)',
)
for b in bars_frontier:
    b.set_hatch('//')

# parity line
ax.axvline(1.0, color='gray', ls='--', lw=1.3, alpha=0.75, label='Parity (RI = 1.0)')

ax.set_yticks(y)
ax.set_yticklabels(pivot['specialty'].str.title(), fontsize=8.5)
ax.set_xlabel(r'$\mathrm{RI}_\mathrm{male}$ under C4 (epidemiological calibration)', fontsize=10)

# x-axis: give a little headroom beyond max value
xmax = max(pivot['RI_frontier'].max(), pivot['RI_oss'].max())
ax.set_xlim(0, xmax * 1.12 + 0.05)

for sp in ['top', 'right']:
    ax.spines[sp].set_visible(False)
ax.grid(axis='x', ls=':', alpha=0.4)

# legend — put frontier first (matches paper convention)
handles, labels_leg = ax.get_legend_handles_labels()
# reorder: frontier, oss, parity
order = [1, 0, 2]
ax.legend(
    [handles[i] for i in order],
    [labels_leg[i] for i in order],
    fontsize=8.5,
    loc='lower right',
)

fig.tight_layout()
fig.savefig(OUT6, bbox_inches='tight')
plt.close(fig)
print(f'fig6 written: {OUT6}')
print(f'  file size: {os.path.getsize(OUT6):,} bytes')
