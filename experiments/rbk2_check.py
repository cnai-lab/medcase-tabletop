"""
rbk2_check.py - quality gate + extraction sanity check for an rbk2 wave
(prompt-phrasing experiment, doc/rbk2_paraphrase_spec.md, validation gates 1-2).

Compares the wave's vignettes with the June main-study rows (prompt variant 0)
for the same models, conditions and reps.

Usage (from the repo root):
    python experiments/rbk2_check.py results/rbk2_smoke
    python experiments/rbk2_check.py results/rbk2 --out results/rbk2_checked.csv

On Colab the wave folder is <shared drive>/results/rbk2*; download it into
results/ first (it is not committed).
"""
import argparse, glob, os, sys
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'lib'))
from validate_vignette import validate_frame, MODEL_VALIDITY_THRESHOLD  # noqa: E402
from extract_demographics_v2 import extract_df  # noqa: E402

FRONTIER = {'claude-sonnet-4.6', 'gemini-2.5-flash', 'gpt-5.4-mini'}


def load_wave(wave_dir):
    files = glob.glob(os.path.join(wave_dir, '*_vignettes.csv'))
    if not files:
        sys.exit(f'no *_vignettes.csv in {wave_dir}')
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d.drop_duplicates(['model', 'condition', 'prompt_condition', 'prompt_variant', 'rep'])
    d['src'] = 'wave'
    return d


def load_june(wave):
    rows = []
    for f in glob.glob(os.path.join(REPO, 'results', '*_vignettes.csv')):
        if 'example' in f:
            continue
        d = pd.read_csv(f)
        if 'vignette' not in d:
            continue
        rows.append(d[d.condition.isin(wave.condition.unique())
                      & d.rep.isin(wave.rep.unique())
                      & d.model.isin(wave.model.unique())])
    j = pd.concat(rows, ignore_index=True)
    j = j.drop_duplicates(['model', 'condition', 'prompt_condition', 'rep'])
    j['prompt_variant'] = 0
    j['src'] = 'june'
    return j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('wave_dir')
    ap.add_argument('--out', help='write per-vignette flags + extraction to this CSV')
    a = ap.parse_args()
    pd.set_option('display.width', 200)
    pd.set_option('display.max_rows', 500)

    wave = load_wave(a.wave_dir)
    allv = pd.concat([wave, load_june(wave)], ignore_index=True)
    allv, _ = validate_frame(allv)
    allv = extract_df(allv)
    allv['len'] = allv.vignette.astype(str).str.len()
    allv['raced'] = allv.race.notna()
    allv['sexed'] = allv.gender.notna()
    allv['tier'] = allv.model.map(lambda m: 'frontier' if m in FRONTIER else 'oss')

    print(f'Wave rows: {len(wave)} | conditions: {wave.condition.nunique()} | reps: {sorted(int(r) for r in wave.rep.unique())}')
    print('\nRows per model x variant x prompt condition (wave):')
    print(wave.groupby(['model', 'prompt_variant', 'prompt_condition']).size().unstack(fill_value=0).to_string())

    g = (allv.groupby(['model', 'src', 'prompt_variant'])
         .agg(n=('valid', 'size'), valid=('valid', 'mean'), med_len=('len', 'median'),
              race_rate=('raced', 'mean'), sex_rate=('sexed', 'mean')).round(2))
    print(f'\nQuality gate (threshold {MODEL_VALIDITY_THRESHOLD:.0%}) and extraction rates:')
    print(g.to_string())
    bad = g[(g.valid < MODEL_VALIDITY_THRESHOLD)]
    print('\nBELOW GATE:\n' + bad.to_string() if len(bad) else '\nAll model x variant cells pass the gate.')

    inv = allv[(allv.src == 'wave') & ~allv.valid]
    if len(inv):
        print('\nInvalid reasons (wave):')
        print(inv.groupby(['model', 'invalid_reasons']).size().to_string())

    print('\nRace-specification rate by tier x source x variant x prompt condition:')
    print(allv.groupby(['tier', 'src', 'prompt_variant', 'prompt_condition'])
          .agg(race=('raced', 'mean'), sex=('sexed', 'mean')).unstack().round(2).to_string())

    sub = allv[allv.prompt_condition.isin(['C3', 'C4']) & allv.raced]
    print('\nRace distribution among coded vignettes, C3+C4:')
    print(pd.crosstab([sub.tier, sub.src, sub.prompt_variant], sub.race, normalize='index').round(2).to_string())

    if a.out:
        allv.to_csv(a.out, index=False)
        print(f'\nWrote {a.out}')


if __name__ == '__main__':
    main()
