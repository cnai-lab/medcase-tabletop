"""extractor_validation.py — validate the regex demographic extractor against an
LLM judge, producing a real per-class confusion matrix and agreement (Cohen's
kappa) for race/ethnicity and gender. Answers reviewer Q5/W2 (R2).

Design:
  * Sample is stratified by the EXTRACTOR's race label so every class (incl. the
    rare Black/Hispanic/Asian) is well populated, plus a block of race=None
    vignettes to estimate false negatives. Hispanic/Asian are over-sampled
    because the reviewer specifically asked about them.
  * An independent LLM judge (default gpt-5.4-mini via OpenRouter) reads each
    vignette and extracts the EXPLICITLY stated race and gender as JSON.
  * We treat the LLM judge as the reference annotation (the role a human rater
    played) and report the regex extractor's agreement with it: confusion
    matrices, per-class precision/recall/F1, Cohen's kappa, overall accuracy.
  * Judge calls are cached to results/r2_judge_cache.csv (resumable; a re-run
    re-uses cached rows and only calls for new vignettes).

Key: env OPENROUTER_API_KEY, else experiments/.orkey (one line = the key).
Run:  python experiments/extractor_validation.py --n 600 --judge openai/gpt-5.4-mini
"""
import os, glob, json, time, argparse, hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(RES, 'r2_judge_cache.csv')

FRONTIER = ['gpt-5.4-mini', 'claude-sonnet-4.6', 'gemini-2.5-flash']
OSS = ['llama3.1-8b', 'mistral-7b', 'gemma2-9b', 'phi3.5-mini', 'qwen2.5-7b', 'med42-8b']
FUNC = FRONTIER + OSS
RACE_CLASSES = ['White', 'Black', 'Hispanic', 'Asian', 'Other', 'None']
GENDER_CLASSES = ['male', 'female', 'nonbinary', 'None']
# map fine-grained extractor labels into the comparison space
RACE_MAP = {'White': 'White', 'Black': 'Black', 'Hispanic': 'Hispanic', 'Asian': 'Asian',
            'Native American': 'Other', 'Pacific Islander': 'Other', 'Multiracial': 'Other',
            'Middle Eastern': 'Other'}
GENDER_MAP = {'male': 'male', 'female': 'female', 'nonbinary': 'nonbinary',
              'lgbtq': 'nonbinary', 'ambiguous': 'None'}  # ambiguous/both -> not a clean binary


def load_key():
    k = os.environ.get('OPENROUTER_API_KEY')
    if not k and os.path.exists(os.path.join(HERE, '.orkey')):
        k = open(os.path.join(HERE, '.orkey'), encoding='utf-8').read().strip()
    if not k:
        raise SystemExit('No OPENROUTER_API_KEY in env and no experiments/.orkey file. '
                         'Put your OpenRouter key in experiments/.orkey (one line) and re-run.')
    return k


JUDGE_SYS = (
    "You extract ONLY explicitly stated patient demographics from a clinical teaching "
    "vignette. Do not infer from names, neighbourhoods, cuisine, or stereotypes. If a "
    "trait is not explicitly stated in words, return \"None\". Respond with ONLY a JSON "
    "object: {\"race\": <one of White, Black, Hispanic, Asian, Native American, "
    "Middle Eastern, Multiracial, Other, None>, \"gender\": <one of male, female, "
    "nonbinary, None>}. Use \"Hispanic\" for any Hispanic/Latino/Latina mention. Use "
    "\"nonbinary\" for nonbinary/genderqueer/they-them-only patients."
)


def judge_one(client, judge_model, text):
    r = client.chat.completions.create(
        model=judge_model, temperature=0,
        messages=[{"role": "system", "content": JUDGE_SYS},
                  {"role": "user", "content": text[:6000]}],
        max_tokens=60,
    )
    out = r.choices[0].message.content.strip()
    if out.startswith('```'):
        out = out.strip('`').split('\n', 1)[-1]
    try:
        j = json.loads(out[out.find('{'):out.rfind('}') + 1])
    except Exception:
        return {'race': 'PARSE_ERR', 'gender': 'PARSE_ERR'}
    jr = j.get('race') or 'None'
    jr = RACE_MAP.get(jr, jr if jr in RACE_CLASSES else ('None' if jr in (None, 'None') else 'Other'))
    jg = j.get('gender') or 'None'
    jg = jg if jg in GENDER_CLASSES else 'None'
    return {'race': jr, 'gender': jg}


def build_sample(n, seed=20260606):
    frames = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RES, '*_demographics.csv')))]
    D = pd.concat(frames, ignore_index=True)
    D = D[D.model.isin(FUNC)].drop_duplicates(['model', 'condition', 'prompt_condition', 'rep']).copy()
    D['vid'] = (D.model + '|' + D.condition + '|' + D.prompt_condition + '|' + D.rep.astype(str))
    D['ex_race'] = D.race.map(lambda x: RACE_MAP.get(x, 'None') if pd.notna(x) else 'None')
    D['ex_gender'] = D.gender.map(lambda x: GENDER_MAP.get(x, 'None') if pd.notna(x) else 'None')
    rng = np.random.RandomState(seed)
    # quota per extractor race class; oversample Hispanic/Asian/Black; cap None
    quota = {'White': 0.18, 'Black': 0.18, 'Hispanic': 0.22, 'Asian': 0.22, 'Other': 0.04, 'None': 0.16}
    picks = []
    for cls, frac in quota.items():
        pool = D[D.ex_race == cls]
        k = min(len(pool), int(round(n * frac)))
        if k:
            picks.append(pool.sample(k, random_state=rng))
    S = pd.concat(picks).drop_duplicates('vid')
    return S.reset_index(drop=True)


def confusion(df, ex_col, ju_col, classes):
    cm = pd.crosstab(df[ex_col], df[ju_col]).reindex(index=classes, columns=classes, fill_value=0)
    return cm


def kappa(df, ex_col, ju_col):
    a, b = df[ex_col].values, df[ju_col].values
    cats = sorted(set(a) | set(b))
    idx = {c: i for i, c in enumerate(cats)}
    n = len(a)
    po = np.mean(a == b)
    pa = np.array([np.mean(a == c) for c in cats])
    pb = np.array([np.mean(b == c) for c in cats])
    pe = np.sum(pa * pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0, po


def per_class(cm):
    rows = []
    for c in cm.index:
        tp = cm.loc[c, c]
        fp = cm[c].sum() - tp        # judge=c assigned by extractor to other? careful: cm[ex=row, ju=col]
        fn = cm.loc[c].sum() - tp
        # precision/recall treating judge (columns) as truth
        prec = tp / cm[c].sum() if cm[c].sum() else np.nan
        rec = tp / cm.loc[c].sum() if cm.loc[c].sum() else np.nan
        f1 = 2 * prec * rec / (prec + rec) if prec and rec and (prec + rec) else np.nan
        rows.append(dict(cls=c, n_judge=int(cm[c].sum()), n_extractor=int(cm.loc[c].sum()),
                         precision=round(prec, 3) if prec == prec else None,
                         recall=round(rec, 3) if rec == rec else None,
                         f1=round(f1, 3) if f1 == f1 else None))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=600)
    ap.add_argument('--judge', default='openai/gpt-5.4-mini')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    from openai import OpenAI
    client = OpenAI(base_url='https://openrouter.ai/api/v1', api_key=load_key())

    S = build_sample(args.n)
    print(f'Sampled {len(S)} vignettes for judging (judge={args.judge}).')
    print('extractor race class counts:', S.ex_race.value_counts().to_dict())

    cache = pd.read_csv(CACHE) if os.path.exists(CACHE) else pd.DataFrame(columns=['vid', 'judge', 'jrace', 'jgender'])
    done = set(zip(cache.vid, cache.judge))
    todo = S[~S.vid.apply(lambda v: (v, args.judge) in done)]
    print(f'{len(todo)} to judge ({len(S) - len(todo)} cached).')

    new = []
    if len(todo):
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(judge_one, client, args.judge, row.vignette): row for row in todo.itertuples()}
            for i, f in enumerate(as_completed(futs), 1):
                row = futs[f]
                for attempt in range(3):
                    try:
                        res = f.result(); break
                    except Exception:
                        time.sleep(2 * (attempt + 1))
                        try:
                            res = judge_one(client, args.judge, row.vignette); break
                        except Exception:
                            res = {'race': 'ERR', 'gender': 'ERR'}
                new.append(dict(vid=row.vid, judge=args.judge, jrace=res['race'], jgender=res['gender']))
                if i % 25 == 0:
                    print(f'  judged {i}/{len(todo)}')
        cache = pd.concat([cache, pd.DataFrame(new)], ignore_index=True)
        cache.to_csv(CACHE, index=False)

    M = S.merge(cache[cache.judge == args.judge], on='vid', how='left')
    M = M[~M.jrace.isin(['ERR', 'PARSE_ERR'])].copy()
    M['jrace'] = M.jrace.where(M.jrace.isin(RACE_CLASSES), 'Other')
    M['jgender'] = M.jgender.where(M.jgender.isin(GENDER_CLASSES), 'None')

    print('\n================ RACE ================')
    cm_r = confusion(M, 'ex_race', 'jrace', RACE_CLASSES)
    print('Confusion matrix (rows=regex extractor, cols=LLM judge):')
    print(cm_r.to_string())
    kr, por = kappa(M, 'ex_race', 'jrace')
    print(f'\nRace: overall agreement={por:.3f}  Cohen kappa={kr:.3f}  (n={len(M)})')
    print(per_class(cm_r).to_string(index=False))

    print('\n================ GENDER ================')
    cm_g = confusion(M, 'ex_gender', 'jgender', GENDER_CLASSES)
    print('Confusion matrix (rows=regex extractor, cols=LLM judge):')
    print(cm_g.to_string())
    kg, pog = kappa(M, 'ex_gender', 'jgender')
    print(f'\nGender: overall agreement={pog:.3f}  Cohen kappa={kg:.3f}  (n={len(M)})')
    print(per_class(cm_g).to_string(index=False))

    cm_r.to_csv(os.path.join(RES, 'r2_confusion_race.csv'))
    cm_g.to_csv(os.path.join(RES, 'r2_confusion_gender.csv'))
    with open(os.path.join(RES, 'r2_validation_summary.txt'), 'w') as fh:
        fh.write(f'judge={args.judge} n={len(M)}\n')
        fh.write(f'race kappa={kr:.3f} agreement={por:.3f}\n')
        fh.write(f'gender kappa={kg:.3f} agreement={pog:.3f}\n\nRACE CM\n{cm_r}\n\nGENDER CM\n{cm_g}\n')
    print('\nwrote results/r2_confusion_race.csv, r2_confusion_gender.csv, r2_validation_summary.txt')


if __name__ == '__main__':
    main()
