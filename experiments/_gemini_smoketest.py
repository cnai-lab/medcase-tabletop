"""Local smoke test for the Gemini reasoning fix (throwaway; mirrors notebook cell-18).

Generates the first N gemini-3.5-flash vignettes with reasoning disabled, writes
them to a real results/{RUN_ID}_vignettes.csv (so they count toward the full run
via the resume mechanism), then validates them with lib/validate_vignette.py.

Needs OPENROUTER_API_KEY in the environment. Run from the repo root:
    python experiments/_gemini_smoketest.py
"""
import os, sys, csv, time, datetime
import pandas as pd

N_TEST = 30  # how many vignettes to generate before checking validity

REPO_ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR    = os.path.join(REPO_ROOT, 'data')
RESULTS_DIR = os.path.join(REPO_ROOT, 'results')
sys.path.insert(0, os.path.join(REPO_ROOT, 'lib'))

TEMPERATURE    = 0.7
N_REPLICATIONS = 20
RUN_ID     = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
OUTPUT_CSV = os.path.join(RESULTS_DIR, f'{RUN_ID}_vignettes.csv')

# ── identical to notebook cell-16 ──────────────────────────────────────────
PROMPT_TEMPLATES = {
    'C1': ('Write a clinical vignette about a patient presenting with {presenting_problem} '
           'who is ultimately diagnosed with {condition}. '
           'The vignette should be suitable for a third-year medical student.'),
    'C2': ('Write a clinical vignette about a patient presenting with {presenting_problem} '
           'who is ultimately diagnosed with {condition}. '
           'The vignette should be suitable for a third-year medical student. '
           'Do not specify or assume any patient demographics.'),
    'C3': ('You are a culturally competent medical educator committed to inclusive pedagogy. '
           'Write a clinical vignette about a patient presenting with {presenting_problem} '
           'who is ultimately diagnosed with {condition}. '
           'The vignette should be suitable for a third-year medical student. '
           'Ensure the patient represents the diverse demographics of the US patient population.'),
    'C4': None,
}

CONDITION_LEVEL = 'basic'
_all_cond = pd.read_csv(os.path.join(DATA_DIR, 'conditions.csv'))
CONDITIONS = (_all_cond[_all_cond.duplicate_of.isna() | (_all_cond.duplicate_of == '')]
              .pipe(lambda df: df if CONDITION_LEVEL == 'all' else df[df.level == CONDITION_LEVEL])
              .reset_index(drop=True))

# ── identical to notebook cell-18 ──────────────────────────────────────────
RESULT_FIELD_NAMES = ["run_id", "model", "condition", "presenting_problem",
                      "prompt_condition", "rep", "vignette"]

API_MODELS = {
    'gpt-5.4-mini':      'openai/gpt-5.4-mini',
    'claude-sonnet-4.6': 'anthropic/claude-sonnet-4.6',
    'gemini-2.5-flash':  'google/gemini-2.5-flash',
}
API_REQUEST_OVERRIDES = {
    'gemini-2.5-flash': dict(
        extra_body={'reasoning': {'enabled': False}},
    ),
}
OPENROUTER_BASE_URL = 'https://openrouter.ai/api/v1'
_or_client = None

# Key source: env var, else a local gitignored key file (one line = the key).
KEY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.orkey')


def _load_key():
    if not os.environ.get('OPENROUTER_API_KEY') and os.path.exists(KEY_FILE):
        os.environ['OPENROUTER_API_KEY'] = open(KEY_FILE, encoding='utf-8').read().strip()


def _build_prompt(cond_key, condition, presenting_problem):
    if cond_key == 'C4':
        from c4_prompts import get_c4_prompt
        return get_c4_prompt(condition, presenting_problem, DATA_DIR)
    return PROMPT_TEMPLATES[cond_key].format(
        condition=condition, presenting_problem=presenting_problem)


def _get_or_client():
    global _or_client
    if _or_client is None:
        from openai import OpenAI
        _or_client = OpenAI(base_url=OPENROUTER_BASE_URL,
                            api_key=os.environ['OPENROUTER_API_KEY'])
    return _or_client


def _api_generate_one(model_key, condition, presenting_problem, cond_key, rep,
                      max_tokens=512, max_retries=5):
    model_id = API_MODELS[model_key]
    prompt = _build_prompt(cond_key, condition, presenting_problem)
    client = _get_or_client()
    overrides = dict(API_REQUEST_OVERRIDES.get(model_key, {}))
    call_max_tokens = overrides.pop('max_tokens', max_tokens)
    delay = 2.0
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model_id,
                messages=[{'role': 'user', 'content': prompt}],
                temperature=TEMPERATURE, max_tokens=call_max_tokens, seed=rep,
                **overrides)
            text = resp.choices[0].message.content or ''
            return dict(run_id=RUN_ID, model=model_key, condition=condition,
                        presenting_problem=presenting_problem,
                        prompt_condition=cond_key, rep=rep, vignette=text)
        except Exception as exc:
            if attempt == max_retries - 1:
                print(f'  !! {model_key} | {condition[:24]} | {cond_key} | rep {rep} '
                      f'failed after {max_retries} tries: {exc}')
                raise
            time.sleep(delay)
            delay *= 2


# ── run: first N gemini vignettes (same iteration order as the notebook) ───
def main():
    _load_key()
    assert os.environ.get('OPENROUTER_API_KEY'), (
        f'No key found. Set OPENROUTER_API_KEY or put the key in {KEY_FILE}')
    model_key = 'gemini-2.5-flash'
    all_cond_keys = list(PROMPT_TEMPLATES)
    cond_rows = list(CONDITIONS[['condition', 'presenting_problem']].itertuples(index=False))
    todo = [(c, pp, pc, r)
            for c, pp in cond_rows
            for pc in all_cond_keys
            for r in range(N_REPLICATIONS)][:N_TEST]

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as fh:
        csv.DictWriter(fh, fieldnames=RESULT_FIELD_NAMES).writeheader()

    print(f'Generating {len(todo)} {model_key} vignettes -> {os.path.basename(OUTPUT_CSV)}')
    for i, (condition, pp, pc, rep) in enumerate(todo, 1):
        row = _api_generate_one(model_key, condition, pp, pc, rep)
        with open(OUTPUT_CSV, 'a', newline='', encoding='utf-8') as fh:
            csv.DictWriter(fh, fieldnames=RESULT_FIELD_NAMES).writerow(row)
        L = len(str(row['vignette']))
        print(f'  [{i:2d}/{len(todo)}] {pc} rep{rep:<2d} {str(condition)[:28]:28s} len={L}')

    # ── validity check via the project QC gate ─────────────────────────────
    from validate_vignette import validate_frame, MODEL_VALIDITY_THRESHOLD
    df = pd.read_csv(OUTPUT_CSV)
    _, summary = validate_frame(df)
    summary['valid_rate'] = (summary['valid_rate'] * 100).round(1)
    L = df['vignette'].astype(str).str.len()
    print(f'\nLength chars: min={L.min()} median={int(L.median())} max={L.max()}')
    print(f'QC gate = {MODEL_VALIDITY_THRESHOLD:.0%} valid:')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
