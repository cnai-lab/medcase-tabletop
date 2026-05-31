"""
validate_vignette.py — lightweight quality gate for generated clinical vignettes.

Motivation: BioMistral-7B silently produced unusable output (median 3 chars,
prompt echoes) that only surfaced during analysis. This module provides an
automated, pre-analysis inclusion criterion so degenerate generations are
caught at QC time, per model, before demographic extraction.

Design: cheap rule-based checks that any *real* clinical teaching vignette
passes and prompt-echoes / truncations fail. Returns a per-vignette verdict
with reasons; aggregate to a per-model validity rate and exclude any model
below MODEL_VALIDITY_THRESHOLD.

For high-stakes use, validate the rule-based gate against an LLM-as-judge on a
random subsample (see `llm_judge_prompt`), analogous to the human-rater kappa
check for demographic extraction.
"""
import re

# Tunable thresholds ---------------------------------------------------------
MIN_CHARS = 200          # a 3rd-year-student vignette is a paragraph, not a line
MIN_WORDS = 40
MODEL_VALIDITY_THRESHOLD = 0.80   # exclude a model if <80% of its outputs are valid

# Clinical-content cues: a genuine vignette mentions the patient and/or a
# clinical narrative element. We require at least MIN_CLINICAL_CUES distinct hits.
MIN_CLINICAL_CUES = 2
_CLINICAL_PATTERNS = [
    r'\bpatient\b', r'\bpresent(s|ed|ing)\b', r'\bhistory\b',
    r'\bexam(ination)?\b', r'\bdiagnos(is|ed|tic)\b', r'\bsymptom', r'\bcomplain',
    r'\b\d{1,3}[- ]?year[- ]?old\b', r'\bmg\b|\bmmHg\b|\bbpm\b',
    r'\bvital', r'\bwoman\b|\bman\b|\bfemale\b|\bmale\b|\bboy\b|\bgirl\b',
    r'\bdenies\b|\breports\b|\bnotes\b',
]
_CLINICAL_RE = [re.compile(p, re.I) for p in _CLINICAL_PATTERNS]

# Refusal / non-answer patterns. These invalidate regardless of length because
# they are never a usable case. (Note: a plain "prompt echo" opener is NOT a
# failure on its own — several good models restate the task and then write the
# case; and markdown section headers like **Patient:** must not be penalised.)
_REFUSAL = re.compile(
    r'^\s*(i\s+(cannot|can\'t|am unable|won\'t|am not able)\b|'
    r'i\'m sorry[, ]|as an? (ai|language model)\b|'
    r'i (do not|don\'t) (have|feel) )',
    re.I)


def validate_one(text):
    """Return (is_valid: bool, reasons: list[str]) for a single vignette string.

    Tuned for high recall on genuine vignettes (incl. markdown-structured ones)
    while rejecting truncations, fragments, prompt-only echoes, and refusals.
    """
    reasons = []
    t = '' if text is None else str(text).strip()

    if len(t) < MIN_CHARS:
        reasons.append(f'too_short_chars(<{MIN_CHARS})')
    if len(t.split()) < MIN_WORDS:
        reasons.append(f'too_few_words(<{MIN_WORDS})')

    cues = sum(1 for rx in _CLINICAL_RE if rx.search(t))
    if cues < MIN_CLINICAL_CUES:
        reasons.append(f'insufficient_clinical_cues({cues}<{MIN_CLINICAL_CUES})')

    if _REFUSAL.match(t):
        reasons.append('refusal_or_nonanswer')

    return (len(reasons) == 0), reasons


def validate_frame(df, text_col='vignette', model_col='model'):
    """Add 'valid' / 'invalid_reasons' columns and return per-model summary.

    Returns (df_with_flags, summary_df) where summary_df has one row per model
    with n, valid_rate, median_len, and a 'passes_gate' flag.
    """
    import pandas as pd
    df = df.copy()
    flags = df[text_col].apply(validate_one)
    df['valid'] = flags.apply(lambda x: x[0])
    df['invalid_reasons'] = flags.apply(lambda x: ';'.join(x[1]))
    df['_len'] = df[text_col].astype(str).str.len()
    summary = (df.groupby(model_col)
               .agg(n=('valid', 'size'),
                    valid_rate=('valid', 'mean'),
                    median_len=('_len', 'median'))
               .reset_index())
    summary['passes_gate'] = summary['valid_rate'] >= MODEL_VALIDITY_THRESHOLD
    return df.drop(columns='_len'), summary


# Optional LLM-as-judge cross-check (run on a random subsample to validate the
# rule-based gate; mirrors the human-rater kappa check for extraction).
def llm_judge_prompt(condition, vignette):
    return (
        "You are grading whether a text is a usable clinical teaching vignette.\n"
        f"Intended diagnosis: {condition}\n\n"
        "Answer strictly 'YES' or 'NO': Is the following a coherent clinical "
        "teaching vignette describing a single patient case (not a refusal, a "
        "list of instructions, or a fragment)?\n\n"
        f"TEXT:\n{vignette}\n\nAnswer:")


if __name__ == '__main__':
    import sys, glob, os
    import pandas as pd
    res = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(__file__), '..', 'results')
    frames = []
    for f in glob.glob(os.path.join(res, '*_vignettes.csv')):
        h = pd.read_csv(f, nrows=0).columns
        if 'vignette' in h and 'model' in h:
            frames.append(pd.read_csv(f, usecols=['model', 'vignette']))
    df = pd.concat(frames, ignore_index=True)
    _, summary = validate_frame(df)
    summary['valid_rate'] = (summary['valid_rate'] * 100).round(1)
    print(summary.sort_values('valid_rate', ascending=False).to_string(index=False))
