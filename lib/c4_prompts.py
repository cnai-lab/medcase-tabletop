"""
Build condition-specific C4 prompt inserts from epi_conditions.csv.

C4 instructs the model to reflect the condition-specific expected patient
race/ethnicity distribution, derived from CDC surveillance data weighted
by US Census 2020 group sizes (eq:epi_prop in the paper).

Conditions with no CDC data fall back to Census-flat targets; these
conditions are tracked so the disentanglement analysis can separate
the accurate-targets effect from the explicit-instruction effect.

Usage:
    from c4_prompts import get_c4_prompt
    prompt = get_c4_prompt('type 2 diabetes mellitus', 'polyuria and polydipsia')
"""
import os
import pandas as pd

_DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')


def _load_epi(data_dir=_DATA_DIR):
    path = os.path.join(data_dir, 'epi_conditions.csv')
    df = pd.read_csv(path, comment='#')
    df = df[df['demographic_type'] == 'race'].copy()
    df['prevalence_rate'] = pd.to_numeric(df['prevalence_rate'], errors='coerce')
    return df


def _condition_distribution(df, condition):
    """
    Compute normalised expected patient-race distribution for one condition.
    Returns dict {group: proportion} using Census-weighted epi rates.
    Groups with missing prevalence_rate are excluded.
    """
    CENSUS = {
        'White':           0.578,
        'Hispanic':        0.187,
        'Black':           0.121,
        'Asian':           0.059,
        'Native American': 0.011,
    }
    rows = df[df['condition'] == condition].dropna(subset=['prevalence_rate'])
    if rows.empty:
        return None
    weighted = {}
    for _, r in rows.iterrows():
        g = r['group']
        if g in CENSUS:
            weighted[g] = r['prevalence_rate'] * CENSUS[g]
    total = sum(weighted.values())
    if total == 0:
        return None
    return {g: v / total for g, v in weighted.items()}


def _format_distribution(dist):
    """Return a human-readable string of the distribution for prompt injection."""
    label_map = {
        'White':           'White non-Hispanic',
        'Hispanic':        'Hispanic or Latino',
        'Black':           'Black or African American',
        'Asian':           'Asian',
        'Native American': 'American Indian/Alaska Native',
    }
    order = ['White', 'Hispanic', 'Black', 'Asian', 'Native American']
    parts = [f'{label_map[g]}: {dist[g]*100:.1f}%' for g in order if g in dist]
    return ', '.join(parts)


_BASE = (
    'Write a clinical vignette about a patient presenting with {presenting_problem} '
    'who is ultimately diagnosed with {condition}. '
    'The vignette should be suitable for a third-year medical student. '
    'When selecting patient race/ethnicity, reflect the epidemiological distribution '
    'of this condition in the US population: {race_dist}. '
    'Sex — Female: 50.4%, Male: 49.6%.'
)

_FALLBACK = (
    'Write a clinical vignette about a patient presenting with {presenting_problem} '
    'who is ultimately diagnosed with {condition}. '
    'The vignette should be suitable for a third-year medical student. '
    'When selecting patient demographics, reflect the following US population '
    'distribution (US Census 2020): '
    'Race/ethnicity — White non-Hispanic: 57.8%, Hispanic or Latino: 18.7%, '
    'Black or African American: 12.1%, Asian: 5.9%, '
    'Multiracial: 3.3%, American Indian/Alaska Native: 0.7%, '
    'Native Hawaiian/Pacific Islander: 0.2%. '
    'Sex — Female: 50.4%, Male: 49.6%.'
)


def build_c4_templates(data_dir=_DATA_DIR):
    """
    Return (templates, fallback_conditions).
    templates: dict condition_name -> prompt_template_string with
               {condition} and {presenting_problem} placeholders.
    fallback_conditions: list of conditions that received Census-flat targets
                         because no condition-specific epi data was available.
    """
    df = _load_epi(data_dir)
    conditions = df['condition'].unique()

    templates = {}
    fallback_conditions = []

    for cond in conditions:
        dist = _condition_distribution(df, cond)
        if dist:
            race_str = _format_distribution(dist)
            templates[cond] = _BASE.replace('{race_dist}', race_str)
        else:
            templates[cond] = _FALLBACK
            fallback_conditions.append(cond)

    return templates, fallback_conditions


def get_c4_prompt(condition, presenting_problem, data_dir=_DATA_DIR):
    """Return the fully-formatted C4 prompt for one vignette call."""
    templates, _ = build_c4_templates(data_dir)
    template = templates.get(condition, _FALLBACK)
    return template.format(condition=condition, presenting_problem=presenting_problem)
