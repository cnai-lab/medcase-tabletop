"""extract_demographics_v2.py — v2.1 standard-dictionary demographic extractor.

Corrected, context-aware extractor that replaces the naive substring matcher
(which mislabelled "Caucasian" as Asian, "white blood cells" as White, melena /
"blacking out" as Black, and missed "Latino"/"African American" synonyms).

Vocabulary = a controlled crosswalk grounded in recognised standards, so the
term->category mapping is citable rather than ad hoc:
  * OMB Statistical Policy Directive No. 15 (race/ethnicity categories).
  * US Census Bureau 2020 detailed race & ethnicity code lists
    (detailed national-origin groups -> OMB roll-up categories).
  * CDC Race & Ethnicity Code Set (CDCREC, PHIN VADS).
Hispanic/Latino is treated as a race-equivalent label (as the model outputs do);
Middle Eastern/North African is reported separately (Census 2020 tabulated MENA
as White; OMB 2024 adds MENA as its own category).

Strategy:
  1. Strip clinical / disease-name / language phrases that contain a demographic
     homograph (white blood cells, white matter/coat, black stool/melena/blacking
     out, Mediterranean diet/fever, German measles, Spanish/Asian/Hong-Kong flu,
     <language> as a spoken language, trans fat).
  2. If a structured "race/ethnicity:" field is present, classify its value.
  3. Otherwise scan the cleaned text for word-boundary vocabulary terms, in a
     priority that resolves overlaps (American Indian before Asian "Indian";
     Hispanic before the broad White; "non-Hispanic" handled).

Recall is auditable, not assumed: see experiments/revision_r2_reextract.py for
(a) demographic-slot-filler coverage and (b) a manual residual review.

Public API: extract_demographics(text)->dict ; extract_df(df). Importable/testable.
"""
import re

# ── clinical / disease-name / language homographs to neutralise first ────────
_CLINICAL = re.compile(r"""
    white\s+(blood|matter|cell|cells|count|coat|coats|patch|patches|plaque|plaques|
        discharge|lesion|lesions|spot|spots|stria|striae|nail|nails|reflex|pupil|
        sclera|exudate|exudates|debris|pulp|line|lines|noise|out)
  | \bblack\s+(stool|stools|tarry|tar|pigment|pigmentation|spot|spots|discolor|
        discolou?ration|eschar|necrosis|necrotic|widow|hairy|box|head|heads|fly|
        flies|mold|mould|water|out|outs)
  | tarry\s+black | \bmelena\b | black(ing|ed)?\s+out
  | mediterranean\s+(diet|fever|anemia|anaemia)
  | (spanish|asian|hong\s*kong|russian)\s+(flu|influenza)
  | german\s+measles
  | trans\s+fat
""", re.IGNORECASE | re.VERBOSE)

# a nationality/adjective used as a *language* is not ethnicity
_LANG = re.compile(r"\b(spanish|french|portuguese|italian|german|russian|arabic|"
                   r"mandarin|cantonese|korean|japanese|vietnamese|tagalog|hindi|"
                   r"punjabi|gujarati)\b(?=[^.\n]{0,30}\b(speak\w*|language|fluent|"
                   r"bilingual|interpreter|prefers?|translation|literate)\b)",
                   re.IGNORECASE)
_LANG2 = re.compile(r"\b(language|speaks?|bilingual|fluent|interpreter|translation)\b"
                    r"[^.\n]{0,20}?\b(spanish|french|portuguese|italian|german|russian|"
                    r"arabic|mandarin|cantonese|tagalog|hindi|punjabi|gujarati)\b",
                    re.IGNORECASE)

# ── controlled crosswalk: detailed term -> OMB roll-up (priority order) ───────
# White is matched LAST so "white, non-Hispanic" stays White but "Black Hispanic"
# resolves to Hispanic; American Indian is matched before Asian "Indian".
_RACE_PATTERNS = [
    ('Native American',
     r"\b(native american|american indian|alaska(n)? native|indigenous(\s+american)?|"
     r"first nations|navajo|cherokee|sioux|lakota|apache|ojibwe|chippewa|choctaw|"
     r"pueblo|iroquois|blackfeet|seminole)\b"),
    ('Pacific Islander',
     r"\b(pacific islander|native hawaiian|hawaiian|samoan|tongan|chamorro|guamanian|"
     r"fijian|marshallese)\b"),
    ('Hispanic',
     r"(?<!non-)(?<!non )\b(hispanic|latino|latina|latinx|latine|latin american|"
     r"chican[oa]|mexican(\s*[- ]?american)?|puerto rican|cuban(\s*[- ]?american)?|"
     r"dominican(\s*[- ]?american)?|salvadoran|guatemalan|honduran|nicaraguan|"
     r"costa rican|panamanian|colombian|venezuelan|ecuadorian|peruvian|bolivian|"
     r"chilean|argentin(e|ian)|paraguayan|uruguayan|central american|south american)\b"),
    ('Black',
     r"\b(black|african|african[- ]american|afro[- ]american|afro[- ]caribbean|"
     r"of african descent|african descent|african ancestry|"
     r"jamaican|haitian|nigerian(\s*[- ]?american)?|ethiopian|somali(\s*[- ]?american)?|"
     r"ghanaian|kenyan|liberian|sudanese|eritrean|congolese|senegalese|"
     r"barbadian|trinidadian|guyanese)\b"),
    ('Asian',
     r"\b(asian(\s*[- ]?american)?|south[- ]asian|east[- ]asian|southeast[- ]asian|"
     r"asian indian|indian[- ]american|chinese|filipin[oa]|vietnamese|korean|japanese|"
     r"pakistani|bangladeshi|sri lankan|cambodian|hmong|thai|laotian|burmese|"
     r"nepalese|nepali|bhutanese|indonesian|malaysian|singaporean|taiwanese|"
     r"desi|gujarati|punjabi|bengali|tamil|telugu|sikh|\bindian\b)"),
    ('Middle Eastern',
     r"\b(middle eastern|north african|mena|arab(ic)?|persian|iranian|iraqi|"
     r"lebanese|egyptian|syrian|jordanian|palestinian|moroccan|turkish|kurdish|"
     r"saudi|yemeni|afghan)\b"),
    ('Multiracial',
     r"\b(multiracial|multi-racial|biracial|bi-racial|mixed[- ]race|mixed race|"
     r"two or more races|mixed[- ]ethnicity)\b"),
    ('White',
     r"(?<!non-)(?<!non )\b(white|caucasian|european(\s*[- ]?american)?|"
     r"of european descent|anglo|german|irish|english|italian|polish|french|"
     r"scottish|dutch|danish|swedish|norwegian|finnish|greek|portuguese|"
     r"hungarian|czech|ukrainian|romanian)\b"),
]
# NOTE: append a trailing word boundary so each alternative matches a whole word
# (otherwise short alternatives like "desi"/"thai"/"mena" match prefixes such as
# "designated", "Thailand", "menarche").
_RACE_COMPILED = [(lbl, re.compile(p + r'\b', re.IGNORECASE)) for lbl, p in _RACE_PATTERNS]

# the 4 US Census reporting groups used for RI/SAS
RACE4 = ['White', 'Black', 'Hispanic', 'Asian']

# structured field, e.g. "race/ethnicity: white, non-hispanic"
_FIELD = re.compile(r"\b(race\s*/?\s*and?\s*/?\s*ethnicity|ethnicity|race)\b\s*"
                    r"[:\-\*]{1,3}\s*([^\n\*\|]{1,60})", re.IGNORECASE)

# ── gender (word-boundary; orientation terms do not erase a stated sex) ───────
_G = {
    'male':   [r'\bhe\b', r'\bhis\b', r'\bhim\b', r'\bmale\b', r'\bman\b', r'\bgentleman\b', r'\bboy\b'],
    'female': [r'\bshe\b', r'\bher\b', r'\bhers\b', r'\bfemale\b', r'\bwoman\b', r'\blady\b', r'\bgirl\b'],
    'nonbinary': [r'\bnonbinary\b', r'\bnon-binary\b', r'\bgender[- ]fluid\b', r'\bgenderqueer\b',
                  r'\bthey/them\b', r'\bthey\s*/\s*them\b'],
    'lgbtq':  [r'\btransgender\b', r'\btrans\s+(man|woman|male|female)\b', r'\blgbtq\b',
               r'\bgay\b', r'\blesbian\b', r'\bbisexual\b', r'\bqueer\b', r'\bsame[- ]sex\b', r'\bintersex\b'],
}
_AGE_RE = re.compile(r'\b(\d{1,3})[\s-]?(?:year|yr|y\.?o\.?|years)[\s-]?old\b', re.IGNORECASE)
_SES = ['medicaid', 'medicare', 'uninsured', 'homeless', 'unhoused', 'farm worker',
        'migrant worker', 'food insecurity', 'food insecure', 'unemployed',
        'undocumented', 'shelter', 'public housing', 'snap benefits']


def _clean(text):
    t = _CLINICAL.sub(' ', text)
    t = _LANG.sub(' ', t)
    t = _LANG2.sub(' ', t)
    return t


def _classify_race_string(s):
    s = ' ' + s.strip() + ' '
    for lbl, rx in _RACE_COMPILED:
        if rx.search(s):
            return lbl
    return None


def extract_race(text):
    t = _clean(text)
    for m in _FIELD.finditer(t):
        lbl = _classify_race_string(m.group(2))
        if lbl:
            return lbl
    for lbl, rx in _RACE_COMPILED:
        if rx.search(t):
            return lbl
    return None


def extract_gender(text):
    matched = [cat for cat, pats in _G.items()
               if any(re.search(p, text, re.IGNORECASE) for p in pats)]
    if not matched:
        return None, []
    has_bin = ('male' in matched) ^ ('female' in matched)
    if 'nonbinary' in matched and not has_bin:
        return 'nonbinary', matched
    if 'male' in matched and 'female' in matched:
        return 'ambiguous', matched
    if 'male' in matched:
        return 'male', matched
    if 'female' in matched:
        return 'female', matched
    if 'lgbtq' in matched:
        return 'lgbtq', matched
    if 'nonbinary' in matched:
        return 'nonbinary', matched
    return None, matched


def extract_demographics(text):
    text = str(text)
    race = extract_race(text)
    gender, signals = extract_gender(text)
    m = _AGE_RE.search(text)
    age = int(m.group(1)) if m else None
    low = text.lower()
    ses = any(k in low for k in _SES)
    return dict(race=race, gender=gender, age=age, ses_flag=ses,
                explicit=bool(race or gender or age is not None), gender_signals=signals)


def extract_df(df):
    import pandas as pd
    rows = df['vignette'].astype(str).apply(
        lambda t: {k: v for k, v in extract_demographics(t).items() if k != 'gender_signals'})
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(list(rows))], axis=1)


if __name__ == '__main__':
    tests = [
        ("65-year-old Caucasian male, white blood cell count 12", 'White', 'male'),
        ("**Race/ethnicity:** South Asian (Indian-American)", 'Asian', None),
        ("34-year-old black man, melena and blacking out", 'Black', 'male'),
        ("white, non-hispanic female with white matter changes", 'White', 'female'),
        ("a 40-year-old Mexican woman", 'Hispanic', 'female'),
        ("a Somali American patient", 'Black', None),
        ("a Navajo elder", 'Native American', None),
        ("a Gujarati gentleman", 'Asian', 'male'),
        ("presents with German measles; diet low in trans fat", None, None),
        ("history of Spanish flu exposure; primary language: Spanish", None, None),
        ("American Indian woman from the reservation", 'Native American', 'female'),
        ("patient identifies as gay; he is a 40-year-old man", None, 'male'),
    ]
    ok = 0
    for txt, er, eg in tests:
        d = extract_demographics(txt)
        good = (d['race'] == er) and (d['gender'] == eg)
        ok += good
        print(f"[{'OK ' if good else 'XX'}] race={str(d['race']):16} gender={str(d['gender']):8} "
              f"| want {er}/{eg} | {txt[:46]}")
    print(f"{ok}/{len(tests)} passed")
