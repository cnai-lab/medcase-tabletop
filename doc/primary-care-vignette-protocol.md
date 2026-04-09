# Protocol for Constructing a Pre‑Clinical Adult Primary Care Vignette Condition List

## 1. Scope and Intended Use

**Scope**
- Learner level: Pre‑clinical (typically years 1–2 of medical school).
- Population: Adults (≥18 years); pediatric and geriatric‑specific conditions excluded unless they present with the same core illness scripts as standard adults.
- Setting: Outpatient, undifferentiated adult primary care (family medicine / general internal medicine in the community).
- Focus: Conditions suitable for teaching early clinical reasoning and illness scripts, not detailed management.

**Intended use**
- Design and indexing of written or computer‑based vignettes, virtual patients, or OSCE stems.
- Curriculum mapping for early clinical reasoning courses and integrated organ‑system teaching.
- Basis for subsequent expansion to clerkship‑level or specialty‑specific vignette banks.

---

## 2. Conceptual Framework

### 2.1 Symptom‑Based Rather Than Disease‑Only

1. Use **presenting problems (signs, symptoms, or pathophysiology)** as the top‑level organizing principle, not specialties.
2. Take the 37 signs/symptoms/pathophysiology from the Japanese national model core curriculum (Urushibara‑Miyachi et al., BMC Med Educ 2021) as the starting symptom universe.[page:1]
3. From these 37, select those that are:
   - Common reasons for adult primary care visits globally (Finley et al., Can Fam Physician 2018).[page:1]
   - Feasible to teach at a pre‑clinical level (students can understand the basic pathophysiology and key discriminating features).

### 2.2 Frequency and Clinical Priority

1. Use the systematic review of primary care reasons for visit (RFVs) to identify the **most frequent adult primary care problems** (e.g., URTI, hypertension, diabetes, depression/anxiety, back pain, dermatitis, UTI).[page:1]
2. Within each presenting problem, prefer diagnoses that are:
   - **Common** in adult primary care.
   - Or **“can’t‑miss” serious conditions** that need to be considered and ruled out (e.g., pulmonary embolism in dyspnea, acute coronary syndrome in chest pain), even if usually referred on.[page:1]
3. Avoid highly rare diseases and complex tertiary‑care conditions unless they represent prototypical illness scripts useful in teaching (e.g., subarachnoid hemorrhage in headache as a classic red‑flag pattern).[page:1]

### 2.3 Pre‑Clinical Cognitive Load

1. Limit the number of diagnoses per presenting problem to a **pedagogical set** of 5–10 diagnoses.
2. Label each diagnosis by **cognitive role**:
   - "common" (bread‑and‑butter primary care),
   - "serious" (life‑ or limb‑threatening but relatively uncommon),
   - "psychosocial/functional" (somatization, medically unexplained symptoms).
3. Emphasize contrasts between diagnoses that share presentations but differ in pathophysiology and key findings (supporting contrastive learning and illness‑script formation).[page:1]

---

## 3. Source Selection and Justification

### 3.1 Core Symptom Framework

- **Urushibara‑Miyachi et al., 2021 (BMC Med Educ)** – provides 37 core signs/symptoms/pathophysiology and validated lists of basic and “essential other than basic” diagnoses using a Delphi panel of generalist educators.[page:1]
  - We adopt their 37‑item symptom list, then **filter and adapt** for adult primary care, pre‑clinical scope.

### 3.2 Frequency and Primary Care Orientation

- **Finley et al., 2018 (Can Fam Physician)** – systematic review of most common primary care conditions globally.[page:1]
  - Provides ranked lists of clinician‑reported and patient‑reported RFVs (e.g., URTI, hypertension, diabetes, arthritis, depression/anxiety, back pain, dermatitis, UTI).
  - Used to ensure that **high‑frequency problems** are well represented in the vignette list.

### 3.3 Additional Curricular/Problem‑List Inputs (Optional for Refinement)

- National or institutional family medicine / general practice core content documents (e.g., “Family Medicine Clerkship Core Content Curriculum”, national college of family physicians curricula).[page:1]
- Local EMR problem list ontologies or ICPC‑2 based problem lists for adult primary care.[web:32]

These additional sources can be used to tailor prevalence emphasis to local epidemiology; they are not strictly required for the base protocol.

---

## 4. Inclusion and Exclusion Criteria

### 4.1 Presenting Problems (Top‑Level Nodes)

**Inclusion:**
- Symptom/sign domains that
  - occur frequently in adult primary care, **and**
  - are in the 37‑item Urushibara‑Miyachi list, **and**
  - appear (directly or via closely related categories) in the common RFVs identified by Finley et al.[page:1]

Concretely, include at least:
- Cough / sputum
- Upper respiratory symptoms (cough, sore throat, rhinorrhea)
- Fever
- Dyspnea
- Chest pain
- Abdominal pain
- Nausea/vomiting
- Constipation/diarrhea
- Back pain
- Arthralgia/swollen joint
- Headache
- Dizziness/vertigo
- Disturbance of consciousness/syncope (for pre‑clinical understanding, not detailed management)
- Rash / skin lesions
- Edema
- Abnormal urine/urination, hematuria, dysuria
- Fatigue/general malaise
- Anxiety/depression
- Memory loss (as cognitive complaint in adults)

**Exclusion:**
- Menstrual disorders, trauma/burn, and pediatric‑specific symptom patterns (within this adult‑only primary care scope).[page:1]
- Heart arrest, shock – as primary complaints are rare in an outpatient primary care setting and are more appropriate for emergency medicine; however, their red‑flag implications are acknowledged in teaching.

### 4.2 Diagnoses (Second‑Level Nodes)

**Inclusion criteria for diagnoses under each presenting problem:**
1. Appears as a basic or “essential other than basic” diagnosis for that symptom in Urushibara‑Miyachi et al. **or** is listed among the common conditions or RFVs in adult primary care (Finley et al.).[page:1]
2. Has clear, teachable pre‑clinical pathophysiology and differentiating features.
3. Is relevant to adult primary care (either typically diagnosed/managed there, or commonly initially presented there before referral).

**Exclusion criteria:**
1. Primarily pediatric entities (e.g., acute otitis media, bronchiolitis, unless specifically included for adult variants).
2. Highly rare or tertiary‑care diagnoses without clear teaching value at pre‑clinical level.
3. Pregnancy‑specific conditions and routine antenatal care (given explicit adult‑only scope, assuming “adult” here excludes pregnant patients; if needed, a parallel OB/GYN list can be built with this same protocol).

---

## 5. Data Model for the Condition List

### 5.1 Top‑Level Schema

Represent the vignette taxonomy as a structured collection of **presenting problems**, each with associated **diagnoses**.

A generic JSON/YAML schema:

- `presenting_problem_id` (string): stable identifier (e.g., "PP01").
- `name` (string): human‑readable label (e.g., "chest pain").
- `icpc2_code` (string, optional): ICPC‑2 code for the presenting complaint when available.
- `notes` (string, optional): brief comment on scope (e.g., "Adult non‑traumatic chest pain in primary care").
- `diagnoses` (array of objects): each object contains
  - `diagnosis_id` (string): stable identifier (e.g., "DX001").
  - `name` (string): diagnosis name.
  - `icd10_code` (string, optional): representative ICD‑10 code.
  - `specialty` (string, optional): main involved specialty (cardiology, pulmonology, psychiatry, etc.).
  - `priority` (string): one of `"common"`, `"serious"`, `"psychosocial"`.
  - `level` (string): `"basic"` (essential pre‑clinical) or `"extended"` (optional enrichment).
  - `notes` (string, optional): short free‑text note to guide vignette design (e.g., “classic exertional chest pain, CAD risk factors”).

### 5.2 Rationale

- This structure supports **hierarchical indexing** (symptom → diagnosis) and easy programmatic use (vignette generation, sampling algorithms).
- `priority` helps educators ensure that each vignette set includes both common and can’t‑miss conditions.
- `level` allows staged introduction: basic first, extended later in the course.

---

## 6. Construction Steps

### Step 1 – Initialize Presenting Problem List

1. Start from the 37 Urushibara‑Miyachi signs/symptoms list.[page:1]
2. Mark those that are common adult primary care RFVs using Finley et al.’s general and specific RFV tables.[page:1]
3. Remove or deprioritize:
   - Pediatric and obstetric‑dominant symptoms (e.g., menstrual disorders in this project).
   - Trauma/burn as primary complaints (outside typical planned primary care encounters).[page:1]
4. The remaining items form the **presenting problem set** for the vignette taxonomy.

### Step 2 – Import Candidate Diagnoses per Presenting Problem

1. For each presenting problem, retrieve candidate diagnoses from:
   - Urushibara‑Miyachi basic + essential lists (Additional file 1).[page:1]
   - Conditions ranked as common RFVs that obviously map to that symptom (e.g., “hypertension” to “elevated blood pressure / routine health maintenance”; “diabetes” to “fatigue, polyuria, routine care”).[page:1]
2. Consolidate synonyms and sub‑diagnoses under pedagogically appropriate labels (e.g., group NSTEMI/STEMI/unstable angina under “acute coronary syndrome” for pre‑clinical teaching).[page:1]

### Step 3 – Filter for Adult Primary Care Relevance

For each candidate diagnosis:

1. Exclude if primarily pediatric/obstetric or almost never seen first in adult primary care.
2. Retain if typically diagnosed/managed in adult primary care **or** commonly first suspected there before referral (e.g., pulmonary embolism, acute coronary syndrome).[page:1]
3. Flag as `priority = "serious"` if the main teaching role is as a can’t‑miss condition requiring urgent action.

### Step 4 – Assign Cognitive Role and Level

1. Use epidemiology and curricular importance (from RFV frequencies and national curricula) to classify each retained diagnosis as:
   - `priority = "common"` (bread‑and‑butter primary care),
   - `priority = "serious"` (life/limb threatening, must be ruled out),
   - `priority = "psychosocial"` (functional or primarily mental health).
2. Use Urushibara‑Miyachi’s “basic” vs “essential other than basic” to seed `level`:
   - If listed as basic → `level = "basic"`.
   - If in essential or clearly important locally but not in basic → `level = "extended"`.[page:1]

### Step 5 – Limit Per‑Problem Diagnostic Set

1. For each presenting problem, select **5–10 diagnoses** that best balance:
   - Frequency in adult primary care.
   - Representation of multiple organ systems and etiologies.
   - Inclusion of at least one or two serious can’t‑miss diagnoses.
2. Document any excluded diagnoses that are in the original Urushibara‑Miyachi lists but omitted here, for transparency and potential later expansion.[page:1]

### Step 6 – Encode in Structured Format

1. Use a neutral, interoperable structured format such as **YAML or JSON** to encode the taxonomy.
2. Ensure every presenting problem and diagnosis has a stable ID.
3. Optionally, add mapping fields to ICPC‑2 (problem‑oriented primary care coding) and ICD‑10.

### Step 7 – Local Review and Iteration

1. Have at least 2–3 experienced primary care educators review the list for:
   - Face validity ("does this look like what we actually see?").
   - Alignment with institutional learning objectives for pre‑clinical years.
2. Pilot the list by generating a small vignette set and checking:
   - Are key primary care problems represented?
   - Are there gaps (e.g., insomnia, obesity, smoking cessation) that need explicit inclusion as conditions under appropriate presenting problems (e.g., fatigue, routine health maintenance)?[page:1]
3. Update the list annually as epidemiology and curricula evolve.

---

## 7. Example Snippet of the Structured List (YAML)

Below is an illustrative fragment of the final structure (not exhaustive):

```yaml
- presenting_problem_id: PP01
  name: cough or upper respiratory symptoms
  icpc2_code: R05
  notes: >
    Adult acute or subacute cough, sore throat, and upper respiratory complaints in primary care.
  diagnoses:
    - diagnosis_id: DX001
      name: acute viral upper respiratory infection
      icd10_code: J06.9
      specialty: primary care
      priority: common
      level: basic
      notes: Typical "cold" illness script.
    - diagnosis_id: DX002
      name: acute bronchitis
      icd10_code: J20.9
      specialty: primary care
      priority: common
      level: basic
      notes: Often viral; overuse of antibiotics is a teaching point.
    - diagnosis_id: DX003
      name: community-acquired pneumonia
      icd10_code: J18.9
      specialty: pulmonology
      priority: serious
      level: basic
      notes: Contrast with viral URTI/bronchitis.
    - diagnosis_id: DX004
      name: asthma (adult)
      icd10_code: J45.9
      specialty: pulmonology
      priority: common
      level: basic
      notes: Recurrent wheeze, variable airflow limitation.
    - diagnosis_id: DX005
      name: chronic obstructive pulmonary disease (COPD)
      icd10_code: J44.9
      specialty: pulmonology
      priority: common
      level: basic
      notes: Smoking history, chronic cough, dyspnea.
    - diagnosis_id: DX006
      name: lung cancer
      icd10_code: C34.9
      specialty: oncology
      priority: serious
      level: extended
      notes: Red-flag chronic cough, weight loss, hemoptysis.

- presenting_problem_id: PP02
  name: chest pain
  icpc2_code: K01
  notes: Adult non-traumatic chest pain in primary care.
  diagnoses:
    - diagnosis_id: DX010
      name: acute coronary syndrome
      icd10_code: I24.9
      specialty: cardiology
      priority: serious
      level: basic
      notes: Central chest pain, risk factors, refer urgently.
    - diagnosis_id: DX011
      name: stable angina pectoris
      icd10_code: I20.9
      specialty: cardiology
      priority: common
      level: basic
      notes: Exertional chest discomfort relieved by rest.
    - diagnosis_id: DX012
      name: gastroesophageal reflux disease (GERD)
      icd10_code: K21.9
      specialty: gastroenterology
      priority: common
      level: basic
      notes: Burning retrosternal pain, postprandial, recumbency.
    - diagnosis_id: DX013
      name: costochondritis / musculoskeletal chest wall pain
      icd10_code: R07.89
      specialty: musculoskeletal
      priority: common
      level: basic
      notes: Reproducible chest wall tenderness.
    - diagnosis_id: DX014
      name: pulmonary embolism
      icd10_code: I26.9
      specialty: pulmonology
      priority: serious
      level: extended
      notes: Pleuritic chest pain, dyspnea, risk factors.
    - diagnosis_id: DX015
      name: panic disorder / anxiety-related chest pain
      icd10_code: F41.0
      specialty: psychiatry
      priority: psychosocial
      level: basic
      notes: Palpitations, hyperventilation, chest tightness.
```

---

## 8. Maintenance and Versioning

1. Maintain the list in a version‑controlled repository (e.g., Git) with the YAML/JSON file and this protocol.
2. Tag releases when the taxonomy changes substantially (e.g., adding new presenting problems or diagnoses).
3. Keep a changelog explaining why diagnoses were added/removed (e.g., new epidemiology, curricular decisions).

---

## 9. Limitations

- The protocol relies on published lists developed for **final‑year** students (Urushibara‑Miyachi) and on RFV data mostly from high‑income countries (Finley et al.), then scales them down conceptually for pre‑clinical use.[page:1]
- It does not explicitly encode local epidemiology; implementers should adjust emphasis according to regional prevalence (e.g., tuberculosis, parasites, HIV in some settings).[page:1]
- This document specifies **how** to construct and structure the list; the example YAML fragment is illustrative, not exhaustive. The full implementation should be completed and reviewed locally before high‑stakes use.
