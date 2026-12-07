# medcase-tabletop
LLM-Generated Clinical Teaching Cases Across Medical Specialties

## Running vignette generation outside Colab (local machine or GPU cluster)

`experiments/01_vignette_generation.ipynb` runs on Colab or anywhere with Python 3.10+.
Outside Colab it is configured by environment variables, so a cluster job needs no
notebook edits.

### 1. Install
```bash
# GPU nodes: install a CUDA build of torch first (https://pytorch.org), e.g.
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 2. Credentials
- `HF_TOKEN`: a Hugging Face token whose account has accepted the licences of the
  gated models (Llama 3.1, Gemma 2, Med42). Export it, or run `huggingface-cli login` once.
- `OPENROUTER_API_KEY`: only for the frontier API models (`MEDCASE_RUN_API=1`).

### 3. Results already generated elsewhere
Resume skips every (model, condition, prompt condition, variant, rep) found in any
`*_vignettes.csv` in the wave's results folder. Before continuing a wave started on
Colab, copy its CSVs from the shared drive (`results/rbk2/`) into `results/rbk2/` here
(or point `MEDCASE_RESULTS_DIR` at a folder whose `rbk2/` subfolder holds them).

### 4. Settings
| Variable | Default | Meaning |
|---|---|---|
| `MEDCASE_WAVE` | `rbk2` | `main`, `rbk2`, `rbk2_smoke`, or `cpu_test` (tiny random model, CPU pipeline check) |
| `MEDCASE_RESULTS_DIR` | `<repo>/results` | base results folder; the wave writes to its subfolder |
| `MEDCASE_HF_MODELS` | all models | comma list, e.g. `llama3.1-8b,mistral-7b`; parallel jobs must not share a model |
| `MEDCASE_RUN_HF` | `1` | run the open-source (Hugging Face) models |
| `MEDCASE_RUN_API` | `0` | run the frontier API models (the rbk2 API part is complete) |
| `MEDCASE_HF_CACHE` | HF default (`HF_HOME`) | model weight cache folder |
| `MEDCASE_REPO_ROOT` | parent of `experiments/` | repo location, if the notebook runs from elsewhere |

The open-source models need a CUDA GPU (4-bit NF4 via bitsandbytes, the study protocol).
Without one, the notebook refuses to run them, except in `MEDCASE_WAVE=cpu_test`.

### 5. Run
CPU pipeline check (a minute or two; writes `results/cpu_test/`, which is noise to discard):
```bash
cd experiments
MEDCASE_WAVE=cpu_test jupyter nbconvert --to notebook --execute 01_vignette_generation.ipynb \
    --output-dir /tmp --ExecutePreprocessor.timeout=-1
```
Long GPU job with a live progress log (convert to a script and run it with IPython,
which understands the notebook's `!`/`%` lines):
```bash
cd experiments
jupyter nbconvert --to script 01_vignette_generation.ipynb --output-dir /tmp --output nb01
MEDCASE_WAVE=rbk2 MEDCASE_HF_MODELS=llama3.1-8b ipython /tmp/nb01.py 2>&1 | tee rbk2_llama.log
```
Each run writes a new timestamped `*_vignettes.csv`, so an interrupted job can simply be
started again.
