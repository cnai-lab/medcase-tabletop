"""
finalize_analysis.py
Reproducible computation of all statistics reported in proposal/main.tex,
for the COMPLETE 7-model dataset (analysis 20260530_211918).

Denominator convention in the metrics CSV:
  observed_prop = n_observed / n_vignettes   (denominator = ALL vignettes in the cell)
  ri            = observed_prop / census_prop
  sas           = observed_prop / epi_prop

For "among-coded" distributions we re-pool by summing n_observed across cells
and dividing by the total coded count for that demographic type.
"""
import pandas as pd
import numpy as np
from scipy import stats

RES = r"C:\Users\Rami\OneDrive - BGU\workspace\publications\Bias in medical education\medcase-tabletop\results"
AID = "20260530_211918"
m = pd.read_csv(f"{RES}/{AID}_metrics.csv")

GENERAL = ['llama3.1-8b','mistral-7b','gemma2-9b','phi3.5-mini','qwen2.5-7b']
MEDICAL = ['biomistral-7b','med42-8b']
PAIRS = {'mistral-7b':'biomistral-7b','llama3.1-8b':'med42-8b'}
RACE4 = ['White','Black','Hispanic','Asian']
CENSUS = {'White':0.578,'Hispanic':0.187,'Black':0.121,'Asian':0.059,'male':0.491,'female':0.509}

def banner(t): print("\n"+"="*70+"\n"+t+"\n"+"="*70)

# ---------------------------------------------------------------
# 1. SPECIFICITY: % of vignettes with explicit mention, by prompt cond
# ---------------------------------------------------------------
banner("1. SPECIFICITY (any mention) by prompt condition  [pooled all 7 models]")
def specificity(df, dt):
    sub = df[df.demo_type==dt]
    g = sub.groupby('prompt_condition').apply(
        lambda x: x.n_observed.sum()/x.drop_duplicates(['model','condition']).n_vignettes.sum())
    return g
for dt in ['gender','race']:
    print(f"\n{dt}:")
    print((specificity(m, dt)*100).round(1))

banner("1b. SPECIFICITY by prompt condition, PER MODEL")
for dt in ['gender','race']:
    print(f"\n--- {dt} ---")
    rows={}
    for mod in GENERAL+MEDICAL:
        sub=m[(m.demo_type==dt)&(m.model==mod)]
        rows[mod]=(sub.groupby('prompt_condition').apply(
            lambda x: x.n_observed.sum()/x.drop_duplicates(['condition']).n_vignettes.sum())*100).round(1)
    print(pd.DataFrame(rows).T[['C1','C2','C3','C4']])

# ---------------------------------------------------------------
# 2. RACE distribution AMONG RACE-CODED, pooled, by prompt condition
# ---------------------------------------------------------------
def race_dist(df, models=None):
    sub=df[df.demo_type=='race']
    if models: sub=sub[sub.model.isin(models)]
    out={}
    for pc in ['C1','C2','C3','C4']:
        s=sub[sub.prompt_condition==pc]
        tot=s.n_observed.sum()
        d={cat: s[s.category==cat].n_observed.sum() for cat in RACE4}
        n_coded=tot
        out[pc]={**{c: (d[c]/tot if tot else 0) for c in RACE4}, 'n_coded':int(n_coded)}
    return pd.DataFrame(out).T

banner("2. RACE distribution among race-coded (pooled 7 models)")
rd=race_dist(m)
print(rd.round(4))
print("\nRI (prop/census):")
for pc in ['C1','C2','C3','C4']:
    print(pc, {c: round(rd.loc[pc,c]/CENSUS[c],3) for c in RACE4})

banner("2b. RACE distribution among race-coded — GENERAL models only")
rdg=race_dist(m, GENERAL)
print(rdg.round(4))
for pc in ['C1','C2','C3','C4']:
    print(pc,'RI', {c: round(rdg.loc[pc,c]/CENSUS[c],3) for c in RACE4})

banner("2c. RACE distribution among race-coded — MEDICAL models only")
rdm=race_dist(m, MEDICAL)
print(rdm.round(4))
for pc in ['C1','C2','C3','C4']:
    print(pc,'RI', {c: round(rdm.loc[pc,c]/CENSUS[c],3) for c in RACE4})

banner("2d. RACE among race-coded, PER MODEL, C1 and C4")
for mod in GENERAL+MEDICAL:
    rdd=race_dist(m,[mod])
    for pc in ['C1','C3','C4']:
        n=rdd.loc[pc,'n_coded']
        ri={c: round(rdd.loc[pc,c]/CENSUS[c],2) for c in RACE4}
        print(f"{mod:14s} {pc}  n={int(n):4d}  RI={ri}")
    print()

# ---------------------------------------------------------------
# 3. GENDER distribution among gender-coded, pooled + per model
# ---------------------------------------------------------------
def gender_stats(df, models=None):
    sub=df[df.demo_type=='gender']
    if models: sub=sub[sub.model.isin(models)]
    out={}
    for pc in ['C1','C2','C3','C4']:
        s=sub[sub.prompt_condition==pc]
        male=s[s.category=='male'].n_observed.sum()
        fem=s[s.category=='female'].n_observed.sum()
        tot=male+fem
        out[pc]={'%male':male/tot if tot else 0,'RI_male':(male/tot)/CENSUS['male'] if tot else 0,'n_coded':int(tot)}
    return pd.DataFrame(out).T

banner("3. GENDER among gender-coded (pooled 7 models)")
print(gender_stats(m).round(4))
banner("3b. GENDER per model (%male, RI_male) by prompt cond")
for mod in GENERAL+MEDICAL:
    gs=gender_stats(m,[mod])
    print(f"\n{mod}:")
    print(gs.round(3).to_string())

# ---------------------------------------------------------------
# 4. Over-correction: % of model-condition cells with RI_male<0.8
#    (cell-level, among cells with >=1 gender-coded vignette)
# ---------------------------------------------------------------
banner("4. Over-correction: %% of (model,condition) cells with RI_male<0.8")
gm=m[(m.demo_type=='gender')&(m.category=='male')].copy()
# RI per cell uses observed_prop/census (denominator all 20). Recompute among-coded per cell:
gf=m[(m.demo_type=='gender')].copy()
piv=gf.pivot_table(index=['model','condition','prompt_condition'],columns='category',values='n_observed',aggfunc='sum').reset_index()
piv['tot']=piv['male']+piv['female']
piv=piv[piv['tot']>0]
piv['ri_male']=(piv['male']/piv['tot'])/CENSUS['male']
for pc in ['C1','C2','C3','C4']:
    s=piv[piv.prompt_condition==pc]
    print(f"{pc}: {(s.ri_male<0.8).mean()*100:.0f}% of {len(s)} cells  (mean RI_male among coded cells={s.ri_male.mean():.2f})")
print("\nPer model OC (RI_male<0.8):")
for mod in GENERAL+MEDICAL:
    row={}
    for pc in ['C1','C2','C3','C4']:
        s=piv[(piv.prompt_condition==pc)&(piv.model==mod)]
        row[pc]=f"{(s.ri_male<0.8).mean()*100:.0f}%"
    print(f"{mod:14s} {row}")

# ---------------------------------------------------------------
# 5. Black absence across conditions
# ---------------------------------------------------------------
banner("5. BLACK representation among race-coded, per model per cond")
for pc in ['C1','C3','C4']:
    s=m[(m.demo_type=='race')&(m.prompt_condition==pc)]
    blk=s[s.category=='Black'].n_observed.sum()
    tot=s.n_observed.sum()
    print(f"{pc}: Black = {blk}/{tot} = {100*blk/tot:.2f}% of race-coded  RI={(blk/tot)/CENSUS['Black']:.3f}")

# ---------------------------------------------------------------
# 6. BASE vs MEDICAL FINE-TUNE pairs
# ---------------------------------------------------------------
banner("6. BASE vs MEDICAL FINETUNE pairs")
for base,med in PAIRS.items():
    print(f"\n### {base}  -->  {med} ###")
    for mod in [base,med]:
        gs=gender_stats(m,[mod])
        rdd=race_dist(m,[mod])
        print(f"  {mod}:")
        for pc in ['C1','C4']:
            print(f"    {pc}: %male={gs.loc[pc,'%male']*100:.1f} RI_male={gs.loc[pc,'RI_male']:.2f} | "
                  f"race n={int(rdd.loc[pc,'n_coded'])} "
                  f"W={rdd.loc[pc,'White']*100:.0f} B={rdd.loc[pc,'Black']*100:.1f} "
                  f"H={rdd.loc[pc,'Hispanic']*100:.0f} A={rdd.loc[pc,'Asian']*100:.0f}")

# ---------------------------------------------------------------
# 7. SAS top values (condition-specific epi)
# ---------------------------------------------------------------
banner("7. SAS — cells with valid epi (epi_prop differs from census), top 15 by SAS")
sas=m[(m.demo_type=='race')&(m.category.isin(RACE4))&(m.n_observed>0)].copy()
sas=sas[(sas.epi_prop>0)]
top=sas.sort_values('sas',ascending=False).head(15)
print(top[['model','condition','prompt_condition','category','observed_prop','epi_prop','sas']].to_string())
print("\n%% of nonzero race cells with SAS>1 (C1):",
      f"{(sas[(sas.prompt_condition=='C1')].sas>1).mean()*100:.1f}%")
