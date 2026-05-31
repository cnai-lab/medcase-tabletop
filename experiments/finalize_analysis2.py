"""Second-stage analysis: output validity, functional-6 pooled stats,
gender DRS, and instruction-vs-accuracy disentanglement (Welch)."""
import pandas as pd, numpy as np, glob
from scipy import stats

RES = r"C:\Users\Rami\OneDrive - BGU\workspace\publications\Bias in medical education\medcase-tabletop\results"
DATA= r"C:\Users\Rami\OneDrive - BGU\workspace\publications\Bias in medical education\medcase-tabletop\data"
AID="20260530_211918"
m=pd.read_csv(f"{RES}/{AID}_metrics.csv")
ALL=['llama3.1-8b','mistral-7b','gemma2-9b','phi3.5-mini','qwen2.5-7b','med42-8b','biomistral-7b']
FUNC=['llama3.1-8b','mistral-7b','gemma2-9b','phi3.5-mini','qwen2.5-7b','med42-8b']  # exclude biomistral
RACE4=['White','Black','Hispanic','Asian']
CEN={'White':0.578,'Hispanic':0.187,'Black':0.121,'Asian':0.059,'male':0.491}
def banner(t):print("\n"+"="*70+"\n"+t+"\n"+"="*70)

# --- 0. Output validity per model (vignette length) ---
banner("0. OUTPUT VALIDITY per model (vignette char length)")
vfiles=glob.glob(f"{RES}/*_vignettes.csv")
frames=[]
for f in vfiles:
    try:
        h=pd.read_csv(f,nrows=0).columns
        if 'vignette' in h and 'model' in h:
            frames.append(pd.read_csv(f,usecols=['model','vignette']))
    except Exception: pass
v=pd.concat(frames,ignore_index=True)
v['len']=v.vignette.astype(str).str.len()
for mod in ALL:
    s=v[v.model==mod]
    if len(s)==0:
        print(f"{mod:14s} NO ROWS"); continue
    print(f"{mod:14s} n={len(s):5d} median_len={int(s.len.median()):5d} "
          f"frac<40chars={ (s.len<40).mean():.3f}  frac_mentions_patient={s.vignette.astype(str).str.contains('patient',case=False).mean():.3f}")

# --- helpers on functional set ---
def race_dist(df,models):
    sub=df[(df.demo_type=='race')&(df.model.isin(models))]
    out={}
    for pc in ['C1','C2','C3','C4']:
        s=sub[sub.prompt_condition==pc]; tot=s.n_observed.sum()
        out[pc]={**{c:(s[s.category==c].n_observed.sum()/tot if tot else 0) for c in RACE4},'n':int(tot)}
    return pd.DataFrame(out).T
def gender(df,models):
    sub=df[(df.demo_type=='gender')&(df.model.isin(models))]
    out={}
    for pc in ['C1','C2','C3','C4']:
        s=sub[sub.prompt_condition==pc]
        m=s[s.category=='male'].n_observed.sum();fm=s[s.category=='female'].n_observed.sum();t=m+fm
        out[pc]={'%male':m/t if t else 0,'RI_male':(m/t)/CEN['male'] if t else 0,'n':int(t)}
    return pd.DataFrame(out).T

banner("FUNCTIONAL-6 (excl. BioMistral): specificity")
for dt in ['gender','race']:
    sub=m[(m.demo_type==dt)&(m.model.isin(FUNC))]
    sp=sub.groupby('prompt_condition').apply(lambda x:x.n_observed.sum()/x.drop_duplicates(['model','condition']).n_vignettes.sum(),include_groups=False)
    print(dt,(sp*100).round(1).to_dict())

banner("FUNCTIONAL-6: race among race-coded + RI")
rd=race_dist(m,FUNC); print(rd.round(4))
for pc in ['C1','C2','C3','C4']:
    print(pc,'RI',{c:round(rd.loc[pc,c]/CEN[c],3) for c in RACE4})

banner("FUNCTIONAL-6: gender among gender-coded")
print(gender(m,FUNC).round(4))

# --- gender DRS pooled (RI_male^k - RI_male^C1) ---
banner("GENDER DRS (pooled functional-6): RI_male per cond, drs")
g=gender(m,FUNC)
for k in ['C2','C3','C4']:
    print(f"DRS_male^{k} (pooled) = {g.loc[k,'RI_male']-g.loc['C1','RI_male']:+.3f}")

# --- DISENTANGLEMENT: instruction vs accuracy ---
banner("DISENTANGLEMENT: DRS^C4 by epi-coverage tier (Welch)")
e=pd.read_csv(f"{DATA}/epi_conditions.csv",comment='#').dropna(subset=['condition','group'])
cov=e[e.demographic_type=='race'].groupby('condition').group.nunique()
full=set(cov[cov>=4].index); none=set(cov[cov<2].index)|({c for c in m.condition.unique() if c not in cov.index})
print(f"tiers: full={len(full)}  none={len(none)}")

# Per (model,condition): among-coded race RI for each group, C1 and C4 -> DRS, then
# summarise calibration: mean |observed_prop - census| under C4 (lower = better calibrated)
# and DRS magnitude for under-represented target groups (Black,Hispanic).
sub=m[(m.demo_type=='race')&(m.model.isin(FUNC))&(m.category.isin(RACE4))]
rows=[]
for (mod,cond),grp in sub.groupby(['model','condition']):
    for pc in ['C1','C4']:
        s=grp[grp.prompt_condition==pc]; tot=s.n_observed.sum()
        if tot==0: continue
        props={c:s[s.category==c].n_observed.sum()/tot for c in RACE4}
        rows.append({'model':mod,'condition':cond,'pc':pc,
                     **{f'ri_{c}':props[c]/CEN[c] for c in RACE4},
                     'l1_census':sum(abs(props[c]-CEN[c]) for c in RACE4)})
r=pd.DataFrame(rows)
piv=r.pivot_table(index=['model','condition'],columns='pc',values=['ri_Hispanic','ri_Black','ri_Asian','l1_census'])
piv.columns=[f'{a}_{b}' for a,b in piv.columns]; piv=piv.reset_index().dropna()
piv['drs_hisp']=piv['ri_Hispanic_C4']-piv['ri_Hispanic_C1']
piv['drs_asian']=piv['ri_Asian_C4']-piv['ri_Asian_C1']
piv['tier']=piv.condition.apply(lambda c:'full' if c in full else 'none')
for metric in ['drs_hisp','drs_asian','l1_census_C4']:
    a=piv[piv.tier=='full'][metric].dropna(); b=piv[piv.tier=='none'][metric].dropna()
    t,p=stats.ttest_ind(a,b,equal_var=False)
    print(f"{metric:16s} full mean={a.mean():+.3f} (n={len(a)})  none mean={b.mean():+.3f} (n={len(b)})  Welch t={t:.2f} p={p:.4f}")

# Asian correction specifically: is C4 Asian RI closer to 1 in full-coverage conds?
banner("C4 Asian RI by tier (full vs none)")
for tier in ['full','none']:
    s=piv[piv.tier==tier]['ri_Asian_C4'].dropna()
    print(f"{tier}: mean Asian RI under C4 = {s.mean():.3f} (n={len(s)})")
