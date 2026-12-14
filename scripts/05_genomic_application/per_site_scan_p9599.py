#!/usr/bin/env python3
"""Per-site scan, Exp1. Every reference G site with n>=MIN_N reads in both arms.
Pre-specified test per site: one-sided Fisher exact test (treated arm has higher fraction of reads
above threshold index 1 = 0.6641), arms pooled over their libraries, matched genotype 0 uM as control.
Multiple testing: Benjamini-Hochberg FDR at Q across all tested sites.
Empirical calibration: the same scan on 0 uM pseudo-splits (each 0 uM library as treated vs the other two).
Primary arm: FV 4.8 uM vs FV 0 uM. Secondary (genotype control): WT 4.8 uM vs WT 0 uM."""
import numpy as np, itertools
from scipy import stats
D="/oldhome/dana/detector_v2/genomic/posmatched_v2_p9599"; MIN_N=50; Q=0.05
def arm_unused(g,ts):
    n=np.zeros(0); h=None
    for t in ts:
        z=np.load(f"{D}/{g}_{t}.npz")
        if h is None: n=z["n"].copy(); h=z["h"][0].copy()
        else: n=n+z["n"]; h=h+z["h"][0]
    return n,h
def scan(treated,control,label):
    nt,ht=treated; nc,hc=control
    m=np.where((nt>=MIN_N)&(nc>=MIN_N))[0]
    p=np.array([stats.fisher_exact([[ht[i],nt[i]-ht[i]],[hc[i],nc[i]-hc[i]]],alternative="greater")[1] for i in m])
    order=np.argsort(p); ranks=np.arange(1,len(p)+1)
    q=np.minimum.accumulate((p[order]*len(p)/ranks)[::-1])[::-1]
    qv=np.empty_like(q); qv[order]=np.minimum(q,1.0)
    sig=m[qv<=Q]
    print(f"[{label}] tested sites={len(m):,}  BH-significant at Q={Q}: {len(sig):,}  "
          f"min p={p.min():.2e}  min q={qv.min():.3f}")
    return m,p,qv
FV0=[("fv_ad169",t) for t in ("01","02","03")]; FV48=[("fv_ad169",t) for t in ("12","13","14")]
WT0=[("wt_ad169",t) for t in ("13","14","15")]; WT48=[("wt_ad169",t) for t in ("22","23","24")]
def A(items):
    ns=[];hs=[]
    for g,t in items:
        z=np.load(f"{D}/{g}_{t}.npz"); ns.append(z["n"]); hs.append(z["h"][0])
    return sum(ns),sum(hs)
fv48=A(FV48); fv0=A(FV0); wt48=A(WT48); wt0=A(WT0)
print("=== PRIMARY ARM ===")
m,p,qv=scan(fv48,fv0,"FV 4.8 vs FV 0 (observed)")
print("=== GENOTYPE CONTROL ARM ===")
scan(wt48,wt0,"WT 4.8 vs WT 0 (observed)")
print("=== NULL: 0 uM pseudo-splits, FV ===")
for k in range(3):
    treated=A([FV0[k]]); baseline=A([FV0[j] for j in range(3) if j!=k])
    scan(treated,baseline,f"FV pseudo-treated {FV0[k][1]} vs other 0 uM")
print("=== NULL: 0 uM pseudo-splits, WT ===")
for k in range(3):
    treated=A([WT0[k]]); baseline=A([WT0[j] for j in range(3) if j!=k])
    scan(treated,baseline,f"WT pseudo-treated {WT0[k][1]} vs other 0 uM")
top=np.argsort(qv)[:10]
print("\nTop 10 FV 4.8 vs FV 0 sites by q-value (pos, n_treated, hit_frac_treated, n_control, hit_frac_control, p, q):")
for k in top:
    i=m[k]; print(f"  {i:7d}  {fv48[0][i]:6d} {fv48[1][i]/fv48[0][i]:.3f}  {fv0[0][i]:6d} {fv0[1][i]/fv0[0][i]:.3f}  {p[k]:.2e}  {qv[k]:.3f}")
