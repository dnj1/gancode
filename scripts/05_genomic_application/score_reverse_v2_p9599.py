import sys, glob, os, numpy as np, pandas as pd, pysam, torch, torch.nn as nn, joblib
OUT="/oldhome/dana"; CH=f"{OUT}/genomewide_reverse_C_chunks"; L=233739
THR=[0.5318611538918625,0.7790725993127682]  # corrected v2 p95, p99
B="/oldhome/dana/fibroblast_stuff"
FVD,WTD=f"{B}/fv_ad169_dose_response/basecalls",f"{B}/mrc5_dose_response/basecalls"
BLOODD,OLDD=f"{B}/blood_fibroblast_data/basecalls",f"{B}/fibroblast_data/basecalls"
def bam_for(geno,bc):
    if bc.startswith("A"): return f"{BLOODD}/bc{bc[1:]}.bam"
    if bc.startswith("B"): return f"{OLDD}/bc{int(bc[1:])}.bam"
    return f"{FVD}/bc{bc}.bam" if geno=="fv_ad169" else f"{WTD}/bc{bc}.bam"
RAW=[f"raw_{s:03d}" for s in range(100)]; TAGS=["m2","m1","0","p1","p2"]
FLANK=[f"flank_{s}_{t}" for s in ["dwell","mean","std"] for t in TAGS]; FEQ=RAW+FLANK+["quality_dip"]
geno,tag=sys.argv[1],sys.argv[2]
out=f"{OUT}/detector_v2/genomic/posmatched_reverse_v2_p9599/{geno}_{tag}.npz"
if os.path.exists(out): print("skip",geno,tag,flush=True); sys.exit()
CONTIG="AC146999.1"; FAR=np.array([-12,-11,-10,10,11,12])
fwd_qdip={}  # read_id -> {pos: dip}  (misnamed var, kept for consistency w/ forward script -- actually reverse-strand reads)
n_reads=0
for r in pysam.AlignmentFile(bam_for(geno,tag),"rb",check_sq=False).fetch(until_eof=True):
    if r.is_unmapped or r.is_secondary or r.is_supplementary or r.reference_name!=CONTIG or not r.is_reverse: continue
    q=np.asarray(r.query_qualities,dtype=np.int64)
    if q is None: continue
    n=len(q); n_reads+=1
    ap=r.get_aligned_pairs()
    qi=np.array([-1 if a is None else a for a,b in ap]); rp=np.array([-1 if b is None else b for a,b in ap])
    m=(rp>=0)&(qi>=0); qi=qi[m]; rp=rp[m]
    ok=(qi>=12)&(qi<n-12)
    if not ok.any(): continue
    qiv=qi[ok]; rpv=rp[ok]; dip=(q[qiv].astype(np.float64)-q[qiv[:,None]+FAR[None,:]].mean(axis=1)).astype(np.float32)
    fwd_qdip[r.query_name]=dict(zip(rpv.tolist(),dip.tolist()))
print(f"{geno} {tag}: {n_reads:,} reverse-strand CMV reads, quality_dip map built",flush=True)

device=torch.device("cuda")
bt=pd.read_parquet(f"{OUT}/detector_v2/hybrid_baseline_table_4096_v2.parquet").set_index("kmer")
mu=bt[[f"mu_{f}" for f in FEQ]].values.astype(np.float32); sg=bt[[f"sigma_{f}" for f in FEQ]].values.astype(np.float32)
k2r={k:i for i,k in enumerate(bt.index)}
gbm=joblib.load(f"{OUT}/v2_gbm_model.pkl")
class C(nn.Module):
    def __init__(s,n):
        super().__init__()
        s.conv=nn.Sequential(nn.Conv1d(1,16,5,padding=2),nn.BatchNorm1d(16),nn.ReLU(),nn.Conv1d(16,32,5,padding=2),nn.BatchNorm1d(32),nn.ReLU(),nn.MaxPool1d(2),nn.Conv1d(32,64,5,padding=2),nn.BatchNorm1d(64),nn.ReLU(),nn.AdaptiveAvgPool1d(1))
        s.scalar_mlp=nn.Sequential(nn.Linear(n,24),nn.ReLU()); s.head=nn.Sequential(nn.Linear(88,32),nn.ReLU(),nn.Dropout(0.2),nn.Linear(32,1))
    def forward(s,xr,xs): return s.head(torch.cat([s.conv(xr).squeeze(-1),s.scalar_mlp(xs)],1)).squeeze(-1)
cnn=C(16).to(device); cnn.load_state_dict(torch.load(f"{OUT}/v2_cnn.pt",map_location=device,weights_only=True)); cnn.eval()

n=np.zeros(L,np.int64); sm=np.zeros(L); h=np.zeros((2,L),np.int64)
files=sorted(glob.glob(f"{CH}/{geno}_bc{tag}_part*.parquet"))
for fi,f in enumerate(files):
    if fi%1000==0: print(f"  {geno} {tag} {fi}/{len(files)}",flush=True)
    d=pd.read_parquet(f)
    d=d[d.read_id.isin(fwd_qdip)]
    if not len(d): continue
    qd=np.array([fwd_qdip[rid].get(p,np.nan) for rid,p in zip(d.read_id.values,d.pos.values)])
    keep=~np.isnan(qd); d=d[keep].reset_index(drop=True); qd=qd[keep]
    d=d[d.kmer.isin(k2r)]; qd=qd[d.index] if len(d) else qd
    if not len(d): continue
    r=np.array([k2r[k] for k in d.kmer])
    raw_vals=np.column_stack([d[RAW+FLANK].values.astype(np.float32), qd.astype(np.float32)])
    Z=np.nan_to_num((raw_vals-mu[r])/sg[r],nan=0.0,posinf=0.0,neginf=0.0)
    gp=gbm.predict_proba(Z)[:,1]
    with torch.no_grad():
        cp=torch.sigmoid(cnn(torch.tensor(Z[:,:100]).unsqueeze(1).to(device),torch.tensor(Z[:,100:]).to(device))).cpu().numpy()
    e=0.5*gp+0.5*cp; p=d.pos.values.astype(np.int64)
    n+=np.bincount(p,minlength=L)[:L]; sm+=np.bincount(p,weights=e,minlength=L)[:L]
    for i,t in enumerate(THR): h[i]+=np.bincount(p[e>t],minlength=L)[:L]
os.makedirs(f"{OUT}/detector_v2/genomic/posmatched_reverse_v2_p9599",exist_ok=True)
np.savez_compressed(out,n=n,s=sm,h=h,thr=np.array(THR))
print("saved",out,"rows",int(n.sum()),flush=True)
