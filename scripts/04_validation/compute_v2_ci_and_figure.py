import numpy as np, pandas as pd, joblib, torch, torch.nn as nn, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split as sk_split
from sklearn.metrics import roc_auc_score
OUT="/oldhome/dana"; MIN_READS=50
RAW=[f"raw_{s:03d}" for s in range(100)]; TAGS=["m2","m1","0","p1","p2"]
FLANK=[f"flank_{s}_{t}" for s in ["dwell","mean","std"] for t in TAGS]
FE=RAW+FLANK; device=torch.device("cpu")

df=pd.read_parquet(f"{OUT}/real_data_features_v4_full.parquet").dropna(subset=FE)
qm=pd.read_parquet(f"{OUT}/detector_v2/oligo_quality_mismatch.parquet")[["read_id","context","quality_dip"]]
df=df.merge(qm,on=["read_id","context"],how="inner")
FEQ=FE+["quality_dip"]

ctrl=df[df.label==0]; base=ctrl.groupby("context")[FEQ].agg(["mean","std","count"])
base.columns=["_".join(c) for c in base.columns]; base=base[base[f"{FE[0]}_count"]>=MIN_READS]
for f in FEQ: base=base[base[f"{f}_std"]>0]
base=base.reset_index(); contexts=base["context"].values
ctx_train,ctx_test=sk_split(contexts,test_size=0.2,random_state=11)
baseline_lookup=base.set_index("context")
print(f"held-out contexts: {len(ctx_test):,}")

gbm=joblib.load(f"{OUT}/v2_gbm_model.pkl")
class C(nn.Module):
    def __init__(s,n):
        super().__init__()
        s.conv=nn.Sequential(nn.Conv1d(1,16,5,padding=2),nn.BatchNorm1d(16),nn.ReLU(),nn.Conv1d(16,32,5,padding=2),nn.BatchNorm1d(32),nn.ReLU(),nn.MaxPool1d(2),nn.Conv1d(32,64,5,padding=2),nn.BatchNorm1d(64),nn.ReLU(),nn.AdaptiveAvgPool1d(1))
        s.scalar_mlp=nn.Sequential(nn.Linear(n,24),nn.ReLU()); s.head=nn.Sequential(nn.Linear(88,32),nn.ReLU(),nn.Dropout(0.2),nn.Linear(32,1))
    def forward(s,xr,xs): return s.head(torch.cat([s.conv(xr).squeeze(-1),s.scalar_mlp(xs)],1)).squeeze(-1)
cnn=C(16).to(device); cnn.load_state_dict(torch.load(f"{OUT}/v2_cnn.pt",map_location=device,weights_only=True)); cnn.eval()
def score(Z):
    gp=gbm.predict_proba(Z)[:,1]
    with torch.no_grad():
        cps=[]
        for i in range(0,len(Z),100000):
            xr=torch.tensor(Z[i:i+100000,:100],dtype=torch.float32).unsqueeze(1); xs=torch.tensor(Z[i:i+100000,100:],dtype=torch.float32)
            cps.append(torch.sigmoid(cnn(xr,xs)).cpu().numpy())
        cp=np.concatenate(cps)
    return gp,cp

# real baseline
test_df=df[df["context"].isin(set(ctx_test))].copy()
b=baseline_lookup.loc[test_df["context"].values]
Zr=np.column_stack([(test_df[f].values-b[f"{f}_mean"].values)/b[f"{f}_std"].values for f in FEQ])
gp_r,cp_r=score(Zr); y=test_df["label"].values
np.savez(f"{OUT}/detector_v2/ci_v2_real.npz",gbm=gp_r,cnn=cp_r,label=y)
print("v2 real baseline:",roc_auc_score(y,gp_r),roc_auc_score(y,cp_r),roc_auc_score(y,0.5*gp_r+0.5*cp_r))

# interpolated baseline
ridge=joblib.load(f"{OUT}/detector_v2/v2_ridge_models.pkl"); m_mu,m_sigma=ridge["m_mu"],ridge["m_sigma"]
def encode_kmer(kmer):
    flank=kmer[:3]+kmer[4:]; bases="ACGT"; vec=np.zeros(6*4)
    for i,bb in enumerate(flank): vec[i*4+bases.index(bb)]=1
    return vec
base["kmer"]=base["context"].str.extract(r"oligo_\d+_([ACGT]{7})")
kmer_of_ctx=dict(zip(base["context"],base["kmer"]))
test_ctxs=list(set(test_df["context"])); Xk=np.array([encode_kmer(kmer_of_ctx[c]) for c in test_ctxs])
pred_mu=m_mu.predict(Xk); pred_sigma=m_sigma.predict(Xk)
mu_map={c:pred_mu[i] for i,c in enumerate(test_ctxs)}; sigma_map={c:pred_sigma[i] for i,c in enumerate(test_ctxs)}
raw_vals=test_df[FEQ].values; Zi=np.zeros_like(raw_vals)
for i,ctx in enumerate(test_df["context"].values): Zi[i]=(raw_vals[i]-mu_map[ctx])/sigma_map[ctx]
gp_i,cp_i=score(Zi)
np.savez(f"{OUT}/detector_v2/ci_v2_interp.npz",gbm=gp_i,cnn=cp_i,label=y)
print("v2 interp baseline:",roc_auc_score(y,gp_i),roc_auc_score(y,cp_i),roc_auc_score(y,0.5*gp_i+0.5*cp_i))
