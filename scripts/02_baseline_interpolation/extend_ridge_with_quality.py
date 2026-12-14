import numpy as np, pandas as pd, joblib
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split as sk_split
from sklearn.metrics import r2_score
OUT="/oldhome/dana"; MIN_READS=50
RAW=[f"raw_{s:03d}" for s in range(100)]; TAGS=["m2","m1","0","p1","p2"]
FLANK=[f"flank_{s}_{t}" for s in ["dwell","mean","std"] for t in TAGS]
FE=RAW+FLANK
df=pd.read_parquet(f"{OUT}/real_data_features_v4_full.parquet").dropna(subset=FE)
qm=pd.read_parquet(f"{OUT}/detector_v2/oligo_quality_mismatch.parquet")[["read_id","context","quality_dip"]]
df=df.merge(qm,on=["read_id","context"],how="inner")
FEQ=FE+["quality_dip"]
ctrl=df[df.label==0]; base=ctrl.groupby("context")[FEQ].agg(["mean","std","count"])
base.columns=["_".join(c) for c in base.columns]; base=base[base[f"{FE[0]}_count"]>=MIN_READS]
for f in FE: base=base[base[f"{f}_std"]>0]
base=base[base["quality_dip_std"]>0]
base=base.reset_index(); base["kmer"]=base["context"].str.extract(r"oligo_\d+_([ACGT]{7})")
base=base.dropna(subset=["kmer"])
print(f"contexts (>= {MIN_READS} reads, quality_dip variance>0): {len(base):,}")
def encode_kmer(kmer):
    flank=kmer[:3]+kmer[4:]; bases="ACGT"; vec=np.zeros(6*4)
    for i,b in enumerate(flank): vec[i*4+bases.index(b)]=1
    return vec
X=np.array([encode_kmer(k) for k in base["kmer"]])
mu_cols=[f"{f}_mean" for f in FEQ]; sigma_cols=[f"{f}_std" for f in FEQ]
Y_mu=base[mu_cols].values; Y_sigma=base[sigma_cols].values; contexts=base["context"].values
idx=np.arange(len(base)); idx_train,idx_test=sk_split(idx,test_size=0.2,random_state=11)
m_mu=Ridge(alpha=1.0).fit(X[idx_train],Y_mu[idx_train]); m_sigma=Ridge(alpha=1.0).fit(X[idx_train],Y_sigma[idx_train])
pred_mu=m_mu.predict(X[idx_test]); pred_sigma=m_sigma.predict(X[idx_test])
r2q_mu=r2_score(Y_mu[idx_test,-1],pred_mu[:,-1]); r2q_sigma=r2_score(Y_sigma[idx_test,-1],pred_sigma[:,-1])
print(f"quality_dip interpolation held-out R^2: mu={r2q_mu:.3f}  sigma={r2q_sigma:.3f}")
joblib.dump({"m_mu":m_mu,"m_sigma":m_sigma,"FEQ":FEQ},f"{OUT}/detector_v2/v2_ridge_models.pkl")
np.save(f"{OUT}/detector_v2/v2_ridge_test_contexts.npy",contexts[idx_test])
print("saved v2_ridge_models.pkl")
