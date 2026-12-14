"""Extend hybrid_baseline_table_4096.parquet with quality_dip mu/sigma (real where available, ridge-interpolated elsewhere)."""
import numpy as np, pandas as pd, joblib
OUT="/oldhome/dana"; MIN_READS=50
bt = pd.read_parquet(f"{OUT}/hybrid_baseline_table_4096.parquet")  # has kmer, mu_*/sigma_* for 115 features, has_real_data
df = pd.read_parquet(f"{OUT}/real_data_features_v4_full.parquet", columns=["context","label","read_id"]).query("label==0")
qm = pd.read_parquet(f"{OUT}/detector_v2/oligo_quality_mismatch.parquet")[["read_id","context","quality_dip"]]
df = df.merge(qm, on=["read_id","context"], how="inner")
df["kmer"] = df["context"].str.extract(r"oligo_\d+_([ACGT]{7})")
real = df.groupby("kmer")["quality_dip"].agg(["mean","std","count"]).reset_index()
real = real[(real["count"]>=MIN_READS) & (real["std"]>0)]
print(f"real quality_dip baseline: {len(real):,} kmers")
ridge = joblib.load(f"{OUT}/detector_v2/v2_ridge_models.pkl")
m_mu, m_sigma, FEQ = ridge["m_mu"], ridge["m_sigma"], ridge["FEQ"]
qidx = FEQ.index("quality_dip")
def encode_kmer(kmer):
    flank = kmer[:3]+kmer[4:]; bases="ACGT"; vec=np.zeros(6*4)
    for i,b in enumerate(flank): vec[i*4+bases.index(b)]=1
    return vec
allkmers = bt["kmer"].values
X = np.array([encode_kmer(k) for k in allkmers])
pred_mu = m_mu.predict(X)[:,qidx]; pred_sigma = m_sigma.predict(X)[:,qidx]
real_map = real.set_index("kmer")
mu = np.array([real_map.loc[k,"mean"] if k in real_map.index else pred_mu[i] for i,k in enumerate(allkmers)])
sigma = np.array([real_map.loc[k,"std"] if k in real_map.index else pred_sigma[i] for i,k in enumerate(allkmers)])
sigma = np.where(sigma>1e-6, sigma, np.median(sigma[sigma>1e-6]))
bt["mu_quality_dip"] = mu; bt["sigma_quality_dip"] = sigma
bt["has_real_quality_dip"] = bt["kmer"].isin(real_map.index)
bt.to_parquet(f"{OUT}/detector_v2/hybrid_baseline_table_4096_v2.parquet")
print(f"saved, {bt['has_real_quality_dip'].sum():,} kmers with real quality_dip baseline (of {len(bt):,})")
