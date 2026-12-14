#!/usr/bin/env python3
"""Both untested levers combined: full-resolution (100 raw samples, not
20 bins) window fed to the CNN, plus flanking-base kinetics (dwell/mean/std
for the 5 bases centered on the focus G) as additional scalar features for
both GBM and CNN. Same context-held-out convention and honest ensemble-split
scheme (random_state 11/17/23) as build_cnn_detector.py, for direct
comparability with the prior progression (0.565/0.664/0.707/0.724/0.731)."""
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split as sk_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

OUT = "/oldhome/dana"
MIN_READS = 50
RAW_FEATURES = [f"raw_{s:03d}" for s in range(100)]
FLANK_TAGS = ["m2", "m1", "0", "p1", "p2"]
FLANK_FEATURES = [f"flank_{stat}_{tag}" for stat in ["dwell", "mean", "std"] for tag in FLANK_TAGS]
FEATURES = RAW_FEATURES + FLANK_FEATURES  # 100 + 15 = 115

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {device}", flush=True)

df = pd.read_parquet(f"{OUT}/real_data_features_v4_full.parquet").dropna(subset=FEATURES)
print(f"rows after dropna: {len(df):,}", flush=True)

qm = pd.read_parquet(f"{OUT}/detector_v2/oligo_quality_mismatch.parquet")[["read_id","context","mismatch","quality_dip"]]
before = len(df)
df = df.merge(qm, on=["read_id","context"], how="inner")
print(f"rows after joining quality/mismatch (forward-strand only): {len(df):,} (of {before:,}, {len(df)/before*100:.1f}%)", flush=True)
FEATURES = FEATURES + ["quality_dip"]
FLANK_FEATURES = FLANK_FEATURES + ["quality_dip"]  # goes in the CNN scalar branch alongside flanking kinetics
# "mismatch" dropped: near-zero variance in 99.8% of contexts on this oligo pool (matches earlier finding of ~0.16% overall mismatch rate here), breaks the per-context sigma>0 filter

ctrl = df[df.label == 0]
base = ctrl.groupby("context")[FEATURES].agg(["mean", "std", "count"])
base.columns = ["_".join(c) for c in base.columns]
base = base[base[f"{FEATURES[0]}_count"] >= MIN_READS]
for f in FEATURES:
    base = base[base[f"{f}_std"] > 0]
base = base.reset_index()
print(f"Contexts with >= {MIN_READS} real control reads: {len(base):,}", flush=True)

contexts = base["context"].values
ctx_train, ctx_test = sk_split(contexts, test_size=0.2, random_state=11)
ctx_fit, ctx_val = sk_split(ctx_train, test_size=0.15, random_state=17)
ctx_ens_tune, ctx_final = sk_split(ctx_test, test_size=0.7, random_state=23)
ctx_train_s, ctx_test_s = set(ctx_train), set(ctx_test)
ctx_fit, ctx_val = set(ctx_fit), set(ctx_val)
ctx_ens_tune, ctx_final = set(ctx_ens_tune), set(ctx_final)

baseline_lookup = base.set_index("context")

def zscore_rows(sub_df):
    b = baseline_lookup.loc[sub_df["context"].values]
    out = {}
    for f in FEATURES:
        out[f"z_{f}"] = (sub_df[f].values - b[f"{f}_mean"].values) / b[f"{f}_std"].values
    return pd.DataFrame(out, index=sub_df.index)

scoreable = df[df["context"].isin(set(contexts))].copy()
z = zscore_rows(scoreable)
scoreable = pd.concat([scoreable[["context", "label"]], z], axis=1)

zraw_cols = [f"z_{f}" for f in RAW_FEATURES]
zflank_cols = [f"z_{f}" for f in FLANK_FEATURES]

fit_df = scoreable[scoreable["context"].isin(ctx_fit)]
val_df = scoreable[scoreable["context"].isin(ctx_val)]
test_df = scoreable[scoreable["context"].isin(ctx_test_s)].copy()
print(f"fit rows: {len(fit_df):,}  val rows: {len(val_df):,}  test rows: {len(test_df):,}", flush=True)

# =====================================================================
# GBM on the full 115-feature set (unordered, tree-based)
# =====================================================================
train_full_df = scoreable[scoreable["context"].isin(ctx_train_s)]
gbm = HistGradientBoostingClassifier(max_iter=200, max_depth=3, learning_rate=0.05,
                                      early_stopping=True, random_state=11)
gbm.fit(train_full_df[zraw_cols + zflank_cols].values, train_full_df["label"].values)
gbm_prob_test_all = gbm.predict_proba(test_df[zraw_cols + zflank_cols].values)[:, 1]
gbm_auc_test_all = roc_auc_score(test_df["label"], gbm_prob_test_all)
print(f"\nGBM (100 raw + 15 flanking): held-out AUC = {gbm_auc_test_all:.4f}", flush=True)
print(f"(compare to 20-bin GBM: 0.7073)", flush=True)
joblib.dump(gbm, f"{OUT}/v2_gbm_model.pkl")

# =====================================================================
# CNN: conv over the ORDERED 100-sample raw window + flanking scalar branch
# =====================================================================
class FullResCNN(nn.Module):
    def __init__(self, n_scalar):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2), nn.BatchNorm1d(16), nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.scalar_mlp = nn.Sequential(nn.Linear(n_scalar, 24), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(64 + 24, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))

    def forward(self, x_raw, x_scalar):
        c = self.conv(x_raw).squeeze(-1)
        s = self.scalar_mlp(x_scalar)
        return self.head(torch.cat([c, s], dim=1)).squeeze(-1)

def make_tensors(d):
    xr = torch.tensor(d[zraw_cols].values, dtype=torch.float32).unsqueeze(1)  # (N,1,100)
    xs = torch.tensor(d[zflank_cols].values, dtype=torch.float32)             # (N,15)
    y = torch.tensor(d["label"].values, dtype=torch.float32)
    return xr, xs, y

xr_fit, xs_fit, y_fit = make_tensors(fit_df)
xr_val, xs_val, y_val = make_tensors(val_df)
xr_test, xs_test, y_test = make_tensors(test_df)

train_loader = DataLoader(TensorDataset(xr_fit, xs_fit, y_fit), batch_size=4096, shuffle=True)

model = FullResCNN(n_scalar=len(zflank_cols)).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"CNN params: {n_params:,}", flush=True)
n_pos, n_neg = (y_fit == 1).sum().item(), (y_fit == 0).sum().item()
pos_weight = torch.tensor([n_neg / n_pos], device=device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

xr_val_d, xs_val_d, y_val_np = xr_val.to(device), xs_val.to(device), y_val.numpy()

best_val_auc, best_state, patience, patience_ctr = -1, None, 5, 0
for epoch in range(30):
    model.train()
    for xr_b, xs_b, y_b in train_loader:
        xr_b, xs_b, y_b = xr_b.to(device), xs_b.to(device), y_b.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xr_b, xs_b), y_b)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        val_prob = torch.sigmoid(model(xr_val_d, xs_val_d)).cpu().numpy()
    val_auc = roc_auc_score(y_val_np, val_prob)
    print(f"epoch {epoch+1}: val AUC = {val_auc:.4f}", flush=True)
    if val_auc > best_val_auc:
        best_val_auc, best_state, patience_ctr = val_auc, {k: v.clone() for k, v in model.state_dict().items()}, 0
    else:
        patience_ctr += 1
        if patience_ctr >= patience:
            print("early stopping", flush=True)
            break

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    cnn_prob_test = torch.sigmoid(model(xr_test.to(device), xs_test.to(device))).cpu().numpy()
cnn_auc_test = roc_auc_score(y_test.numpy(), cnn_prob_test)
print(f"\nCNN (full-res 100 samples + flanking): held-out AUC = {cnn_auc_test:.4f}", flush=True)
print(f"(compare to 20-bin CNN: 0.7237)", flush=True)
torch.save(model.state_dict(), f"{OUT}/v2_cnn.pt")

# =====================================================================
# Ensemble: GBM + CNN, honest tune/final split
# =====================================================================
test_df["gbm_prob"] = gbm_prob_test_all
test_df["cnn_prob"] = cnn_prob_test

tune_mask = test_df["context"].isin(ctx_ens_tune).values
final_mask = test_df["context"].isin(ctx_final).values
print(f"\nensemble tune rows: {tune_mask.sum():,}  final rows: {final_mask.sum():,}", flush=True)

gbm_auc_final = roc_auc_score(test_df["label"][final_mask], test_df["gbm_prob"][final_mask])
cnn_auc_final = roc_auc_score(test_df["label"][final_mask], test_df["cnn_prob"][final_mask])
avg_prob_final = 0.5 * test_df["gbm_prob"][final_mask] + 0.5 * test_df["cnn_prob"][final_mask]
avg_auc_final = roc_auc_score(test_df["label"][final_mask], avg_prob_final)

stacker = LogisticRegression()
stacker.fit(test_df.loc[tune_mask, ["gbm_prob", "cnn_prob"]].values, test_df["label"][tune_mask])
stack_prob_final = stacker.predict_proba(test_df.loc[final_mask, ["gbm_prob", "cnn_prob"]].values)[:, 1]
stack_auc_final = roc_auc_score(test_df["label"][final_mask], stack_prob_final)

print(f"\n--- full-resolution final comparison, same held-out rows (n={final_mask.sum():,}) ---", flush=True)
print(f"GBM alone (100 raw + flanking):  {gbm_auc_final:.4f}", flush=True)
print(f"CNN alone (100 raw + flanking):  {cnn_auc_final:.4f}", flush=True)
print(f"Ensemble (average):              {avg_auc_final:.4f}", flush=True)
print(f"Ensemble (stacked):               {stack_auc_final:.4f}", flush=True)
print(f"\n(compare to 20-bin versions on the analogous final slice: GBM 0.7102, CNN 0.7237, avg ensemble 0.7306)", flush=True)

np.savez(f"{OUT}/full_res_validation.npz",
         gbm_auc_final=gbm_auc_final, cnn_auc_final=cnn_auc_final,
         avg_auc_final=avg_auc_final, stack_auc_final=stack_auc_final,
         gbm_auc_test_all=gbm_auc_test_all, cnn_auc_test=cnn_auc_test, best_val_auc=best_val_auc)
print(f"\nSaved -> {OUT}/full_res_validation.npz")
