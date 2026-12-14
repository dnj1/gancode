#!/usr/bin/env python3
"""The decisive test: does the full-resolution + flanking-kinetics GBM+CNN
ensemble (0.818 held-out-context) actually hold up on the independent oligo
from a COMPLETELY DIFFERENT sequencing run -- the same test that originally
caught the ConvLSTM's failure (95% in-sample vs ~0.50 cross-run).

Reuses the exact io.Read + sig_map_refiner API validated in
check_refined_signal.py (same model checkpoint's refiner, same GT_POS=29,
same oligo_control contig for both control/gcv reads -- see that file's
header for why). Extracts the SAME full-resolution 100-sample window +
5-position flanking dwell/mean/std used to train full_res_gbm_model.pkl /
full_res_cnn.pt, z-scores against the SAME context's (ACTGATC) real control
baseline (rebuilt fresh from real_data_features_v4_full.parquet), and scores
with both trained models plus their simple-average ensemble.
"""
import glob
import numpy as np
import pandas as pd
import pysam
import pod5
import torch
import torch.nn as nn
import joblib
from remora.model_util import load_model
from remora import io as remora_io
from sklearn.metrics import roc_auc_score

OUT = "/oldhome/dana"
GT_POS = 29
OFFSETS = [-2, -1, 0, 1, 2]
N_PER_SAMPLE = 5000
KMER = "ACTGATC"  # local 7-mer at ref pos 29, established earlier this project
CONTEXT_MATCH = f"_{KMER}"  # context string ends in this in the training table

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {device}", flush=True)

# =====================================================================
# Rebuild the real-control baseline for this exact context from the
# full-resolution training table (same MIN_READS convention, but we only
# need this ONE context here).
# =====================================================================
RAW_FEATURES = [f"raw_{s:03d}" for s in range(100)]
FLANK_TAGS = ["m2", "m1", "0", "p1", "p2"]
FLANK_FEATURES = [f"flank_{stat}_{tag}" for stat in ["dwell", "mean", "std"] for tag in FLANK_TAGS]
FEATURES = RAW_FEATURES + FLANK_FEATURES

df = pd.read_parquet(f"{OUT}/real_data_features_v4_full.parquet", columns=["context", "label", "read_id"] + FEATURES)
ctx_rows = df[df["context"].str.endswith(CONTEXT_MATCH)]
ctx_name = ctx_rows["context"].iloc[0] if len(ctx_rows) else None
print(f"matched training context: {ctx_name}", flush=True)
qm = pd.read_parquet(f"{OUT}/detector_v2/oligo_quality_mismatch.parquet")[["read_id", "context", "quality_dip"]]
ctx_rows = ctx_rows.merge(qm, on=["read_id", "context"], how="inner")
print(f"matched context rows with quality_dip (forward-strand): {len(ctx_rows):,}", flush=True)
FEATURES = FEATURES + ["quality_dip"]
ctrl_ctx = ctx_rows[ctx_rows.label == 0]
print(f"real control reads at this context: {len(ctrl_ctx):,}", flush=True)
mu = ctrl_ctx[FEATURES].mean()
sigma = ctrl_ctx[FEATURES].std()

# =====================================================================
# Extract the same features from the independent oligo (different run)
# =====================================================================
print("Loading model metadata for signal refinement...", flush=True)
_, model_metadata = load_model(
    "/oldhome/dana/old_oligo/train_results_hardneg_7mer/model_best.pt", device=None
)
sig_map_refiner = model_metadata["sig_map_refiner"]
pa_scaling = model_metadata.get("pa_scaling")

def collect(bam_path, pod5_dir, contig, label, n_max):
    bam = pysam.AlignmentFile(bam_path, "rb", check_sq=False)
    targets = []
    for read in bam.fetch(contig):
        if len(targets) >= n_max:
            break
        if read.is_secondary or read.is_supplementary or read.is_unmapped:
            continue
        targets.append(read)
    bam.close()
    target_ids = {r.query_name: r for r in targets}
    print(f"{label}: {len(target_ids)} candidate reads", flush=True)

    remaining = set(target_ids.keys())
    rows = []
    for f in sorted(glob.glob(f"{pod5_dir}/*.pod5")):
        if not remaining:
            break
        with pod5.Reader(f) as reader:
            for p5read in reader.reads():
                rid = str(p5read.read_id)
                if rid not in remaining:
                    continue
                remaining.discard(rid)
                bam_rec = target_ids[rid]
                try:
                    io_read = remora_io.Read.from_pod5_and_alignment(
                        p5read, bam_rec, pa_scaling=pa_scaling
                    )
                    io_read.set_refine_signal_mapping(sig_map_refiner, ref_mapping=True)
                except Exception:
                    continue
                r2s = io_read.ref_to_signal
                if r2s is None or GT_POS + max(OFFSETS) + 1 >= len(r2s) or GT_POS + min(OFFSETS) < 0:
                    continue
                sig = io_read.norm_signal
                focus_idx = (int(r2s[GT_POS]) + int(r2s[GT_POS + 1])) // 2
                st, en = focus_idx - 50, focus_idx + 50
                if st < 0 or en > len(sig):
                    continue
                window = sig[st:en]
                row = {f"raw_{s:03d}": window[s] for s in range(100)}
                q = bam_rec.query_qualities
                if q is None:
                    continue
                d = {rp: qp for qp, rp in bam_rec.get_aligned_pairs() if rp is not None}
                FAR = [-12, -11, -10, 10, 11, 12]
                qp_c = d.get(GT_POS)
                far_q = [q[d[GT_POS + o]] for o in FAR if (GT_POS + o) in d and d[GT_POS + o] is not None]
                if qp_c is None or len(far_q) < 4:
                    continue
                row["quality_dip"] = float(q[qp_c]) - float(np.mean(far_q))
                ok = True
                for off in OFFSETS:
                    tag = f"m{abs(off)}" if off < 0 else (f"p{off}" if off > 0 else "0")
                    p = GT_POS + off
                    fst, fen = int(r2s[p]), int(r2s[p + 1])
                    if fen <= fst or fen > len(sig):
                        ok = False
                        break
                    fseg = sig[fst:fen]
                    row[f"flank_dwell_{tag}"] = fen - fst
                    row[f"flank_mean_{tag}"] = fseg.mean()
                    row[f"flank_std_{tag}"] = fseg.std() if fseg.size > 1 else 0.0
                if not ok:
                    continue
                rows.append(row)
                if not remaining:
                    break
    print(f"{label}: {len(rows):,} reads with full feature set at pos {GT_POS}", flush=True)
    return pd.DataFrame(rows)

ctrl_df = collect("/oldhome/dana/new_control_realigned.sorted.bam", "/oldhome/dana/pod5_control",
                   "oligo_control", "control", N_PER_SAMPLE)
gcv_df = collect("/oldhome/dana/new_gcv_realigned.sorted.bam", "/oldhome/dana/pod5_gcv",
                  "oligo_control", "gcv", N_PER_SAMPLE)

ctrl_df["label"] = 0
gcv_df["label"] = 1
ind_df = pd.concat([ctrl_df, gcv_df], ignore_index=True)
ind_df.to_parquet(f"{OUT}/detector_v2/independent_oligo_v2_features.parquet")
print(f"\nSaved raw extraction -> {OUT}/detector_v2/independent_oligo_v2_features.parquet", flush=True)

# =====================================================================
# Z-score against the training context's real control baseline, then score
# =====================================================================
for f in FEATURES:
    ind_df[f"z_{f}"] = (ind_df[f] - mu[f]) / sigma[f]

zraw_cols = [f"z_{f}" for f in RAW_FEATURES]
FLANK_FEATURES = FLANK_FEATURES + ["quality_dip"]
zflank_cols = [f"z_{f}" for f in FLANK_FEATURES]

gbm = joblib.load(f"{OUT}/v2_gbm_model.pkl")
gbm_prob = gbm.predict_proba(ind_df[zraw_cols + zflank_cols].values)[:, 1]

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

model = FullResCNN(n_scalar=len(zflank_cols)).to(device)
model.load_state_dict(torch.load(f"{OUT}/v2_cnn.pt", map_location=device, weights_only=True))
model.eval()
xr = torch.tensor(ind_df[zraw_cols].values, dtype=torch.float32).unsqueeze(1).to(device)
xs = torch.tensor(ind_df[zflank_cols].values, dtype=torch.float32).to(device)
with torch.no_grad():
    cnn_prob = torch.sigmoid(model(xr, xs)).cpu().numpy()

ind_df["gbm_prob"] = gbm_prob
ind_df["cnn_prob"] = cnn_prob
ind_df["ens_prob"] = 0.5 * gbm_prob + 0.5 * cnn_prob

labels = ind_df["label"].values
auc_gbm = roc_auc_score(labels, ind_df["gbm_prob"])
auc_cnn = roc_auc_score(labels, ind_df["cnn_prob"])
auc_ens = roc_auc_score(labels, ind_df["ens_prob"])
print(f"\n=== INDEPENDENT OLIGO (cross-run) VALIDATION ===")
print(f"n_control={len(ctrl_df):,}  n_gcv={len(gcv_df):,}")
print(f"GBM alone:  AUC = {auc_gbm:.4f}")
print(f"CNN alone:  AUC = {auc_cnn:.4f}")
print(f"Ensemble:   AUC = {auc_ens:.4f}")
print(f"(compare to held-out-context, same-run numbers: GBM 0.749, CNN 0.815, ensemble 0.818)")

np.savez(f"{OUT}/detector_v2/v2_independent_oligo_validation.npz",
         auc_gbm=auc_gbm, auc_cnn=auc_cnn, auc_ens=auc_ens,
         gbm_prob=gbm_prob, cnn_prob=cnn_prob, labels=labels)
print(f"\nSaved -> {OUT}/detector_v2/v2_independent_oligo_validation.npz")
