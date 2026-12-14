#!/usr/bin/env python3
"""Extract two new things in one pass, combining both untested levers:
  (1) FULL-RESOLUTION window: all 100 raw samples of the +/-50 window,
      unbinned (vs. the 20-bin compromise used before).
  (2) FLANKING-BASE kinetics: dwell time + mean/std signal for the 5 bases
      centered on the focus G (offsets -2,-1,0,+1,+2), not just the focus
      base itself. Uses the same sequence_to_signal_mapping (s2s) logic
      verified in extract_dwell_shape_features.py (see that file's header).
"""
import glob
import numpy as np
import pandas as pd
from scipy.stats import skew
from remora.data_chunks import CoreRemoraDataset

GAN_DIR = "/oldhome/dana/old_oligo/NEW_gan_chunks"
CON_DIR = "/oldhome/dana/old_oligo/NEW_con_chunks"
CENTER = 200
HALF_WIDTH = 50
KMER_BEFORE = 4
OFFSETS = [-2, -1, 0, 1, 2]

def extract_context(path, label, verify=False):
    try:
        ds = CoreRemoraDataset(data_path=path, batch_size=100000, infinite_iter=False)
        ds.set_return_arrays(["signal", "read_id"])
        batch = ds.extract_batch()
    except Exception:
        return None
    if batch is None:
        return None
    sig = batch["signal"]  # (n, 1, 400)
    n = sig.shape[0]
    seq = ds.sequence[:n]
    seqlen = ds.sequence_lengths[:n]
    s2s = ds.sequence_to_signal_mapping[:n]
    if sig.shape[-1] < CENTER + HALF_WIDTH:
        return None

    window = sig[:, 0, CENTER - HALF_WIDTH:CENTER + HALF_WIDTH]  # (n, 100) raw, full resolution
    means = window.mean(axis=1)
    stds = window.std(axis=1)
    skews = skew(window, axis=1)

    dwells = np.full(n, -1, dtype=np.int32)
    mean_focus = np.full(n, np.nan, dtype=np.float32)
    std_focus = np.full(n, np.nan, dtype=np.float32)
    flank_dwell = np.full((n, len(OFFSETS)), np.nan, dtype=np.float32)
    flank_mean = np.full((n, len(OFFSETS)), np.nan, dtype=np.float32)
    flank_std = np.full((n, len(OFFSETS)), np.nan, dtype=np.float32)
    flat_sig = sig[:, 0, :]
    for i in range(n):
        valid = s2s[i, : seqlen[i] + 1]
        j = int(np.searchsorted(valid, CENTER, side="right") - 1)
        if j < 0 or j + 1 >= len(valid):
            continue
        st, en = int(valid[j]), int(valid[j + 1])
        if en <= st or en > flat_sig.shape[1]:
            continue
        if verify and i == 0:
            base_idx = j + KMER_BEFORE
            base_val = seq[i, base_idx] if base_idx < seq.shape[1] else -9
            print(f"    [verify] context={path.split('/')[-1]} j={j} dwell={en-st} "
                  f"seq[j+{KMER_BEFORE}]={base_val} (expect 2='G')", flush=True)
        dwells[i] = en - st
        seg = flat_sig[i, st:en]
        mean_focus[i] = seg.mean()
        std_focus[i] = seg.std() if seg.size > 1 else 0.0

        for k, off in enumerate(OFFSETS):
            jo = j + off
            if jo < 0 or jo + 1 >= len(valid):
                continue
            sto, eno = int(valid[jo]), int(valid[jo + 1])
            if eno <= sto or eno > flat_sig.shape[1] or sto < 0:
                continue
            fseg = flat_sig[i, sto:eno]
            flank_dwell[i, k] = eno - sto
            flank_mean[i, k] = fseg.mean()
            flank_std[i, k] = fseg.std() if fseg.size > 1 else 0.0

    context = path.rstrip("/").split("/")[-1]
    out = {
        "context": context, "label": label,
        "mean": means, "std": stds, "skew": skews,
        "dwell": dwells, "mean_focus": mean_focus, "std_focus": std_focus,
        "read_id": batch["read_id"],
    }
    for s in range(100):
        out[f"raw_{s:03d}"] = window[:, s]
    for k, off in enumerate(OFFSETS):
        tag = f"m{abs(off)}" if off < 0 else (f"p{off}" if off > 0 else "0")
        out[f"flank_dwell_{tag}"] = flank_dwell[:, k]
        out[f"flank_mean_{tag}"] = flank_mean[:, k]
        out[f"flank_std_{tag}"] = flank_std[:, k]
    return pd.DataFrame(out)

if __name__ == "__main__":
    rows = []
    gan_dirs = sorted(glob.glob(f"{GAN_DIR}/*"))
    con_dirs = sorted(glob.glob(f"{CON_DIR}/*"))
    print(f"gan contexts: {len(gan_dirs)}, con contexts: {len(con_dirs)}", flush=True)

    for i, d in enumerate(gan_dirs):
        r = extract_context(d, 1, verify=(i == 0))
        if r is not None:
            rows.append(r)
        if (i + 1) % 250 == 0:
            print(f"  gan: {i+1}/{len(gan_dirs)} contexts processed", flush=True)

    for i, d in enumerate(con_dirs):
        r = extract_context(d, 0, verify=(i == 0))
        if r is not None:
            rows.append(r)
        if (i + 1) % 250 == 0:
            print(f"  con: {i+1}/{len(con_dirs)} contexts processed", flush=True)

    df = pd.concat(rows, ignore_index=True)
    before = len(df)
    df = df[df["dwell"] > 0]
    print(f"dropped {before - len(df):,} rows with invalid dwell", flush=True)

    df.to_parquet("/oldhome/dana/real_data_features_v4_full.parquet")
    print(f"\nTotal rows: {len(df):,}")
    print(df.groupby("label").size())
    print(f"unique contexts: {df['context'].nunique()}")
    for off in OFFSETS:
        tag = f"m{abs(off)}" if off < 0 else (f"p{off}" if off > 0 else "0")
        n_valid = df[f"flank_dwell_{tag}"].notna().sum()
        print(f"  flank offset {off:+d}: {n_valid:,} valid rows ({n_valid/len(df)*100:.1f}%)")
    print("Saved -> /oldhome/dana/real_data_features_v4_full.parquet")
