# GANCODE

Ganciclovir Analysis of Nanopore Current for On-genome Drug Embedding detection is deep learning framework for detecting the nucleoside analog drug ganciclovir (GCV) directly from nanopore sequencing signal. It is trained on synthetic degenerate oligonucleotides and applied to CMV-infected fibroblast cells.

This repository contains the core analysis pipeline (feature extraction, model training, validation, and genomic application) and the trained production model weights. It does not include raw sequencing data (pod5/BAM files) or the intermediate feature tables as they are too large to host here.

## Pipeline

Scripts are numbered in the order they run. Each script's docstring (where present) and its hardcoded `OUT`/path variables describe its expected inputs and outputs. Update those paths to point at your own data directory before running; they currently assume the original project's absolute paths.

1. **`scripts/01_feature_extraction/`** — extracts per-read signal and basecall features from nanopore chunks.
   - `extract_full_resolution_features.py`: 100 raw ionic-current samples plus flanking-base dwell/mean/std kinetics, centered on each read's reference G (or GCV) position.
   - `extract_quality_mismatch.py`: basecall quality-dip and mismatch features at the same position.
2. **`scripts/02_baseline_interpolation/`** — builds the per-7-mer-context baseline used to z-score features.
   - `extend_ridge_with_quality.py`: fits the ridge-regression model that interpolates a baseline for undersampled (<50 reads) 7-mer contexts from flanking-base identity.
   - `build_hybrid_baseline_v2.py`: combines directly-measured and ridge-interpolated baselines into one lookup table across all 4,096 possible 7-mer contexts.
3. **`scripts/03_train_model/build_v2_detector.py`** — trains the two model components (a HistGradientBoosting classifier and a 1D CNN) on z-scored features from the training oligonucleotide pool, and saves the production weights.
4. **`scripts/04_validation/`**
   - `compute_v2_ci_and_figure.py`: held-out-context evaluation (same sequencing run), comparing real vs. ridge-interpolated baselines.
   - `validate_v2_independent_oligo.py`: cross-run validation on an independent oligonucleotide sequenced in a separate nanopore run.
5. **`scripts/05_genomic_application/`** — applies the trained model genome-wide to CMV sequencing data.
   - `score_forward_v2_p9599.py` / `score_reverse_v2_p9599.py`: score every forward-reference G / reverse-reference C position in each sequencing library.
   - `per_site_scan_p9599.py`: per-site one-sided Fisher's exact test (treated vs. control dose) with Benjamini-Hochberg FDR correction across all tested sites.

## Model

The `models/` directory contains the trained production artifacts:
- `v2_gbm_model.pkl` — HistGradientBoostingClassifier (scikit-learn)
- `v2_cnn.pt` — 1D CNN weights (PyTorch `state_dict`)
- `v2_ridge_models.pkl` — ridge-regression baseline-interpolation models
- `hybrid_baseline_table_4096_v2.parquet` — the combined per-context baseline lookup table

The GCV incorporation score for a read is the unweighted average of the GBM and CNN output probabilities.

## Requirements

See `requirements.txt`. Feature extraction additionally requires Oxford Nanopore's `remora` package (for `CoreRemoraDataset`) and `pod5`/`pysam` for reading raw signal and alignment data.
