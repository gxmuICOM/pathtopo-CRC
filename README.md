# PathTopo-CRC

**PathTopo** is an interpretable computational pathology framework that converts routine H&E whole-slide images (WSIs) into whole-slide maps of four signalling pathway states and quantifies tumour spatial architecture across **178 outcome-blind geometric indicators** spanning five dimensions in colorectal cancer (CRC).

Instead of measuring only *how much* of a pathway or tissue compartment is present, PathTopo quantifies *how* pathway-active domains are spatially organized, partitioned, and coupled across the tumour core and invasive margin.

---

## Repository Purpose & Reproducibility Scope

This repository provides the clean, portable, method-level core of the PathTopo computational workflow described in the manuscript:

- **Included**:
  - Complete end-to-end Python implementation from WSI tiling/UNI2-h embeddings → 9-class tissue probe & tumour compartments → 50 Hallmark pathway inference & K = 4 state assignment → all 6 rounds of spatial geometry indicators (243 designed / 178 retained) → 12 independent prognostic indicators & equal-weighted PathTopo index → 7 whole-slide counterfactual spatial-state editing operators → multicentre survival, dual-abundance, and multi-omics/peri-island statistical modules.
  - Lightweight, locked PathTopo model weights and reference definitions (`reference/`): 9-class tissue linear probe (`tissue_probe_weights.npz`), 3-seed CLS + 8-neighbour Hallmark pathway predictor ensemble (`pathway_ensemble_seed{17,29,43}.pt`), 7-module parameters (`modules.json`), K = 4 state centroids (`state_centers_K4.json`), and canonical metadata for all 178 retained indicators (`indicator_definitions.csv`).
  - A complete, self-contained runnable demonstration on a public TCGA colorectal cancer slide (`TCGA-AA-3516`, `example_data/TCGA-AA-3516.h5`) together with verified reference outputs (`outputs/TCGA-AA-3516/`).
- **Not included (by ethical and licensing design)**:
  - Private hospital WSI files and patient-level clinical/survival tables from the four institutional cohorts (restricted under institutional ethical governance; de-identified institutional data are available from the corresponding author upon reasonable request).
  - Third-party UNI2-h foundation-model weights (users running raw WSI extraction must obtain UNI2-h directly from MahmoodLab under its official HuggingFace license).
  - Manuscript figure-assembly and formatting scripts.

---

## Repository Layout

```text
.
├── wsi_and_compartments.py          # Step 01: 112-um WSI grid, UNI2-h loader/extractor, 9-class tissue probe, tumour bed & core/margin QC
├── pathway_and_states.py            # Step 02: CLS+8-neighbour 50-Hallmark MLP ensemble, 7 modules, per-slide z-scored K=4 states
├── pathtopo_feature_engine.py       # Step 03: Frozen R1–R6 geometric indicator engine (178 retained / 12 prognostic), PathTopo index, overview plot
├── clinical_and_counterfactual.py   # Step 04: Two-stage DL meta-analysis, Cox/logistic/abundance/L1 transfer, 7 counterfactual edit operators
├── multiomics_and_mechanisms.py     # Step 05: Partial Spearman, bulk multi-omics helpers, peri-island zones (II/IE/OB/OP), Hedges' g pooling
├── run_public_example.py            # End-to-end runnable CLI demonstration on public TCGA-AA-3516
├── example_usage.md                 # Step-by-step usage guide (pre-extracted H5 & raw WSI)
├── environment.yml                  # Conda environment specification
├── requirements.txt                 # Pip dependencies
├── reference/                       # Locked PathTopo weights, K=4 centroids, module & indicator definitions
├── example_data/
│   ├── TCGA-AA-3516.h5              # Sanitized UNI2-h embeddings (3,343 tiles at 112 um) for public TCGA slide
│   └── svs_download.txt             # Public GDC portal instructions for the original TCGA-AA-3516 SVS
└── outputs/
    └── TCGA-AA-3516/                # Verified reference outputs, 4-panel overview PNG, and SHA-256 manifest
```

---

## Quick Start

### 1. Environment Setup

```bash
conda env create -f environment.yml
conda activate pathtopo-crc
```

Or install into an existing Python ≥ 3.10 environment:

```bash
pip install -r requirements.txt
```

### 2. Run the Public TCGA-AA-3516 End-to-End Example (CPU or GPU)

From the repository root:

```bash
python run_public_example.py --device cpu
```

This runs the entire PathTopo pipeline on the bundled public `TCGA-AA-3516` UNI2-h embeddings (3,343 non-overlapping 112-µm tiles) in ~15–30 seconds on CPU (faster with `--device cuda`), regenerating all files in `outputs/TCGA-AA-3516/`:

- `tile_predictions.csv` — per-tile coordinates, tissue class, compartment, 4-state label, peri-island zone, and pathway modules (`M1–M3`)
- `pathtopo_178_features.csv` — all 178 retained spatial geometry indicators
- `pathtopo_12_indicators.csv` — the 12 stage-independent prognostic indicators with canonical names, themes, and risk directions
- `counterfactual_edits.csv` — exact before/after indicator values and deltas across all 7 whole-slide counterfactual spatial edits
- `slide_summary.json` — compartment QC, whole-slide state fractions, dual abundances, and peri-island zone counts
- `wsi_pathtopo_overview.png` — 4-panel whole-slide architectural overview (tissue classes, compartments, 4 pathway states, peri-island zones)
- `run_manifest.json` — Python/package versions, runtime, and SHA-256 checksums for inputs, reference weights, code, and outputs

See [`example_usage.md`](example_usage.md) for raw `.svs` whole-slide inference (using a user-supplied UNI2-h checkpoint) and multi-patient cohort PathTopo index / statistical API examples.

---

## Workflow Summary

1. **Step 01 — Tissue segmentation & compartments (`wsi_and_compartments.py`)**:
   - Non-overlapping 224 × 224 px tiles at 0.50 µm/px (112 µm physical spacing) encoded with UNI2-h (1,536 dimensions).
   - 9-class Kather linear probe (`ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, TUM`) with pre-specified `DEB` replacement by the second most probable class.
   - Smoothed tumour region (morphological closing radius = 2 patches, 8-connected components ≥ 10 patches, hole filling) + geodesic 0.5-mm peritumoural rim through tissue excluding `NORM`.
   - Objective spatial QC requires ≥ 50 valid tiles in both the tumour core and the invasive margin (`inner host-side band + outer rim`).

2. **Step 02 — Pathway states (`pathway_and_states.py`)**:
   - CLS + zero-initialized 8-neighbour context residual MLP ensemble (`seeds 17, 29, 43`), pretrained on 50 ordinary Visium sections and fine-tuned on 9 Visium HD sections to predict 50 MSigDB Hallmark UCell2500 scores.
   - Aggregation into 7 canonical pathway modules (`M1–M7`), per-slide z-standardization, and nearest-centroid assignment to four pathway states: **Cell-cycle (3)**, **Metabolic-stress (1)**, **Inflammatory-EMT (2)**, and **Low-activity (0)**.

3. **Step 03 — Spatial geometry library & PathTopo index (`pathtopo_feature_engine.py`)**:
   - Computes all 6 frozen rounds (`R1–R6`) covering 5 geometric dimensions (Aggregation/dispersion, Scale/extent, Contact/interface, Direction/gradient, Shape/complexity); 178 indicators pass outcome-blind coverage and Visium HD fidelity gates.
   - Across multicentre overall-survival screening, 12 stage-independent indicators emerge across three spatial themes:
     - **Theme 1 (Inflammatory-EMT fragmentation)**: `R6.C04`, `R6.C01`, `R6.K03`, `R1.C02`
     - **Theme 2 (Cell-cycle vs Metabolic-stress territory)**: `R1.C01`, `R2.S01`, `R6.A02`, `R2.S02`, `R4.A02`, `R2.U04`
     - **Theme 3 (Spacing of Cell-cycle islands)**: `R6.A07` (geodesic), `R4.D01` (unconstrained)
   - The **PathTopo index** averages within-cohort z-standardized, risk-direction-aligned values of all 12 indicators with equal weights (zero fitted outcome weights), then re-standardizes within each cohort.

4. **Step 04 — Clinical statistics & counterfactual edits (`clinical_and_counterfactual.py`)**:
   - Two-stage DerSimonian–Laird random-effects meta-analysis, dual state-abundance adjustment (tumour-bed vs domain fractions), stratified log-rank, bootstrap ΔC-index, L1-penalized Cox external transfer, and all 7 whole-slide counterfactual spatial edits.

5. **Step 05 — Multi-omics & peri-island mechanisms (`multiomics_and_mechanisms.py`)**:
   - Rank-residualized partial Spearman correlation, bulk signature/CNA/CMS testing, Cell-cycle peri-island zone delineation (`II`, `IE`, `OB`, `OP`), and per-slide Hedges' *g* random-effects pooling.

---

## Notes on Numerical Precision

Small floating-point differences (`~1e-6`) in neural-network pathway predictions may occur between CPU and GPU execution or across PyTorch/CUDA versions. The reference outputs in `outputs/TCGA-AA-3516/` record the exact execution device, software versions, and SHA-256 hashes in `run_manifest.json`.

## License

Code in this repository is released under the MIT License (see [`LICENSE`](LICENSE)).
