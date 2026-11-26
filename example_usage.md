# PathTopo-CRC Usage Examples

## 1. Fast End-to-End Run on Bundled Public TCGA Slide (`TCGA-AA-3516`)

No gated foundation-model download or GPU is required for the bundled pre-extracted UNI2-h embeddings (`example_data/TCGA-AA-3516.h5`, 3,343 tiles at 112 µm):

```bash
python run_public_example.py \
  --h5 example_data/TCGA-AA-3516.h5 \
  --output outputs/TCGA-AA-3516 \
  --device cpu
```

Pass `--device cuda` to run the 3-seed pathway MLP ensemble on GPU.

---

## 2. Running From a Raw Whole-Slide Image (`.svs`)

1. Download the public TCGA slide (see `example_data/svs_download.txt`) or supply your own CRC H&E WSI.
2. Obtain the UNI2-h checkpoint (`pytorch_model.bin`) from MahmoodLab under its official HuggingFace terms.
3. Run:

```bash
python run_public_example.py \
  --wsi /path/to/TCGA-AA-3516.svs \
  --uni2h-ckpt /path/to/UNI2-h/pytorch_model.bin \
  --output outputs/TCGA-AA-3516_from_wsi \
  --device cuda
```

Note: Raw WSI tiling in `extract_uni2h_features_from_wsi()` uses an automatic thumbnail Otsu mask; exact manuscript tile counts on TCGA slides reflect human-audited pen/artefact masks stored in `example_data/TCGA-AA-3516.h5`.

---

## 3. Computing the Cohort PathTopo Index Across Multiple Patients

The composite PathTopo index is defined via within-cohort z-standardization of the 12 stage-independent prognostic indicators and therefore requires a multi-patient cohort table (`n >= 2` per cohort):

```python
import pandas as pd
from pathtopo_feature_engine import compute_pathtopo_index

# cohort_df contains patient_id, cohort, and the 12 indicator columns
# (R6.C04, R6.C01, R6.K03, R1.C02, R1.C01, R2.S01, R6.A02, R2.S02, R4.A02, R2.U04, R6.A07, R4.D01)
cohort_df = pd.read_csv("cohort_patient_features.csv")
cohort_df["pathtopo_index"] = compute_pathtopo_index(cohort_df, cohort_col="cohort")
```

---

## 4. Multicentre Survival Meta-Analysis & Dual-Abundance Adjustment

```python
import pandas as pd
from clinical_and_counterfactual import (
    abundance_adjusted_os_meta,
    evaluate_delta_c_index,
    multicentre_feature_association,
)

patients = pd.read_csv("cohort_clinical_and_features.csv")

# Stage-adjusted overall survival meta-analysis across cohorts
meta_os, per_cohort_os = multicentre_feature_association(
    patients,
    feature_cols=["R6.A07", "R4.D01", "R6.C04"],
    endpoint="OS_adj",
    endpoint_type="os_adjusted",
    cohort_col="cohort",
    time_col="os_months",
    event_col="os_event",
    covariate_cols=("t34", "n_pos", "m1", "age10", "male"),
)

# Tumour-bed state-abundance adjustment across the 12 indicators
abund_df = abundance_adjusted_os_meta(
    patients,
    abundance_prefix="bed_state",
    cohort_col="cohort",
)
```
