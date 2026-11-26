# TCGA-AA-3516 Public Reference Outputs

Generated directly from the bundled sanitized UNI2-h embeddings (`example_data/TCGA-AA-3516.h5`,
3,343 non-overlapping 112-µm tiles at 0.50 µm/px) using `run_public_example.py`.

## Files

- `slide_summary.json` — compartment QC counts (`core`, `margin_in`, `margin_out`), whole-slide pathway-state fractions, dual state abundances, and peri-island zone counts.
- `tile_predictions.csv` — per-tile coordinates (µm), grid indices, 9-class tissue labels, compartment codes, 4-state labels, peri-island zones, and modules `M1–M3`.
- `pathtopo_178_features.csv` — all 178 retained PathTopo spatial architecture indicators for `TCGA-AA-3516`.
- `pathtopo_12_indicators.csv` — the 12 stage-independent overall-survival indicators with canonical names, spatial themes, and risk directions.
- `counterfactual_edits.csv` — exact before/after indicator values and raw deltas across all 7 whole-slide counterfactual spatial-state perturbations.
- `wsi_pathtopo_overview.png` — 4-panel whole-slide architectural visualization.
- `run_manifest.json` — exact software versions, device, runtime, and SHA-256 checksums.

## Regenerate

From the repository root:

```bash
python run_public_example.py --h5 example_data/TCGA-AA-3516.h5 --output outputs/TCGA-AA-3516 --device cpu
```
