"""Run the complete public PathTopo workflow on a colorectal cancer whole-slide image.

Supports two execution modes:
  1. Fast pre-extracted mode (default): runs directly from the bundled public
     TCGA-AA-3516 UNI2-h feature H5 (`example_data/TCGA-AA-3516.h5`), requiring
     no gated foundation-model weights and completing in a few seconds on CPU or GPU.
  2. Full raw-WSI mode (`--wsi <slide.svs> --uni2h-ckpt <pytorch_model.bin>`):
     tiles a user-supplied whole-slide image at 0.50 um/px (224 px = 112 um),
     extracts UNI2-h embeddings, and runs the full downstream PathTopo pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from clinical_and_counterfactual import compute_slide_state_abundances, run_slide_counterfactuals
from multiomics_and_mechanisms import assign_peri_island_zone_labels, delineate_peri_island_zones
from pathtopo_feature_engine import (
    PROGNOSTIC_12_DIRECTIONS,
    PROGNOSTIC_12_NAMES,
    PROGNOSTIC_12_ORDER,
    PROGNOSTIC_12_THEMES,
    compute_pathtopo_features,
    plot_pathtopo_overview,
)
from pathway_and_states import (
    STATE_DISPLAY_ORDER,
    STATE_NAMES,
    aggregate_pathway_modules,
    assign_pathway_states,
    predict_pathway_ensemble,
)
from wsi_and_compartments import (
    COMPARTMENT_NAMES,
    TISSUE_CLASSES,
    classify_tissue_patches,
    delineate_compartments,
    extract_uni2h_features_from_wsi,
    load_uni2h_features_h5,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _theme_lookup() -> dict[str, str]:
    out = {}
    for theme_name, fids in PROGNOSTIC_12_THEMES.items():
        for fid in fids:
            out[fid] = theme_name
    return out


def main() -> None:
    repo_root = Path(__file__).resolve().parent
    ref_dir = repo_root / "reference"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--h5",
        type=Path,
        default=repo_root / "example_data" / "TCGA-AA-3516.h5",
        help="Path to a UNI2-h 112-um patch feature HDF5 file (default: bundled TCGA-AA-3516.h5).",
    )
    parser.add_argument(
        "--wsi",
        type=Path,
        default=None,
        help="Optional raw WSI path (.svs/.ndpi/.mrxs). Requires --uni2h-ckpt.",
    )
    parser.add_argument(
        "--uni2h-ckpt",
        type=Path,
        default=None,
        help="Path to user-supplied UNI2-h pytorch_model.bin (only required with --wsi).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "outputs" / "TCGA-AA-3516",
        help="Output directory for predictions, indicators, counterfactuals, figure, and manifest.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        choices=("cpu", "cuda"),
        help="PyTorch inference device for the 3-seed pathway MLP ensemble (default: cpu).",
    )
    parser.add_argument(
        "--skip-counterfactuals",
        action="store_true",
        help="Skip the 7 whole-slide counterfactual perturbation runs.",
    )
    args = parser.parse_args()

    t0 = time.time()
    out_dir: Path = args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 01a: Acquire UNI2-h embeddings (either from raw WSI or pre-extracted H5)
    if args.wsi is not None:
        if args.uni2h_ckpt is None:
            raise SystemExit("--uni2h-ckpt must be provided when running from a raw --wsi file.")
        h5_path = out_dir / f"{args.wsi.stem}_uni2h.h5"
        extract_uni2h_features_from_wsi(args.wsi, args.uni2h_ckpt, h5_path, device=args.device)
    else:
        h5_path = args.h5
        if not h5_path.is_file():
            raise FileNotFoundError(f"Input feature H5 not found: {h5_path}")

    features, coords_um, slide_meta = load_uni2h_features_h5(h5_path)
    slide_name = slide_meta["slide_name"]

    # Step 01b: 9-class tissue linear probe (with DEB replacement) + compartments QC
    probe_path = ref_dir / "tissue_probe_weights.npz"
    tissue_labels, raw_tissue_labels, tissue_proba = classify_tissue_patches(features, probe_path)
    comp_code, rc, grid_shape, qc = delineate_compartments(coords_um, tissue_labels)

    # Step 02: 3-seed CLS+8-neighbour pathway prediction, 7 modules, and K=4 states
    ckpt_paths = [ref_dir / f"pathway_ensemble_seed{s}.pt" for s in (17, 29, 43)]
    modules_path = ref_dir / "modules.json"
    centers_path = ref_dir / "state_centers_K4.json"
    defs_path = ref_dir / "indicator_definitions.csv"

    pathway_scores, pathway_names, neighbor_count = predict_pathway_ensemble(
        features, coords_um, ckpt_paths, device=args.device
    )
    module_matrix, module_names = aggregate_pathway_modules(pathway_scores, pathway_names, modules_path)
    states, _ = assign_pathway_states(module_matrix, centers_path)

    # Step 03: All 178 retained spatial geometry indicators + peri-island zones
    defs_df = pd.read_csv(defs_path)
    retained_ids = defs_df["indicator_id"].tolist()
    feat_dict = compute_pathtopo_features(
        rc,
        tissue_labels,
        tissue_proba,
        states,
        comp_code,
        module_matrix,
        retained_ids=retained_ids,
    )
    abundances = compute_slide_state_abundances(tissue_labels, states, comp_code)
    peri_zones, n_cc_islands = delineate_peri_island_zones(rc, tissue_labels, comp_code, states)
    zone_labels = assign_peri_island_zone_labels(peri_zones, len(features))

    # Export tile-level table
    class_arr = np.asarray(TISSUE_CLASSES)
    tile_df = pd.DataFrame({
        "tile_index": np.arange(len(features), dtype=int),
        "x_um": np.round(coords_um[:, 0], 2),
        "y_um": np.round(coords_um[:, 1], 2),
        "grid_row": rc[:, 0],
        "grid_col": rc[:, 1],
        "neighbor_count": neighbor_count,
        "tissue_class_id": tissue_labels,
        "tissue_class": class_arr[tissue_labels - 1],
        "tissue_class_raw": class_arr[raw_tissue_labels - 1],
        "stromal_prob": np.round(tissue_proba[:, 7] + tissue_proba[:, 3], 5),
        "compartment_code": comp_code,
        "compartment": [COMPARTMENT_NAMES[int(c)] for c in comp_code],
        "pathway_state_id": states,
        "pathway_state": [STATE_NAMES[int(s)] for s in states],
        "peri_island_zone": zone_labels,
        "M1_inflammation": np.round(module_matrix[:, 0], 5),
        "M2_emt_stroma": np.round(module_matrix[:, 1], 5),
        "M3_cell_cycle": np.round(module_matrix[:, 2], 5),
    })
    tile_csv = out_dir / "tile_predictions.csv"
    tile_df.to_csv(tile_csv, index=False)

    # Export all 178 retained indicators (wide 1-row table + tidy 12-indicator summary)
    feat178_row = {"slide_id": slide_name, "n_patches": len(features), "n_region": qc["tumour_region"], **feat_dict}
    feat178_csv = out_dir / "pathtopo_178_features.csv"
    pd.DataFrame([feat178_row]).to_csv(feat178_csv, index=False)

    theme_map = _theme_lookup()
    feat12_rows = [
        {
            "indicator_id": fid,
            "indicator_name": PROGNOSTIC_12_NAMES[fid],
            "spatial_theme": theme_map[fid],
            "risk_direction": "+1 (higher = higher mortality risk)" if PROGNOSTIC_12_DIRECTIONS[fid] > 0 else "-1 (higher = lower mortality risk)",
            "value": float(feat_dict[fid]),
        }
        for fid in PROGNOSTIC_12_ORDER
    ]
    feat12_csv = out_dir / "pathtopo_12_indicators.csv"
    pd.DataFrame(feat12_rows).to_csv(feat12_csv, index=False)

    # Step 04: Whole-slide counterfactual spatial edits
    output_files = [tile_csv, feat178_csv, feat12_csv]
    if not args.skip_counterfactuals:
        cf_df = run_slide_counterfactuals(rc, tissue_labels, tissue_proba, states, comp_code, module_matrix)
        cf_csv = out_dir / "counterfactual_edits.csv"
        cf_df.to_csv(cf_csv, index=False)
        output_files.append(cf_csv)

    # Whole-slide 4-panel architectural visualization
    overview_png = out_dir / "wsi_pathtopo_overview.png"
    plot_pathtopo_overview(
        rc,
        tissue_labels,
        comp_code,
        states,
        peri_zones,
        overview_png,
        slide_name=slide_name,
        qc_summary=qc,
    )
    output_files.append(overview_png)

    # Slide summary JSON
    n_computable_178 = int(sum(np.isfinite(v) for v in feat_dict.values()))
    n_computable_12 = int(sum(np.isfinite(feat_dict[fid]) for fid in PROGNOSTIC_12_ORDER))
    slide_summary = {
        "slide_id": slide_name,
        "grid_shape_rows_cols": list(grid_shape),
        "compartment_qc": qc,
        "state_fractions_whole_slide": {
            STATE_NAMES[k]: round(float((states == k).mean()), 6) for k in STATE_DISPLAY_ORDER
        },
        "state_abundances": {k: round(float(v), 6) if np.isfinite(v) else None for k, v in abundances.items()},
        "peri_island_zones": {
            "n_cell_cycle_islands": n_cc_islands,
            "island_interior_tiles": int(peri_zones["II"].sum()),
            "island_edge_tiles": int(peri_zones["IE"].sum()),
            "inter_island_tiles": int(peri_zones["OB"].sum()),
            "periphery_tiles": int(peri_zones["OP"].sum()),
        },
        "indicators_computable": {
            "retained_178": f"{n_computable_178}/178",
            "prognostic_12": f"{n_computable_12}/12",
        },
        "index_note": (
            "The composite PathTopo index requires within-cohort z-standardization across a multi-patient cohort "
            "(see compute_pathtopo_index() in pathtopo_feature_engine.py). Raw values for all 12 indicators are "
            "exported in pathtopo_12_indicators.csv."
        ),
    }
    summary_json = out_dir / "slide_summary.json"
    summary_json.write_text(json.dumps(slide_summary, indent=2) + "\n", encoding="utf-8")
    output_files.append(summary_json)

    # Reproducibility manifest (portable relative names only; zero local absolute paths)
    tracked_pkgs = ["numpy", "scipy", "pandas", "scikit-image", "h5py", "torch", "matplotlib"]
    versions = {}
    for pkg in tracked_pkgs:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"

    code_files = [
        "wsi_and_compartments.py",
        "pathway_and_states.py",
        "pathtopo_feature_engine.py",
        "clinical_and_counterfactual.py",
        "multiomics_and_mechanisms.py",
        "run_public_example.py",
    ]
    manifest = {
        "slide_id": slide_name,
        "input_file": h5_path.name,
        "input_sha256": sha256_file(h5_path),
        "device": args.device,
        "python_version": platform.python_version(),
        "package_versions": versions,
        "reference_sha256": {
            p.name: sha256_file(p)
            for p in [probe_path, *ckpt_paths, modules_path, centers_path, defs_path]
        },
        "code_sha256": {name: sha256_file(repo_root / name) for name in code_files},
        "output_sha256": {p.name: sha256_file(p) for p in output_files},
        "elapsed_seconds": round(time.time() - t0, 2),
        "scope": (
            "Method-level reproducibility run on a public TCGA colorectal cancer slide. "
            "Private hospital clinical cohorts are not distributed."
        ),
    }
    manifest_path = out_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(slide_summary, indent=2))
    print(f"\nCompleted {slide_name} in {manifest['elapsed_seconds']}s -> {out_dir}")


if __name__ == "__main__":
    main()
