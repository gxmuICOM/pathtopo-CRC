"""PathTopo-CRC: Interpretable pathway-state spatial topology framework for colorectal cancer."""

__version__ = "1.0.0"

from .wsi_and_compartments import (
    TISSUE_CLASSES,
    classify_tissue_patches,
    delineate_compartments,
    load_uni2h_features_h5,
)
from .pathway_and_states import (
    STATE_NAMES,
    PathwayContextMLP,
    aggregate_pathway_modules,
    assign_pathway_states,
    compute_neighbor_context,
    predict_pathway_ensemble,
)
from .pathtopo_feature_engine import (
    PROGNOSTIC_12_DIRECTIONS,
    PROGNOSTIC_12_NAMES,
    PROGNOSTIC_12_THEMES,
    compute_pathtopo_features,
    compute_pathtopo_index,
    plot_pathtopo_overview,
)

__all__ = [
    "__version__",
    "TISSUE_CLASSES",
    "STATE_NAMES",
    "PROGNOSTIC_12_NAMES",
    "PROGNOSTIC_12_DIRECTIONS",
    "PROGNOSTIC_12_THEMES",
    "PathwayContextMLP",
    "load_uni2h_features_h5",
    "classify_tissue_patches",
    "delineate_compartments",
    "compute_neighbor_context",
    "predict_pathway_ensemble",
    "aggregate_pathway_modules",
    "assign_pathway_states",
    "compute_pathtopo_features",
    "compute_pathtopo_index",
    "plot_pathtopo_overview",
]
