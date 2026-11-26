"""Step 02: Spatial pathway-activity inference and 4-state pathway assignment.

Implements the CLS + 8-neighbour residual MLP architecture trained on ordinary
Visium (50 sections) and fine-tuned on Visium HD (9 sections, 3-seed ensemble),
the 7-module aggregation defined in `reference/modules.json`, and per-slide
z-standardized nearest-centroid assignment to the four canonical pathway states:
  - State 3: Cell-cycle
  - State 1: Metabolic-stress
  - State 2: Inflammatory-EMT
  - State 0: Low-activity
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

STATE_NAMES: dict[int, str] = {
    3: "Cell-cycle",
    1: "Metabolic-stress",
    2: "Inflammatory-EMT",
    0: "Low-activity",
}
STATE_DISPLAY_ORDER: tuple[int, ...] = (3, 1, 2, 0)

NEIGHBOR_OFFSETS_8: np.ndarray = np.array(
    [[-1, -1], [0, -1], [1, -1], [-1, 0], [1, 0], [-1, 1], [0, 1], [1, 1]],
    dtype=np.float64,
)


def _residual_context_branch(in_dim: int = 1536, hidden_dim: int = 128, out_dim: int = 50) -> nn.Sequential:
    branch = nn.Sequential(
        nn.LayerNorm(in_dim),
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(hidden_dim, out_dim),
    )
    nn.init.zeros_(branch[-1].weight)
    nn.init.zeros_(branch[-1].bias)
    return branch


class PathwayContextMLP(nn.Module):
    """CLS + zero-initialized 8-neighbour context residual MLP for 50 MSigDB Hallmark pathways."""

    def __init__(self, in_dim: int = 1536, hidden_dim: int = 256, ctx_dim: int = 128, n_pathways: int = 50):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, n_pathways),
        )
        self.context = _residual_context_branch(in_dim, ctx_dim, n_pathways)

    def forward(
        self,
        x: torch.Tensor,
        context_mean: torch.Tensor,
        has_context: torch.Tensor,
    ) -> torch.Tensor:
        base_out = self.net(x)
        return base_out + self.context(context_mean) * has_context[:, None]


def compute_neighbor_context(
    features: np.ndarray,
    coords_um: np.ndarray,
    *,
    spacing_um: float = 112.0,
    tolerance_um: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the masked mean of UNI2-h embeddings across the 8 immediate grid neighbours.

    Missing boundary neighbours are never zero-imputed into the denominator;
    patches with zero present neighbours receive `neighbor_count == 0` so the
    residual context branch is cleanly masked off.
    """
    offsets = NEIGHBOR_OFFSETS_8 * spacing_um
    tree = cKDTree(coords_um)
    query_pts = (coords_um[:, None, :] + offsets[None, :, :]).reshape(-1, 2)
    dist, idx = tree.query(query_pts, distance_upper_bound=tolerance_um)
    idx = idx.reshape(-1, 8)
    valid = np.isfinite(dist.reshape(-1, 8))
    count = valid.sum(axis=1)

    ctx = np.zeros_like(features, dtype=np.float32)
    for j in range(8):
        ok = valid[:, j]
        if ok.any():
            ctx[ok] += features[idx[ok, j]]
    ctx /= np.maximum(count, 1)[:, None]
    neighbor_idx = np.where(valid, idx, -1)
    return ctx, count.astype(np.uint8), neighbor_idx


def predict_pathway_ensemble(
    features: np.ndarray,
    coords_um: np.ndarray,
    checkpoint_paths: Sequence[str | Path],
    *,
    batch_size: int = 4096,
    device: str = "cpu",
    spacing_um: float = 112.0,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Infer 50 MSigDB Hallmark UCell2500 pathway scores using the 3-seed PathTopo ensemble.

    Returns
    -------
    pathway_scores : np.ndarray (N, 50), float32
        Ensemble-averaged predicted Hallmark pathway activity scores.
    pathway_names : list[str]
        Ordered list of the 50 MSigDB Hallmark pathway names.
    neighbor_count : np.ndarray (N,), uint8
        Number of valid 8-connected neighbours found for each patch.
    """
    if not checkpoint_paths:
        raise ValueError("At least one pathway checkpoint path must be provided.")

    use_device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    ctx, neighbor_count, _ = compute_neighbor_context(features, coords_um, spacing_um=spacing_um)
    has_ctx = (neighbor_count > 0).astype(np.float32)

    total = np.zeros((len(features), 50), dtype=np.float64)
    pathway_names: list[str] | None = None

    for ckpt_path in checkpoint_paths:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        names = list(ckpt["pathways"])
        if pathway_names is None:
            pathway_names = names
        elif names != pathway_names:
            raise ValueError(f"Pathway order mismatch across checkpoints: {ckpt_path}")

        y_mean = ckpt["y_mean"].detach().cpu().numpy().astype(np.float64)
        y_std = ckpt["y_std"].detach().cpu().numpy().astype(np.float64)

        model = PathwayContextMLP(n_pathways=len(names)).to(use_device).eval()
        model.load_state_dict(ckpt["state"], strict=True)

        preds = []
        with torch.inference_mode():
            for start in range(0, len(features), batch_size):
                end = min(start + batch_size, len(features))
                xb = torch.from_numpy(features[start:end]).to(use_device)
                cb = torch.from_numpy(ctx[start:end]).to(use_device)
                mb = torch.from_numpy(has_ctx[start:end]).to(use_device)
                out = model(xb, cb, mb).cpu().numpy().astype(np.float64)
                preds.append(out * y_std + y_mean)
        total += np.concatenate(preds, axis=0)

    ensemble_scores = (total / len(checkpoint_paths)).astype(np.float32)
    return ensemble_scores, pathway_names or [], neighbor_count


def aggregate_pathway_modules(
    pathway_scores: np.ndarray,
    pathway_names: Sequence[str],
    modules_cfg: dict | str | Path,
) -> tuple[np.ndarray, list[str]]:
    """Aggregate 50 Hallmark pathway scores into the 7 canonical modules (M1–M7).

    Applies the fixed Visium HD reference standardization (`pathway_mean`, `pathway_sd`)
    from `modules.json`, then averages member pathways within each module.
    """
    if isinstance(modules_cfg, (str, Path)):
        modules_cfg = json.loads(Path(modules_cfg).read_text(encoding="utf-8"))

    name_to_idx = {name: i for i, name in enumerate(pathway_names)}
    mu = np.array([modules_cfg["pathway_mean"][n] for n in pathway_names], dtype=np.float64)
    sd = np.array([modules_cfg["pathway_sd"][n] for n in pathway_names], dtype=np.float64)
    z_scores = (pathway_scores.astype(np.float64) - mu) / sd

    dim_names = list(modules_cfg["dimensions"].keys())
    module_matrix = np.stack(
        [z_scores[:, [name_to_idx[m] for m in members]].mean(axis=1) for members in modules_cfg["dimensions"].values()],
        axis=1,
    )
    return module_matrix, dim_names


def assign_pathway_states(
    module_matrix: np.ndarray,
    centers_cfg: dict | str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign each patch to one of the four canonical pathway states via per-slide z-scoring.

    Per-slide standardization removes global staining/scanner offsets while preserving
    within-tumour spatial contrast across the 7 modules prior to nearest-centroid matching.
    """
    if isinstance(centers_cfg, (str, Path)):
        centers_cfg = json.loads(Path(centers_cfg).read_text(encoding="utf-8"))

    centers = np.asarray(centers_cfg["centers"], dtype=np.float64)
    mu = module_matrix.mean(axis=0)
    sd = module_matrix.std(axis=0)
    if np.any(sd <= 0):
        raise ValueError("Zero variance detected in one or more pathway modules on this slide.")
    z_slide = (module_matrix - mu) / sd
    sq_dist = ((z_slide[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
    states = sq_dist.argmin(axis=1).astype(np.uint8)
    return states, z_slide


def fit_nested_lopo_model(
    x_train: np.ndarray,
    ctx_train: np.ndarray,
    has_ctx_train: np.ndarray,
    y_train_std: np.ndarray,
    group_ids: np.ndarray,
    base_state_dict: dict[str, torch.Tensor],
    *,
    epochs: int,
    seed: int = 17,
    lr: float = 5e-5,
    weight_decay: float = 1e-3,
    batch_size: int = 512,
    device: str = "cuda",
) -> PathwayContextMLP:
    """Fine-tune the CLS + 8-neighbour model from ordinary-Visium base weights with group-balanced sampling.

    Matches the exact training protocol used in the nested leave-one-patient-out
    Visium HD evaluation and final 3-seed deployment refit.
    """
    use_device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    torch.manual_seed(seed + 100)
    np.random.seed(seed + 100)

    model = PathwayContextMLP(n_pathways=y_train_std.shape[1]).to(use_device)
    missing, unexpected = model.load_state_dict(base_state_dict, strict=False)
    if unexpected or not all(k.startswith("context.") for k in missing):
        raise ValueError(f"Unexpected base checkpoint keys: missing={missing}, unexpected={unexpected}")

    # Deterministic zero-initialized residual context branch
    torch.manual_seed(seed + 100)
    for mod in model.context.modules():
        if isinstance(mod, (nn.Linear, nn.LayerNorm)):
            mod.reset_parameters()
    nn.init.zeros_(model.context[-1].weight)
    nn.init.zeros_(model.context[-1].bias)

    xt = torch.from_numpy(x_train.astype(np.float32)).to(use_device)
    ct = torch.from_numpy(ctx_train.astype(np.float32)).to(use_device)
    mt = torch.from_numpy(has_ctx_train.astype(np.float32)).to(use_device)
    yt = torch.from_numpy(y_train_std.astype(np.float32)).to(use_device)

    _, inv, counts = np.unique(group_ids, return_inverse=True, return_counts=True)
    weights = torch.from_numpy((1.0 / counts[inv]).astype(np.float64))
    gen = torch.Generator().manual_seed(seed + 100)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    for _ in range(epochs):
        model.train()
        draw = torch.multinomial(weights, len(weights), replacement=True, generator=gen)
        for batch_idx in draw.split(batch_size):
            b = batch_idx.to(use_device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xt[b], ct[b], mt[b])
            loss = (pred - yt[b]).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss encountered during fine-tuning.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

    return model.eval()
