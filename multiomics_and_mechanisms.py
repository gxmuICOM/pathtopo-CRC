"""Step 05: Multi-omics biological interrogation and peri-island spatial transcriptomics analysis.

Implements the exact statistical helpers used in the TCGA multi-omics and Visium HD
/ ORION spatial mechanism analyses:
  - Rank-residualized partial Spearman correlations (`partial_spearman`)
  - Bulk transcriptomic signature, chromosome-arm CNA, and CMS association helpers
  - Cell-cycle peri-island zone delineation (`delineate_peri_island_zones`):
      II (Island interior), IE (Island edge), OB (Inter-island stroma/tissue),
      OP (Single-island periphery)
  - Geodesic distance from Cell-cycle islands through tissue (`geodesic_distance_from_islands`)
  - Slide-level Hedges' g effect sizes with DerSimonian–Laird cross-slide pooling
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import ndimage, stats
from statsmodels.stats.multitest import multipletests

SQ: np.ndarray = np.ones((3, 3), dtype=bool)


# ---------------------------------------------------------------------------
# Peri-island spatial zone delineation (Visium HD, ORION, and H&E WSI)
# ---------------------------------------------------------------------------
def geodesic_distance_from_islands(
    island_grid: np.ndarray,
    tissue_grid: np.ndarray,
    *,
    max_steps: int = 10,
) -> np.ndarray:
    """Compute tissue-constrained 8-connected geodesic distance (in grid patches) from Cell-cycle islands."""
    dist = np.where(island_grid, 0, -1)
    frontier = island_grid.copy()
    for step in range(1, max_steps + 1):
        nxt = ndimage.binary_dilation(frontier, SQ) & tissue_grid & (dist < 0)
        if not nxt.any():
            break
        dist[nxt] = step
        frontier |= nxt
    dist[(dist < 0) & tissue_grid] = max_steps + 1
    return dist


def delineate_peri_island_zones(
    rc: np.ndarray,
    tissue_labels: np.ndarray,
    compartment_code: np.ndarray,
    states: np.ndarray,
    *,
    reach_steps: int = 2,
) -> tuple[dict[str, np.ndarray], int]:
    """Partition tumour-region tiles into Cell-cycle island interior, edge, inter-island, and periphery.

    Definitions matching the manuscript (`R6.A07` peri-island biology):
      - Cell-cycle islands: 8-connected components of `region & non-BACK & state == 3`.
      - `II` (Island interior): TUM-classified island tiles with 0 non-island tumour-region neighbours in 3x3.
      - `IE` (Island edge): TUM-classified island tiles with >= 1 non-island tumour-region neighbour in 3x3.
      - `OB` (Inter-island): non-island tumour-region tissue tiles reachable within `reach_steps`
        geodesic steps (through tissue) from >= 2 distinct Cell-cycle islands.
      - `OP` (Periphery): non-island tumour-region tissue tiles reachable within `reach_steps`
        geodesic steps from exactly 1 Cell-cycle island.
    """
    shp = (int(rc[:, 0].max()) + 1, int(rc[:, 1].max()) + 1)
    r0, c0 = rc[:, 0], rc[:, 1]

    def _to_grid(mask: np.ndarray) -> np.ndarray:
        g = np.zeros(shp, dtype=bool)
        g[r0, c0] = mask
        return g

    tissue = tissue_labels != 2
    region = np.isin(compartment_code, [1, 2, 4])
    es = region & tissue & np.isin(states, [1, 3])
    isl = es & (states == 3)

    tis_g = _to_grid(tissue)
    isl_g = _to_grid(isl)
    comp_lab, n_islands = ndimage.label(isl_g, structure=SQ)

    non_isl_region = _to_grid(tissue & region & (~isl))
    nb_non_isl = ndimage.convolve(non_isl_region.astype(int), np.ones((3, 3), dtype=int), mode="constant")[r0, c0]

    reach_count = np.zeros(shp, dtype=int)
    slices = ndimage.find_objects(comp_lab)
    for k in range(1, n_islands + 1):
        sl = slices[k - 1]
        r_sl = slice(max(sl[0].start - reach_steps, 0), sl[0].stop + reach_steps)
        c_sl = slice(max(sl[1].start - reach_steps, 0), sl[1].stop + reach_steps)
        seed_sub = comp_lab[r_sl, c_sl] == k
        tis_sub = tis_g[r_sl, c_sl]
        dil = seed_sub.copy()
        for _ in range(reach_steps):
            dil = ndimage.binary_dilation(dil, SQ) & tis_sub
        reach_count[r_sl, c_sl] += (dil & (~seed_sub)).astype(int)

    reach_patch = reach_count[r0, c0]
    is_tum = tissue_labels == 9
    outside_isl = tissue & region & (~isl)

    zones = {
        "II": isl & is_tum & (nb_non_isl == 0),
        "IE": isl & is_tum & (nb_non_isl > 0),
        "OB": outside_isl & (reach_patch >= 2),
        "OP": outside_isl & (reach_patch == 1),
    }
    return zones, int(n_islands)


def assign_peri_island_zone_labels(zones: Mapping[str, np.ndarray], n_patches: int) -> np.ndarray:
    """Convert boolean zone masks into a compact string label array per tile."""
    labels = np.full(n_patches, "Other", dtype=object)
    for code, name in (("OP", "Periphery"), ("OB", "Inter-island"), ("IE", "Island_edge"), ("II", "Island_interior")):
        if code in zones:
            labels[zones[code]] = name
    return labels


# ---------------------------------------------------------------------------
# Slide-level Hedges' g & cross-slide DerSimonian–Laird pooling
# ---------------------------------------------------------------------------
def hedges_g(group_a: np.ndarray, group_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bias-corrected Hedges' g and sampling variance comparing `group_a` minus `group_b` (columns = features)."""
    a = np.asarray(group_a, dtype=float)
    b = np.asarray(group_b, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
        b = b[:, None]
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        nan_vec = np.full(a.shape[1], np.nan)
        return nan_vec, nan_vec
    pooled_sd = np.sqrt(((na - 1) * a.var(axis=0, ddof=1) + (nb - 1) * b.var(axis=0, ddof=1)) / (na + nb - 2))
    correction = 1.0 - 3.0 / (4.0 * (na + nb) - 9.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = (a.mean(axis=0) - b.mean(axis=0)) / pooled_sd * correction
        var = (na + nb) / (na * nb) + (g ** 2) / (2.0 * (na + nb))
    return g, var


def pool_slide_hedges_g(slide_df: pd.DataFrame, group_col: str = "feature", min_slides: int = 5) -> pd.DataFrame:
    """Pool per-slide Hedges' g (`g`, `var`) across sections using DerSimonian–Laird random effects."""
    rows = []
    for feat, grp in slide_df.groupby(group_col, sort=False):
        g = grp["g"].to_numpy(dtype=float)
        v = grp["var"].to_numpy(dtype=float)
        ok = np.isfinite(g) & np.isfinite(v) & (v > 0)
        g, v = g[ok], v[ok]
        if len(g) < min_slides:
            continue
        w = 1.0 / v
        mu_fe = float((w * g).sum() / w.sum())
        q_stat = float((w * (g - mu_fe) ** 2).sum())
        k = len(g)
        denom = float(w.sum() - (w ** 2).sum() / w.sum())
        tau2 = max(0.0, (q_stat - (k - 1)) / denom) if (k > 1 and denom > 0) else 0.0
        w_re = 1.0 / (v + tau2)
        mu = float((w_re * g).sum() / w_re.sum())
        se = float(np.sqrt(1.0 / w_re.sum()))
        p = float(2.0 * stats.norm.sf(abs(mu / se)))
        i2 = max(0.0, (q_stat - (k - 1)) / q_stat) if (k > 1 and q_stat > 0) else 0.0
        rows.append({
            group_col: feat,
            "k": k,
            "g": mu,
            "ci_low": mu - 1.96 * se,
            "ci_high": mu + 1.96 * se,
            "se": se,
            "p": p,
            "I2": i2,
            "same_dir": int((np.sign(g) == np.sign(mu)).sum()),
        })
    res = pd.DataFrame(rows)
    if len(res):
        res["q_bh"] = multipletests(res["p"], method="fdr_bh")[1]
    return res


# ---------------------------------------------------------------------------
# Bulk multi-omics association helpers (partial Spearman, CNA, CMS/mutations)
# ---------------------------------------------------------------------------
def _rank_residualize(y: np.ndarray, cov: np.ndarray | None) -> np.ndarray:
    r = stats.rankdata(y, axis=0)
    r = r - r.mean(axis=0, keepdims=True)
    if cov is None or cov.shape[1] == 0:
        return r
    rc = stats.rankdata(cov, axis=0)
    rc = rc - rc.mean(axis=0, keepdims=True)
    beta, *_ = np.linalg.lstsq(rc, r, rcond=None)
    return r - rc @ beta


def partial_spearman(
    x: np.ndarray | pd.Series,
    y_matrix: np.ndarray | pd.DataFrame,
    covariates: np.ndarray | pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Rank-residualized partial Spearman correlation between 1D `x` and columns of `y_matrix`."""
    xv = np.asarray(x, dtype=float).reshape(-1, 1)
    if isinstance(y_matrix, pd.DataFrame):
        col_names = list(y_matrix.columns)
        yv = y_matrix.to_numpy(dtype=float)
    else:
        yv = np.asarray(y_matrix, dtype=float)
        if yv.ndim == 1:
            yv = yv[:, None]
        col_names = [f"feature_{i}" for i in range(yv.shape[1])]
    cv = None if covariates is None else np.asarray(covariates, dtype=float)
    if cv is not None and cv.ndim == 1:
        cv = cv[:, None]

    n_cov = 0 if cv is None else cv.shape[1]
    rows = []
    for j, name in enumerate(col_names):
        valid = np.isfinite(xv[:, 0]) & np.isfinite(yv[:, j])
        if cv is not None:
            valid &= np.isfinite(cv).all(axis=1)
        n = int(valid.sum())
        df_deg = n - 2 - n_cov
        if df_deg < 3:
            rows.append({"feature": name, "n": n, "r": np.nan, "p": np.nan})
            continue
        rx = _rank_residualize(xv[valid], None if cv is None else cv[valid])[:, 0]
        ry = _rank_residualize(yv[valid, j : j + 1], None if cv is None else cv[valid])[:, 0]
        denom = float(np.sqrt((rx ** 2).sum() * (ry ** 2).sum()))
        r = float((rx * ry).sum() / denom) if denom > 0 else np.nan
        if np.isfinite(r):
            r_clip = float(np.clip(r, -1.0 + 1e-12, 1.0 - 1e-12))
            t_stat = r_clip * np.sqrt(df_deg / max(1.0 - r_clip ** 2, 1e-12))
            p = float(2.0 * stats.t.sf(abs(t_stat), df_deg))
        else:
            p = np.nan
        rows.append({"feature": name, "n": n, "r": r, "p": p})

    res = pd.DataFrame(rows)
    ok = res["p"].notna()
    res["q_bh"] = np.nan
    if ok.any():
        res.loc[ok, "q_bh"] = multipletests(res.loc[ok, "p"], method="fdr_bh")[1]
    return res


def two_group_mannwhitney(values: pd.Series, mask_pos: pd.Series) -> dict[str, float]:
    """Two-sided Mann–Whitney U summary with standardized median shift and rank-biserial AUC."""
    valid = values.notna() & mask_pos.notna()
    v = values[valid].to_numpy(dtype=float)
    m = mask_pos[valid].to_numpy(dtype=bool)
    a, b = v[m], v[~m]
    if len(a) < 3 or len(b) < 3:
        return {"n_pos": len(a), "n_neg": len(b), "median_diff_sd": np.nan, "auc": np.nan, "p": np.nan}
    u_stat, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")
    sd = float(np.std(v, ddof=1))
    return {
        "n_pos": int(len(a)),
        "n_neg": int(len(b)),
        "median_diff_sd": float((np.median(a) - np.median(b)) / sd) if sd > 0 else np.nan,
        "auc": float(u_stat / (len(a) * len(b))),
        "p": float(p_val),
    }


def score_gene_sets_zmean(
    counts_or_log_expr: np.ndarray,
    gene_names: Sequence[str],
    gene_sets: Mapping[str, Sequence[str]],
    *,
    min_genes: int = 10,
    normalize_cp10k: bool = True,
) -> pd.DataFrame:
    """Score gene sets per tile/spot as mean z-standardized log1p(CP10k) expression."""
    mat = np.asarray(counts_or_log_expr, dtype=np.float64)
    if normalize_cp10k:
        totals = np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        mat = np.log1p(mat / totals * 1e4)
    sd = np.maximum(mat.std(axis=0), 1e-6)
    z = (mat - mat.mean(axis=0)) / sd

    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    out: dict[str, np.ndarray] = {}
    for set_name, genes in gene_sets.items():
        idx = [gene_to_idx[g] for g in genes if g in gene_to_idx]
        if len(idx) >= min_genes:
            out[set_name] = z[:, idx].mean(axis=1)
    return pd.DataFrame(out)
