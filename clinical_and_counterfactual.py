"""Step 04: Multicentre clinical/survival statistics and whole-slide counterfactual spatial editing.

Implements:
  - Two-stage DerSimonian–Laird random-effects meta-analysis (`dersimonian_laird`)
  - Cohort-standardized TNM progression logistic models and two-step Cox survival screening
  - Dual abundance computation (tumour-bed fraction and domain-restricted fraction) and
    abundance-adjusted Cox models
  - Stratified log-rank test, fixed-LP bootstrap delta C-index, and single-cohort
    L1-penalized Cox locked-weight external transfer
  - All seven whole-slide counterfactual spatial-state editing operators used in the
    manuscript (fragment, defrag, shrink, expand, drop_islets, seed_gap, shuffle)
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import chi2, norm, spearmanr

try:
    from .pathtopo_feature_engine import (
        PROGNOSTIC_12_ORDER,
        PROGNOSTIC_12_STATE,
        compute_pathtopo_features,
    )
except ImportError:
    from pathtopo_feature_engine import (
        PROGNOSTIC_12_ORDER,
        PROGNOSTIC_12_STATE,
        compute_pathtopo_features,
    )

K8_BOOL: np.ndarray = np.ones((3, 3), dtype=bool)
N4_BOOL: np.ndarray = ndimage.generate_binary_structure(2, 1)

# Canonical seven counterfactual perturbations evaluated across n = 1,171 slides
CANONICAL_COUNTERFACTUALS: tuple[tuple[str, str, int | str, float, int], ...] = (
    ("fragment_infl_emt_20pct", "fragment", 2, 0.20, 0),
    ("merge_infl_emt_le5", "defrag", 2, 5.0, 0),
    ("shrink_cell_cycle_25pct", "shrink", 3, 0.25, 0),
    ("expand_cell_cycle_50pct", "expand", 3, 0.50, 0),
    ("remove_cc_islets_2_5", "drop_islets", 3, 5.0, 0),
    ("fill_gaps_between_cc_islands", "seed_gap", 3, 999.0, 0),
    ("shuffle_within_4x4", "shuffle", "all", 4.0, 0),
)


# ---------------------------------------------------------------------------
# Meta-analysis & survival modeling
# ---------------------------------------------------------------------------
def dersimonian_laird(effects: Sequence[float], std_errors: Sequence[float]) -> dict[str, float]:
    """DerSimonian–Laird random-effects meta-analysis on log-effects and standard errors."""
    b = np.asarray(effects, dtype=float)
    se = np.asarray(std_errors, dtype=float)
    valid = np.isfinite(b) & np.isfinite(se) & (se > 0)
    b, se = b[valid], se[valid]
    k = len(b)
    if k == 0:
        return {"b": np.nan, "se": np.nan, "p": np.nan, "I2": np.nan, "tau2": np.nan, "k": 0}

    w = 1.0 / (se ** 2)
    b_fe = float((w * b).sum() / w.sum())
    q_stat = float((w * (b - b_fe) ** 2).sum())
    denom = float(w.sum() - (w ** 2).sum() / w.sum())
    tau2 = max(0.0, (q_stat - (k - 1)) / denom) if (k > 1 and denom > 0) else 0.0
    w_re = 1.0 / (se ** 2 + tau2)
    b_re = float((w_re * b).sum() / w_re.sum())
    se_re = float(np.sqrt(1.0 / w_re.sum()))
    p_val = float(2.0 * norm.sf(abs(b_re / se_re))) if se_re > 0 else np.nan
    i2 = max(0.0, (q_stat - (k - 1)) / q_stat) if (k > 1 and q_stat > 0) else 0.0
    return {"b": b_re, "se": se_re, "p": p_val, "I2": i2, "tau2": tau2, "k": k}


def _zscore(series: pd.Series) -> pd.Series:
    sd = float(series.std(ddof=1))
    return (series - float(series.mean())) / sd if (np.isfinite(sd) and sd > 0) else pd.Series(np.nan, index=series.index)


def multicentre_feature_association(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    endpoint: str,
    *,
    cohort_col: str = "cohort",
    time_col: str = "os_months",
    event_col: str = "os_event",
    covariate_cols: Sequence[str] = ("t34", "n_pos", "m1", "age10", "male"),
    endpoint_type: str = "binary",
    min_per_group: int = 5,
    min_events: int | None = None,
    min_cohort_n: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run two-stage within-cohort estimation and DerSimonian–Laird pooling across cohorts.

    Parameters
    ----------
    endpoint_type : {'binary', 'os_univariable', 'os_adjusted'}
        - `'binary'`: univariable logistic regression per cohort (`min_per_group` cases and controls)
        - `'os_univariable'`: univariable Cox PH per cohort (default `min_events=5`)
        - `'os_adjusted'`: multivariable Cox PH adjusting for `covariate_cols` (default `min_events=10`)
    """
    import statsmodels.api as sm
    from lifelines import CoxPHFitter
    from statsmodels.stats.multitest import multipletests

    if min_events is None:
        min_events = 10 if endpoint_type == "os_adjusted" else 5

    meta_rows = []
    unit_rows = []
    for feat in feature_cols:
        sub = df[df[feat].notna()].copy()
        if endpoint_type == "binary":
            sub = sub[sub[endpoint].notna()]
        else:
            sub = sub[sub[time_col].notna() & sub[event_col].notna()]
            if endpoint_type == "os_adjusted":
                sub = sub.dropna(subset=list(covariate_cols))

        per_cohort = []
        for cohort_name, grp in sub.groupby(cohort_col, sort=False):
            if len(grp) < min_cohort_n:
                continue
            grp = grp.copy()
            grp["_x"] = _zscore(grp[feat].astype(float))
            if grp["_x"].isna().any():
                continue
            try:
                if endpoint_type == "binary":
                    y = grp[endpoint].astype(float)
                    if int(y.sum()) < min_per_group or int((1.0 - y).sum()) < min_per_group:
                        continue
                    fit = sm.Logit(y, sm.add_constant(grp[["_x"]])).fit(disp=False, maxiter=100)
                    b, se, p = float(fit.params["_x"]), float(fit.bse["_x"]), float(fit.pvalues["_x"])
                    n_ev = int(y.sum())
                else:
                    n_ev = int(grp[event_col].sum())
                    if n_ev < min_events:
                        continue
                    cols = ["_x"]
                    if endpoint_type == "os_adjusted":
                        cols += [c for c in covariate_cols if grp[c].nunique(dropna=True) > 1]
                    summary = CoxPHFitter().fit(grp[[time_col, event_col] + cols], time_col, event_col).summary.loc["_x"]
                    b, se, p = float(summary["coef"]), float(summary["se(coef)"]), float(summary["p"])
            except Exception:
                continue

            if np.isfinite(se) and 0.0 < se < 10.0:
                rec = {
                    "endpoint": endpoint,
                    "feature": feat,
                    "cohort": str(cohort_name),
                    "n": int(len(grp)),
                    "events": n_ev,
                    "b": b,
                    "se": se,
                    "p": p,
                }
                per_cohort.append(rec)
                unit_rows.append(rec)

        row = {
            "endpoint": endpoint,
            "feature": feat,
            "k": len(per_cohort),
            "n": sum(r["n"] for r in per_cohort),
            "events": sum(r["events"] for r in per_cohort),
            "b": np.nan,
            "se": np.nan,
            "p": np.nan,
            "I2": np.nan,
            "same_dir": 0,
            "cohorts": ",".join(r["cohort"] for r in per_cohort),
        }
        if len(per_cohort) >= 2:
            pooled = dersimonian_laird([r["b"] for r in per_cohort], [r["se"] for r in per_cohort])
            row.update({k: pooled[k] for k in ("b", "se", "p", "I2")})
            row["same_dir"] = int(sum(np.sign(r["b"]) == np.sign(pooled["b"]) for r in per_cohort))
        meta_rows.append(row)

    meta_df = pd.DataFrame(meta_rows)
    meta_df["q_bh"] = np.nan
    valid_p = meta_df["p"].notna()
    if valid_p.any():
        meta_df.loc[valid_p, "q_bh"] = multipletests(meta_df.loc[valid_p, "p"], method="fdr_bh")[1]
    meta_df["effect"] = np.exp(meta_df["b"])
    meta_df["ci_low"] = np.exp(meta_df["b"] - 1.96 * meta_df["se"])
    meta_df["ci_high"] = np.exp(meta_df["b"] + 1.96 * meta_df["se"])
    return meta_df, pd.DataFrame(unit_rows)


def compute_slide_state_abundances(
    tissue_labels: np.ndarray,
    states: np.ndarray,
    compartment_code: np.ndarray,
) -> dict[str, float]:
    """Compute dual state-abundance denominators for a single slide (tumour-bed vs indicator domain).

    Matches the manuscript's dual abundance definitions:
      - `bed_state{k}`: fraction of state `k` across the entire tumour bed (`code in {1,2,3,4}` & non-BACK)
      - `dom_state{k}`: fraction of state `k` within its own domain
        (states 1 & 3 in epithelial domain `es`; state 2 in stromal domain `ss`)
    """
    tis = tissue_labels != 2
    reg = np.isin(compartment_code, [1, 2, 4])
    bed = np.isin(compartment_code, [1, 2, 3, 4]) & tis
    es = reg & tis & np.isin(states, [1, 3])
    ss = bed & np.isin(states, [0, 2])

    out: dict[str, float] = {"n_region": float(reg.sum()), "n_tumour_bed": float(bed.sum())}
    for k, dom in ((3, es), (1, es), (2, ss)):
        out[f"bed_state{k}"] = float((bed & (states == k)).sum() / bed.sum()) if bed.sum() else np.nan
        out[f"dom_state{k}"] = float((dom & (states == k)).sum() / dom.sum()) if dom.sum() else np.nan
    return out


def abundance_adjusted_os_meta(
    df: pd.DataFrame,
    *,
    feature_state_map: Mapping[str, int] = PROGNOSTIC_12_STATE,
    abundance_prefix: str = "bed_state",
    cohort_col: str = "cohort",
    time_col: str = "os_months",
    event_col: str = "os_event",
    min_events: int = 10,
) -> pd.DataFrame:
    """Test each spatial indicator in Cox OS ~ indicator + corresponding state abundance (both z-scored)."""
    from lifelines import CoxPHFitter
    from statsmodels.stats.multitest import multipletests

    rows = []
    for feat, state_id in feature_state_map.items():
        abund_col = f"{abundance_prefix}{state_id}"
        per_cohort = []
        for cohort_name, grp in df.groupby(cohort_col, sort=False):
            sub = grp.dropna(subset=[feat, abund_col, time_col, event_col]).copy()
            if len(sub) < 20 or int(sub[event_col].sum()) < min_events:
                continue
            sub["_x"] = _zscore(sub[feat].astype(float))
            sub["_c"] = _zscore(sub[abund_col].astype(float))
            if sub["_x"].isna().any() or sub["_c"].isna().any():
                continue
            s_adj = CoxPHFitter().fit(sub[[time_col, event_col, "_x", "_c"]], time_col, event_col).summary
            s_uni = CoxPHFitter().fit(sub[[time_col, event_col, "_x"]], time_col, event_col).summary
            per_cohort.append({
                "cohort": str(cohort_name),
                "n": len(sub),
                "events": int(sub[event_col].sum()),
                "b": float(s_adj.loc["_x", "coef"]),
                "se": float(s_adj.loc["_x", "se(coef)"]),
                "b_uni": float(s_uni.loc["_x", "coef"]),
                "se_uni": float(s_uni.loc["_x", "se(coef)"]),
                "r_abund": float(spearmanr(sub["_x"], sub["_c"]).statistic),
            })
        if len(per_cohort) < 2:
            continue
        p_adj = dersimonian_laird([r["b"] for r in per_cohort], [r["se"] for r in per_cohort])
        p_uni = dersimonian_laird([r["b_uni"] for r in per_cohort], [r["se_uni"] for r in per_cohort])
        rows.append({
            "feature": feat,
            "state_id": state_id,
            "abundance_col": abund_col,
            "k": len(per_cohort),
            "n": sum(r["n"] for r in per_cohort),
            "events": sum(r["events"] for r in per_cohort),
            "median_spearman_r": float(np.median([r["r_abund"] for r in per_cohort])),
            "hr_unadjusted": float(np.exp(p_uni["b"])),
            "hr_adjusted": float(np.exp(p_adj["b"])),
            "ci_low": float(np.exp(p_adj["b"] - 1.96 * p_adj["se"])),
            "ci_high": float(np.exp(p_adj["b"] + 1.96 * p_adj["se"])),
            "p": p_adj["p"],
            "I2": p_adj["I2"],
            "effect_retained_ratio": float(p_adj["b"] / p_uni["b"]) if p_uni["b"] != 0 else np.nan,
        })
    res = pd.DataFrame(rows)
    if len(res):
        res["q_bh"] = multipletests(res["p"], method="fdr_bh")[1]
    return res


def stratified_logrank_p(
    df: pd.DataFrame,
    group_col: str,
    *,
    strata_col: str = "cohort",
    time_col: str = "os_months",
    event_col: str = "os_event",
) -> float:
    """Two-sided Mantel–Haenszel log-rank P value stratified across cohorts."""
    obs = exp = var = 0.0
    for _, sub in df.groupby(strata_col, sort=False):
        times = sub[time_col].to_numpy(dtype=float)
        events = sub[event_col].to_numpy(dtype=int)
        grp = sub[group_col].to_numpy(dtype=int)
        for t_ev in np.sort(np.unique(times[events == 1])):
            at_risk = times >= t_ev
            n = int(at_risk.sum())
            if n < 2:
                continue
            n1 = int((at_risk & (grp == 1)).sum())
            d = int(((times == t_ev) & (events == 1)).sum())
            d1 = int(((times == t_ev) & (events == 1) & (grp == 1)).sum())
            obs += d1
            exp += d * n1 / n
            var += d * (n1 / n) * (1.0 - n1 / n) * (n - d) / (n - 1.0)
    return float(chi2.sf(((obs - exp) ** 2) / var, 1)) if var > 0 else np.nan


def evaluate_delta_c_index(
    df: pd.DataFrame,
    clinical_cols: Sequence[str],
    index_col: str = "pathtopo_index",
    *,
    time_col: str = "os_months",
    event_col: str = "os_event",
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Compute incremental Harrell's C-index (clinical + PathTopo vs clinical) with fixed-LP bootstrap 95% CI."""
    from lifelines import CoxPHFitter
    from lifelines.utils import concordance_index

    sub = df.dropna(subset=list(clinical_cols) + [index_col, time_col, event_col]).reset_index(drop=True)
    cov = [c for c in clinical_cols if sub[c].nunique() > 1]
    t = sub[time_col].to_numpy(dtype=float)
    e = sub[event_col].to_numpy(dtype=int)

    m_clin = CoxPHFitter(penalizer=1e-4).fit(sub[[time_col, event_col] + cov], time_col, event_col)
    m_full = CoxPHFitter(penalizer=1e-4).fit(sub[[time_col, event_col] + cov + [index_col]], time_col, event_col)
    lp_clin = sub[cov].to_numpy(dtype=float) @ m_clin.params_[cov].to_numpy(dtype=float)
    lp_full = sub[cov + [index_col]].to_numpy(dtype=float) @ m_full.params_[cov + [index_col]].to_numpy(dtype=float)

    c_clin = float(concordance_index(t, -lp_clin, e))
    c_full = float(concordance_index(t, -lp_full, e))

    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(t), len(t))
        if e[idx].sum() < 2:
            continue
        deltas.append(concordance_index(t[idx], -lp_full[idx], e[idx]) - concordance_index(t[idx], -lp_clin[idx], e[idx]))
    lo, hi = np.percentile(deltas, [2.5, 97.5]) if deltas else (np.nan, np.nan)
    return {
        "n": int(len(sub)),
        "deaths": int(e.sum()),
        "C_clinical": c_clin,
        "C_full": c_full,
        "delta_C": c_full - c_clin,
        "delta_C_lo": float(lo),
        "delta_C_hi": float(hi),
    }


def fit_locked_l1_cox_transfer(
    df: pd.DataFrame,
    train_cohort: str,
    *,
    feature_cols: Sequence[str] = PROGNOSTIC_12_ORDER,
    clinical_cols: Sequence[str] = ("t34", "n_pos", "m1", "age10", "male"),
    cohort_col: str = "cohort",
    time_col: str = "os_months",
    event_col: str = "os_event",
    penalizer_grid: Sequence[float] | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.Series]:
    """Fit a single-cohort 5-fold CV L1-penalized Cox model and apply locked weights externally."""
    from lifelines import CoxPHFitter
    from lifelines.utils import concordance_index

    grid = np.logspace(-3, -0.5, 11) if penalizer_grid is None else np.asarray(penalizer_grid, dtype=float)
    work = df.dropna(subset=list(clinical_cols) + [time_col, event_col]).copy()
    for col in feature_cols:
        work[col] = work.groupby(cohort_col)[col].transform(_zscore).fillna(0.0)

    tr = work[work[cohort_col] == train_cohort].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    folds = np.arange(len(tr)) % 5
    cv_scores = []
    for alpha in grid:
        fold_c = []
        for k in range(5):
            m = CoxPHFitter(penalizer=float(alpha), l1_ratio=1.0).fit(
                tr.loc[folds != k, [time_col, event_col] + list(feature_cols) + list(clinical_cols)],
                time_col,
                event_col,
            )
            beta = m.params_.where(m.params_.abs() > 1e-4, 0.0)
            te = tr.loc[folds == k]
            lp = te[list(feature_cols) + list(clinical_cols)].to_numpy() @ beta[list(feature_cols) + list(clinical_cols)].to_numpy()
            fold_c.append(concordance_index(te[time_col], -lp, te[event_col]))
        cv_scores.append(float(np.mean(fold_c)))

    best_alpha = float(grid[int(np.argmax(cv_scores))])
    full_model = CoxPHFitter(penalizer=best_alpha, l1_ratio=1.0).fit(
        tr[[time_col, event_col] + list(feature_cols) + list(clinical_cols)], time_col, event_col
    )
    clin_model = CoxPHFitter().fit(tr[[time_col, event_col] + list(clinical_cols)], time_col, event_col)
    beta_full = full_model.params_.where(full_model.params_.abs() > 1e-4, 0.0)
    beta_clin = clin_model.params_

    rows = []
    for cohort_name, te in work.groupby(cohort_col, sort=False):
        t = te[time_col].to_numpy(dtype=float)
        e = te[event_col].to_numpy(dtype=int)
        lp_full = te[list(feature_cols) + list(clinical_cols)].to_numpy() @ beta_full[list(feature_cols) + list(clinical_cols)].to_numpy()
        lp_clin = te[list(clinical_cols)].to_numpy() @ beta_clin[list(clinical_cols)].to_numpy()
        sp_score = te[list(feature_cols)].to_numpy() @ beta_full[list(feature_cols)].to_numpy()

        c_clin = float(concordance_index(t, -lp_clin, e))
        c_full = float(concordance_index(t, -lp_full, e))
        rng = np.random.default_rng(seed)
        deltas = [
            concordance_index(t[i], -lp_full[i], e[i]) - concordance_index(t[i], -lp_clin[i], e[i])
            for i in (rng.integers(0, len(t), len(t)) for _ in range(n_boot))
            if e[i].sum() >= 2
        ]
        rec: dict[str, object] = {
            "train_cohort": train_cohort,
            "eval_cohort": str(cohort_name),
            "role": "train" if str(cohort_name) == train_cohort else "external_validation",
            "n": int(len(te)),
            "deaths": int(e.sum()),
            "alpha": best_alpha,
            "C_clinical": c_clin,
            "C_full": c_full,
            "delta_C": c_full - c_clin,
            "delta_C_lo": float(np.percentile(deltas, 2.5)) if deltas else np.nan,
            "delta_C_hi": float(np.percentile(deltas, 97.5)) if deltas else np.nan,
            "hr_spatial_adj": np.nan,
            "b_spatial_adj": np.nan,
            "se_spatial_adj": np.nan,
        }
        if np.std(sp_score) > 1e-12 and int(e.sum()) >= 10:
            g = te.assign(_sp=(sp_score - np.mean(sp_score)) / np.std(sp_score))
            cols = ["_sp"] + [c for c in clinical_cols if g[c].nunique() > 1]
            s = CoxPHFitter().fit(g[[time_col, event_col] + cols], time_col, event_col).summary.loc["_sp"]
            rec["b_spatial_adj"] = float(s["coef"])
            rec["se_spatial_adj"] = float(s["se(coef)"])
            rec["hr_spatial_adj"] = float(np.exp(s["coef"]))
        rows.append(rec)
    return pd.DataFrame(rows), beta_full[list(feature_cols) + list(clinical_cols)]


# ---------------------------------------------------------------------------
# Whole-slide counterfactual spatial-state editing engine
# ---------------------------------------------------------------------------
def _state_grid(rc: np.ndarray, st: np.ndarray) -> np.ndarray:
    grid = np.full((int(rc[:, 0].max()) + 1, int(rc[:, 1].max()) + 1), -1, dtype=int)
    grid[rc[:, 0], rc[:, 1]] = st
    return grid


def _majority_other(grid: np.ndarray, r: int, c: int, target_state: int) -> int:
    window = grid[max(r - 1, 0) : r + 2, max(c - 1, 0) : c + 2].ravel()
    window = window[(window >= 0) & (window != target_state)]
    return int(np.bincount(window, minlength=4).argmax()) if len(window) else target_state


def cf_expand(rc: np.ndarray, states: np.ndarray, target_state: int, frac: float, seed: int = 0) -> np.ndarray:
    """Expand `target_state` into a random fraction `frac` of its 4-connected boundary neighbours."""
    st = states.astype(int).copy()
    grid = _state_grid(rc, st)
    halo = ndimage.binary_dilation(grid == target_state, structure=N4_BOOL)
    idx = np.where((st != target_state) & halo[rc[:, 0], rc[:, 1]])[0]
    pick = np.random.default_rng(seed).permutation(idx)[: int(round(frac * len(idx)))]
    st[pick] = target_state
    return st


def cf_shrink(rc: np.ndarray, states: np.ndarray, target_state: int, frac: float, seed: int = 0) -> np.ndarray:
    """Shrink `target_state` by replacing a random fraction `frac` of its border tiles with local majority state."""
    st = states.astype(int).copy()
    grid = _state_grid(rc, st)
    outside = ndimage.binary_dilation((grid >= 0) & (grid != target_state), structure=N4_BOOL)
    idx = np.where((st == target_state) & outside[rc[:, 0], rc[:, 1]])[0]
    pick = np.random.default_rng(seed).permutation(idx)[: int(round(frac * len(idx)))]
    for i in pick:
        st[i] = _majority_other(grid, int(rc[i, 0]), int(rc[i, 1]), target_state)
    return st


def cf_defrag(rc: np.ndarray, states: np.ndarray, target_state: int, max_island_size: int) -> np.ndarray:
    """Merge 8-connected islands of `target_state` with size <= `max_island_size` into surrounding majority state."""
    st = states.astype(int).copy()
    grid = _state_grid(rc, st)
    lab, _ = ndimage.label(grid == target_state, structure=K8_BOOL)
    sizes = np.bincount(lab.ravel())
    small = np.where((sizes <= max_island_size) & (np.arange(len(sizes)) > 0))[0]
    idx = np.where((st == target_state) & np.isin(lab[rc[:, 0], rc[:, 1]], small))[0]
    for i in idx:
        st[i] = _majority_other(grid, int(rc[i, 0]), int(rc[i, 1]), target_state)
    return st


def cf_fragment(rc: np.ndarray, states: np.ndarray, target_state: int, frac: float, seed: int = 0) -> np.ndarray:
    """Randomly flip `frac` of `target_state` tiles to other states sampled proportionally to slide composition."""
    st = states.astype(int).copy()
    rng = np.random.default_rng(seed)
    idx = np.where(st == target_state)[0]
    if len(idx) == 0:
        return st
    pick = rng.choice(idx, int(round(frac * len(idx))), replace=False)
    other = np.bincount(st[st != target_state], minlength=4).astype(float)
    other[target_state] = 0.0
    if other.sum() > 0:
        st[pick] = rng.choice(4, len(pick), p=other / other.sum())
    return st


def cf_drop_islets(rc: np.ndarray, states: np.ndarray, max_islet_size: int = 5, target_state: int = 3) -> np.ndarray:
    """Remove 8-connected islands of size 2..`max_islet_size` (preserving singletons) to increase spacing."""
    st = states.astype(int).copy()
    grid = _state_grid(rc, st)
    lab, _ = ndimage.label(grid == target_state, structure=K8_BOOL)
    sizes = np.bincount(lab.ravel())
    keep = np.where((sizes >= 2) & (sizes <= max_islet_size) & (np.arange(len(sizes)) > 0))[0]
    idx = np.where((st == target_state) & np.isin(lab[rc[:, 0], rc[:, 1]], keep))[0]
    for i in idx:
        st[i] = _majority_other(grid, int(rc[i, 0]), int(rc[i, 1]), target_state)
    return st


def cf_seed_islets(
    rc: np.ndarray,
    states: np.ndarray,
    n_islets: int = 999,
    seed: int = 0,
    *,
    gap_only: bool = True,
) -> np.ndarray:
    """Seed non-overlapping 2x2 Cell-cycle islets inside Metabolic-stress gaps (2–4 patches from existing islands)."""
    st = states.astype(int).copy()
    grid = _state_grid(rc, st)
    dist = ndimage.distance_transform_edt(grid != 3)
    in_zone = (dist >= 2) & (dist <= 4) if gap_only else (dist > 3)
    ok = (grid == 1) & in_zone
    ok2 = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]
    cand = np.argwhere(ok2)
    rng = np.random.default_rng(seed)
    used = np.zeros_like(grid, dtype=bool)
    pos = {(int(a), int(b)): i for i, (a, b) in enumerate(rc)}
    placed = 0
    for a, b in cand[rng.permutation(len(cand))]:
        if placed >= n_islets:
            break
        if used[max(a - 1, 0) : a + 3, max(b - 1, 0) : b + 3].any():
            continue
        for da in (0, 1):
            for db in (0, 1):
                st[pos[(int(a + da), int(b + db))]] = 3
        used[a : a + 2, b : b + 2] = True
        placed += 1
    return st


def cf_shuffle_blocks(rc: np.ndarray, states: np.ndarray, block_size: int | None = 4, seed: int = 0) -> np.ndarray:
    """Permute pathway-state labels within non-overlapping `block_size x block_size` windows (exact composition preserved)."""
    st = states.astype(int).copy()
    rng = np.random.default_rng(seed)
    keys = np.zeros(len(st), dtype=int) if not block_size else (rc[:, 0] // block_size) * 100000 + (rc[:, 1] // block_size)
    for k in np.unique(keys):
        idx = np.where(keys == k)[0]
        st[idx] = st[rng.permutation(idx)]
    return st


def apply_counterfactual_edit(
    rc: np.ndarray,
    states: np.ndarray,
    kind: str,
    target_state: int | str,
    strength: float,
    seed: int = 0,
) -> np.ndarray:
    """Apply a named counterfactual perturbation operator to a slide's pathway-state vector."""
    if kind == "original":
        return states.astype(int).copy()
    if kind == "expand":
        return cf_expand(rc, states, int(target_state), float(strength), seed)
    if kind == "shrink":
        return cf_shrink(rc, states, int(target_state), float(strength), seed)
    if kind == "defrag":
        return cf_defrag(rc, states, int(target_state), int(strength))
    if kind == "fragment":
        return cf_fragment(rc, states, int(target_state), float(strength), seed)
    if kind == "drop_islets":
        return cf_drop_islets(rc, states, int(strength), int(target_state))
    if kind == "seed_islets":
        return cf_seed_islets(rc, states, int(strength), seed, gap_only=False)
    if kind == "seed_gap":
        return cf_seed_islets(rc, states, int(strength), seed, gap_only=True)
    if kind == "shuffle":
        blk = int(strength) if strength else None
        return cf_shuffle_blocks(rc, states, blk, seed)
    raise ValueError(f"Unknown counterfactual operator: {kind}")


def run_slide_counterfactuals(
    rc: np.ndarray,
    tissue_labels: np.ndarray,
    tissue_proba: np.ndarray,
    states: np.ndarray,
    compartment_code: np.ndarray,
    module_matrix: np.ndarray,
    *,
    perturbations: Iterable[tuple[str, str, int | str, float, int]] = CANONICAL_COUNTERFACTUALS,
) -> pd.DataFrame:
    """Run the canonical counterfactual edits on a single slide and compute exact deltas for all 12 indicators.

    Only the 4-state map is perturbed; tissue classes, compartments, and continuous
    pathway modules are held constant, isolating pure spatial-state geometry.
    """
    needed_rounds = tuple(sorted({fid.split(".")[0].lower() for fid in PROGNOSTIC_12_ORDER}))
    base_feats = compute_pathtopo_features(
        rc, tissue_labels, tissue_proba, states, compartment_code, module_matrix,
        rounds=needed_rounds, retained_ids=PROGNOSTIC_12_ORDER,
    )
    base_comp = np.bincount(states.astype(int), minlength=4) / float(len(states))

    rows = [
        {
            "edit_name": "original",
            "operator": "original",
            "target_state": "none",
            "strength": 0.0,
            "tiles_changed_frac": 0.0,
            **{f"frac_state{k}": float(base_comp[k]) for k in (3, 1, 2, 0)},
            **{fid: float(base_feats[fid]) for fid in PROGNOSTIC_12_ORDER},
            **{f"delta_{fid}": 0.0 for fid in PROGNOSTIC_12_ORDER},
        }
    ]

    for edit_name, kind, target_state, strength, seed in perturbations:
        st_new = apply_counterfactual_edit(rc, states, kind, target_state, strength, seed)
        feats_new = compute_pathtopo_features(
            rc, tissue_labels, tissue_proba, st_new, compartment_code, module_matrix,
            rounds=needed_rounds, retained_ids=PROGNOSTIC_12_ORDER,
        )
        comp_new = np.bincount(st_new, minlength=4) / float(len(st_new))
        changed = float((st_new != states).mean())
        rows.append(
            {
                "edit_name": edit_name,
                "operator": kind,
                "target_state": str(target_state),
                "strength": float(strength),
                "tiles_changed_frac": changed,
                **{f"frac_state{k}": float(comp_new[k]) for k in (3, 1, 2, 0)},
                **{fid: float(feats_new[fid]) for fid in PROGNOSTIC_12_ORDER},
                **{f"delta_{fid}": float(feats_new[fid] - base_feats[fid]) for fid in PROGNOSTIC_12_ORDER},
            }
        )
    return pd.DataFrame(rows)
