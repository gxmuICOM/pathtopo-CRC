"""Step 03: PathTopo spatial geometry indicator engine (243 designed / 178 retained) and PathTopo index.

Implements all six frozen geometry rounds (R1–R6) spanning five spatial dimensions
(Aggregation/dispersion, Scale/extent, Contact/interface, Direction/gradient,
Shape/complexity), exact canonical definitions for the 12 stage-independent
overall-survival indicators grouped into three biological themes, equal-weighted
cohort PathTopo index construction, and whole-slide architectural visualization.
"""

from __future__ import annotations

import zlib
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import ndimage, sparse, stats
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

MM_PER_PATCH: float = 0.112
SQ: np.ndarray = np.ones((3, 3), dtype=bool)
N4: np.ndarray = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
K8: np.ndarray = np.ones((3, 3), dtype=float)
K8[1, 1] = 0.0
RING3: np.ndarray = np.zeros((7, 7), dtype=float)
RING3[[0, -1], :] = 1.0
RING3[:, [0, -1]] = 1.0

# Canonical 12 stage-independent OS indicators (exact manuscript nomenclature & themes)
PROGNOSTIC_12_THEMES: dict[str, list[str]] = {
    "Theme 1: Inflammatory-EMT fragmentation": ["R6.C04", "R6.C01", "R6.K03", "R1.C02"],
    "Theme 2: Cell-cycle vs Metabolic-stress territory": ["R1.C01", "R2.S01", "R6.A02", "R2.S02", "R4.A02", "R2.U04"],
    "Theme 3: Spacing of Cell-cycle islands": ["R6.A07", "R4.D01"],
}
PROGNOSTIC_12_ORDER: list[str] = [fid for fids in PROGNOSTIC_12_THEMES.values() for fid in fids]
PROGNOSTIC_12_NAMES: dict[str, str] = {
    "R6.C04": "Inflammatory-EMT singleton fraction",
    "R6.C01": "Inflammatory-EMT small-island fraction",
    "R6.K03": "Inflammatory-EMT island-size entropy",
    "R1.C02": "Inflammatory-EMT lacunarity decay",
    "R1.C01": "Cell-cycle lacunarity decay",
    "R2.S01": "Cell-cycle territory mean degree",
    "R6.A02": "Cell-cycle desert fraction",
    "R2.S02": "Metabolic-stress territory mean degree",
    "R4.A02": "Metabolic-stress coarse-grain retention",
    "R2.U04": "Cell-cycle–Metabolic-stress boundary immunity",
    "R6.A07": "Cell-cycle-island dispersion",
    "R4.D01": "Cell-cycle-island dispersion (unconstrained)",
}
PROGNOSTIC_12_DIRECTIONS: dict[str, int] = {
    "R6.C04": +1,
    "R6.C01": +1,
    "R6.K03": -1,
    "R1.C02": -1,
    "R1.C01": -1,
    "R2.S01": -1,
    "R6.A02": +1,
    "R2.S02": +1,
    "R4.A02": +1,
    "R2.U04": -1,
    "R6.A07": +1,
    "R4.D01": +1,
}
PROGNOSTIC_12_STATE: dict[str, int] = {
    "R6.C04": 2,
    "R6.C01": 2,
    "R6.K03": 2,
    "R1.C02": 2,
    "R1.C01": 3,
    "R2.S01": 3,
    "R6.A02": 3,
    "R2.S02": 1,
    "R4.A02": 1,
    "R2.U04": 3,
    "R6.A07": 3,
    "R4.D01": 3,
}


# ---------------------------------------------------------------------------
# Shared geometric operators
# ---------------------------------------------------------------------------
def _spearman_safe(a: np.ndarray, b: np.ndarray, min_n: int = 30) -> float:
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < min_n or np.std(a[valid]) == 0 or np.std(b[valid]) == 0:
        return np.nan
    return float(stats.spearmanr(a[valid], b[valid]).statistic)


def _residualize_epithelial(values: np.ndarray, epi_mask: np.ndarray, pstr: np.ndarray, adjust: bool) -> np.ndarray:
    out = values.astype(float).copy()
    valid = epi_mask & np.isfinite(out)
    if adjust and valid.sum() >= 50 and np.std(pstr[valid]) > 0:
        coef = np.polyfit(pstr[valid], out[valid], 1)
        out[valid] = out[valid] - np.polyval(coef, pstr[valid]) + out[valid].mean()
    return out


def _corr_length(field: np.ndarray, hmax: int = 12) -> float:
    rho = [1.0]
    for h in range(1, hmax + 1):
        a = np.concatenate([field[:, :-h].ravel(), field[:-h, :].ravel()])
        b = np.concatenate([field[:, h:].ravel(), field[h:, :].ravel()])
        k = np.isfinite(a) & np.isfinite(b)
        if k.sum() < 50 or np.std(a[k]) == 0:
            return np.nan
        rho.append(float(np.corrcoef(a[k], b[k])[0, 1]))
        if rho[-1] < 1.0 / np.e:
            r0, r1 = rho[-2], rho[-1]
            return float((h - 1 + (r0 - 1.0 / np.e) / (r0 - r1)) * MM_PER_PATCH)
    return float(hmax * MM_PER_PATCH)


def _radial_spectrum(field: np.ndarray, dom: np.ndarray) -> tuple[float, float]:
    if dom.sum() < 200:
        return np.nan, np.nan
    centered = np.where(dom, field - field[dom].mean(), 0.0)
    n_fft = int(2 ** np.ceil(np.log2(max(centered.shape))))
    power = np.abs(np.fft.fft2(centered, s=(n_fft, n_fft))) ** 2
    fy, fx = np.meshgrid(np.fft.fftfreq(n_fft), np.fft.fftfreq(n_fft), indexing="ij")
    k_rad = np.sqrt(fx ** 2 + fy ** 2)
    edges = np.logspace(np.log10(1.0 / 64.0), np.log10(0.5), 16)
    kc, pc = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (k_rad >= lo) & (k_rad < hi)
        if m.any():
            kc.append(np.sqrt(lo * hi))
            pc.append(power[m].mean())
    kc_arr, pc_arr = np.asarray(kc), np.asarray(pc)
    if len(kc_arr) < 6 or (pc_arr <= 0).any():
        return np.nan, np.nan
    peak_idx = 2 + int(np.argmax((kc_arr * pc_arr)[2:]))
    slope_mask = (kc_arr >= 1.0 / 32.0) & (kc_arr <= 1.0 / 3.0)
    slope = float(np.polyfit(np.log(kc_arr[slope_mask]), np.log(pc_arr[slope_mask]), 1)[0]) if slope_mask.sum() >= 4 else np.nan
    return float(MM_PER_PATCH / kc_arr[peak_idx]), slope


def _boxsum(arr: np.ndarray, s: int) -> np.ndarray:
    c = np.pad(arr.astype(float), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return c[s:, s:] - c[:-s, s:] - c[s:, :-s] + c[:-s, :-s]


def _var_scaling(values_grid: np.ndarray, dom_grid: np.ndarray, sizes: Sequence[int] = (2, 4, 8, 16)) -> float:
    xs, ys = [], []
    for s in sizes:
        h, w = (values_grid.shape[0] // s) * s, (values_grid.shape[1] // s) * s
        if h == 0 or w == 0:
            continue
        v = values_grid[:h, :w].reshape(h // s, s, w // s, s).sum((1, 3))
        d = dom_grid[:h, :w].reshape(h // s, s, w // s, s).sum((1, 3))
        k = d >= s * s / 4.0
        if k.sum() >= 4:
            m = v[k] / d[k]
            if np.var(m) > 0:
                xs.append(np.log(s * s))
                ys.append(np.log(np.var(m)))
    return float(np.polyfit(xs, ys, 1)[0]) if len(xs) >= 3 else np.nan


def _lacunarity_slope(mask: np.ndarray, dom: np.ndarray, rs: Sequence[int] = (2, 4, 8)) -> float:
    xs, ys = [], []
    for r in rs:
        if min(mask.shape) < r:
            continue
        m = _boxsum(mask, r)
        d = _boxsum(dom, r)
        k = d >= 0.5 * r * r
        if k.sum() < 10 or m[k].mean() == 0:
            continue
        x = m[k]
        ys.append(np.log(x.var() / (x.mean() ** 2) + 1.0))
        xs.append(np.log(r))
    return float(np.polyfit(xs, ys, 1)[0]) if len(xs) >= 3 else np.nan


def merge_scale(mask: np.ndarray, rmax: int = 6, tissue: np.ndarray | None = None) -> float:
    """Characteristic inter-island merging scale (mm) via iterative 8-connected dilation.

    When `tissue` is provided, dilation is constrained to remain within tissue
    (geodesic Cell-cycle-island dispersion, `R6.A07`); when `tissue` is None,
    unconstrained dilation is used (`R4.D01`, `R1.D01`).
    """
    counts = []
    dilated = mask.copy()
    for r in range(rmax + 1):
        if r > 0:
            if tissue is not None:
                dilated = ndimage.binary_dilation(dilated, SQ) & tissue
            else:
                dilated = ndimage.binary_dilation(mask, SQ, iterations=r)
        counts.append(ndimage.label(dilated, structure=SQ)[1])
    drops = np.maximum(-np.diff(counts), 0)
    if drops.sum() <= 0:
        return np.nan
    return float(((np.arange(rmax) + 0.5) * drops).sum() / drops.sum() * MM_PER_PATCH)


def _holes(mask: np.ndarray, tissue: np.ndarray) -> tuple[int, np.ndarray]:
    padded = np.pad(~mask, 1, constant_values=True)
    lab, n = ndimage.label(padded)
    border_ids = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    t_pad = np.pad(tissue, 1)
    ids = [i for i in range(1, n + 1) if i not in border_ids]
    if not ids:
        return 0, np.zeros(mask.shape, dtype=bool)
    frac = ndimage.mean(t_pad, lab, ids)
    keep = [i for i, f in zip(ids, frac) if f >= 0.5]
    return len(keep), np.isin(lab, keep)[1:-1, 1:-1]


def _nbmean(field: np.ndarray, kernel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    val = np.where(np.isfinite(field), field, 0.0)
    cnt = np.isfinite(field).astype(float)
    s = ndimage.convolve(val, kernel, mode="constant")
    n = ndimage.convolve(cnt, kernel, mode="constant")
    return np.where(n > 0, s / np.maximum(n, 1.0), np.nan), n


def _nmi_binary(y: np.ndarray, x: np.ndarray) -> float:
    y, x = np.asarray(y), np.asarray(x)
    if len(y) < 50 or len(np.unique(y)) < 2:
        return np.nan

    def _ent(p: np.ndarray) -> float:
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())

    hy = _ent(np.bincount(y) / len(y))
    hyx = 0.0
    for v in np.unique(x):
        m = x == v
        hyx += float(m.mean()) * _ent(np.bincount(y[m], minlength=2) / m.sum())
    return float((hy - hyx) / hy) if hy > 0 else np.nan


def _sliced_wasserstein(a: np.ndarray, b: np.ndarray, nproj: int = 50, nq: int = 100) -> float:
    if len(a) < 30 or len(b) < 30:
        return np.nan
    rng = np.random.default_rng(0)
    theta = rng.normal(size=(nproj, a.shape[1]))
    theta /= np.linalg.norm(theta, axis=1, keepdims=True)
    q = np.linspace(0.005, 0.995, nq)
    return float(np.mean([np.abs(np.quantile(a @ t, q) - np.quantile(b @ t, q)).mean() for t in theta]))


def _islands(mask: np.ndarray, minsize: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lab, n = ndimage.label(mask, structure=SQ)
    if n == 0:
        return lab, np.array([], dtype=int), np.zeros((0, 2), dtype=float)
    sz = np.bincount(lab.ravel())[1:]
    ids = np.flatnonzero(sz >= minsize) + 1
    cen = np.array(ndimage.center_of_mass(mask, lab, ids)) if len(ids) else np.zeros((0, 2), dtype=float)
    return lab, sz, cen


def _clark_evans(cen: np.ndarray, area_patches: float) -> tuple[float, float]:
    if len(cen) < 5 or area_patches <= 0:
        return np.nan, np.nan
    d, _ = cKDTree(cen).query(cen, k=2)
    nn = float(d[:, 1].mean())
    dens = len(cen) / area_patches
    return float(nn * MM_PER_PATCH), float(nn / (0.5 / np.sqrt(dens)))


def _struct_tensor(img: np.ndarray, sig_s: float = 1.5, sig_w: float = 4.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    smooth = ndimage.gaussian_filter(img, sig_s)
    gy, gx = np.gradient(smooth)
    jxx, jxy, jyy = (ndimage.gaussian_filter(v, sig_w) for v in (gx * gx, gx * gy, gy * gy))
    tr = jxx + jyy
    det_part = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy ** 2)
    coh = np.where(tr > 1e-12, det_part / np.maximum(tr, 1e-12), 0.0)
    theta = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    return coh, theta, tr


def _alignment(img: np.ndarray, dom: np.ndarray, phi: np.ndarray, wgrid: np.ndarray) -> float:
    _, theta, tr = _struct_tensor(img)
    w = tr * wgrid
    k = dom & (w > 0) & np.isfinite(phi)
    if k.sum() < 50:
        return np.nan
    return float((np.abs(np.cos(theta[k] - phi[k])) * w[k]).sum() / w[k].sum())


def _circ_corr_len(values: np.ndarray) -> float:
    k = np.isfinite(values)
    if k.sum() < 12:
        return np.nan
    x = np.where(k, values - np.nanmean(values), 0.0)
    denom = float((x ** 2).sum())
    if denom == 0:
        return np.nan
    prev = 1.0
    for lag in range(1, 19):
        r = float((x * np.roll(x, lag)).sum() / denom)
        if r < 1.0 / np.e:
            return float((lag - 1 + (prev - 1.0 / np.e) / (prev - r)) * 10.0)
        prev = r
    return 180.0


def _nested_r2(values: np.ndarray, dom: np.ndarray, s: int = 4, big_s: int = 16, min_n: int = 8) -> float:
    h, w = (values.shape[0] // big_s) * big_s, (values.shape[1] // big_s) * big_s
    if h == 0 or w == 0:
        return np.nan
    v = values[:h, :w].reshape(h // s, s, w // s, s).sum((1, 3))
    d = dom[:h, :w].reshape(h // s, s, w // s, s).sum((1, 3))
    val = np.where(d >= min_n, v / np.maximum(d, 1.0), np.nan)
    parent = (np.arange(h // s)[:, None] // (big_s // s)) * 1000 + (np.arange(w // s)[None, :] // (big_s // s))
    k = np.isfinite(val)
    if k.sum() < 20:
        return np.nan
    x, g = val[k], parent[k]
    tot = float(((x - x.mean()) ** 2).sum())
    if tot == 0:
        return np.nan
    _, inv = np.unique(g, return_inverse=True)
    mu = np.bincount(inv, x) / np.bincount(inv)
    return float(1.0 - ((x - mu[inv]) ** 2).sum() / tot)


def _roughness(field: np.ndarray) -> float:
    diffs = np.r_[(field[:, 1:] - field[:, :-1]).ravel(), (field[1:] - field[:-1]).ravel()]
    diffs = diffs[np.isfinite(diffs)]
    sd = float(np.nanstd(field))
    return float(np.abs(diffs).mean() / sd) if len(diffs) >= 50 and sd > 0 else np.nan


def _half_depth(depth_mm: np.ndarray, val: np.ndarray, mask: np.ndarray, maxd: float = 3.0, w: float = 0.25, min_n: int = 15) -> tuple[float, float]:
    xs, ys = [], []
    for lo in np.arange(0.0, maxd, w):
        m = mask & (depth_mm >= lo) & (depth_mm < lo + w) & np.isfinite(val)
        if m.sum() >= min_n:
            xs.append(lo + w / 2.0)
            ys.append(float(val[m].mean()))
    if len(xs) < 5:
        return np.nan, np.nan
    xs_arr, ys_arr = np.asarray(xs), np.asarray(ys)
    front = ys_arr[0]
    plat = ys_arr[xs_arr >= 2.0].mean() if (xs_arr >= 2.0).any() else ys_arr[-2:].mean()
    res = ys_arr - np.polyval(np.polyfit(xs_arr, ys_arr, 1), xs_arr)
    bump = float(res.max())
    if abs(front - plat) < 1e-9:
        return np.nan, bump
    half = (front + plat) / 2.0
    sgn = np.sign(front - plat)
    for i in range(1, len(xs_arr)):
        if sgn * (ys_arr[i] - half) <= 0:
            x0, x1, y0, y1 = xs_arr[i - 1], xs_arr[i], ys_arr[i - 1], ys_arr[i]
            return float(x0 + (half - y0) / (y1 - y0) * (x1 - x0) if y1 != y0 else x1), bump
    return float(xs_arr[-1]), bump


def _disc_kernel(radius: int, exclude_center: bool = True) -> np.ndarray:
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    k = ((x * x + y * y) <= radius * radius).astype(float)
    if exclude_center:
        k[radius, radius] = 0.0
    return k


def _ring_kernel(r_in: int, r_out: int) -> np.ndarray:
    y, x = np.mgrid[-r_out : r_out + 1, -r_out : r_out + 1]
    cheb = np.maximum(np.abs(x), np.abs(y))
    return ((cheb >= r_in) & (cheb <= r_out)).astype(float)


def _perimeter(binary: np.ndarray) -> int:
    p = np.pad(binary, 1)
    return int((p[:, 1:] != p[:, :-1]).sum() + (p[1:] != p[:-1]).sum())


def _shape_stats(mask: np.ndarray, minsize: int = 5) -> tuple[float, float, float]:
    lab, n = ndimage.label(mask, structure=SQ)
    sz = np.bincount(lab.ravel())
    ids = [i for i in range(1, n + 1) if sz[i] >= minsize]
    if len(ids) < 3:
        return np.nan, np.nan, np.nan
    comp, elong, angle, weights = [], [], [], []
    slices = ndimage.find_objects(lab)
    for i in ids:
        sub = lab[slices[i - 1]] == i
        area = int(sub.sum())
        comp.append(4.0 * np.pi * area / (_perimeter(sub) ** 2))
        yx = np.argwhere(sub).astype(float)
        cov = np.cov(yx.T) if area > 2 else np.eye(2)
        ev, evec = np.linalg.eigh(cov + 1e-6 * np.eye(2))
        elong.append(float(np.sqrt(ev[1] / ev[0])))
        angle.append(float(np.arctan2(evec[0, 1], evec[1, 1])))
        weights.append(area)
    w = np.asarray(weights, dtype=float)
    return (
        float(np.average(comp, weights=w)),
        float(np.average(elong, weights=w)),
        float(abs((w * np.exp(2j * np.asarray(angle))).sum()) / w.sum()),
    )


def _box_dimension(mask: np.ndarray) -> float:
    border = mask & ~ndimage.binary_erosion(mask, structure=N4, border_value=0)
    if border.sum() < 30:
        return np.nan
    scales = [1, 2, 4, 8, 16]
    counts = []
    for s in scales:
        h = -(-border.shape[0] // s) * s
        w = -(-border.shape[1] // s) * s
        padded = np.zeros((h, w), dtype=bool)
        padded[: border.shape[0], : border.shape[1]] = border
        counts.append(int(padded.reshape(h // s, s, w // s, s).any((1, 3)).sum()))
    return float(-np.polyfit(np.log(scales), np.log(counts), 1)[0])


def _mi_categorical(y: np.ndarray, x: np.ndarray) -> float:
    if len(y) < 50 or len(np.unique(y)) < 2:
        return np.nan

    def _ent(p: np.ndarray) -> float:
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())

    hy = _ent(np.bincount(y) / len(y))
    hyx = sum(float((x == v).mean()) * _ent(np.bincount(y[x == v]) / (x == v).sum()) for v in np.unique(x))
    return float(hy - hyx)


def _bernoulli_llr(x: np.ndarray, n: np.ndarray, total_x: float, total_n: float) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        def _term(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
            return np.where(a > 0, a * np.log(a / b), 0.0)

        ll = (
            _term(x, n)
            + _term(n - x, n)
            + _term(total_x - x, total_n - n)
            + _term(total_n - n - total_x + x, total_n - n)
            - (_term(total_x, total_n) + _term(total_n - total_x, total_n))
        )
    return np.where((x / np.maximum(n, 1.0) > total_x / total_n) & (total_n - n > 0), ll, 0.0)


def _semivariogram(field: np.ndarray, lags: Sequence[int]) -> np.ndarray:
    out = []
    for h in lags:
        a = np.concatenate([field[:, :-h].ravel(), field[:-h, :].ravel()])
        b = np.concatenate([field[:, h:].ravel(), field[h:, :].ravel()])
        k = np.isfinite(a) & np.isfinite(b)
        out.append(float(0.5 * np.mean((a[k] - b[k]) ** 2)) if k.sum() >= 30 else np.nan)
    return np.asarray(out, dtype=float)


def _quadrat_fano(r0: np.ndarray, c0: np.ndarray, dom: np.ndarray, hit: np.ndarray, w: int, min_dom: int) -> float:
    key = (r0[dom] // w) * 100000 + (c0[dom] // w)
    _, inv = np.unique(key, return_inverse=True)
    nd = np.bincount(inv)
    nh = np.bincount(inv, hit[dom].astype(float))
    k = nd >= min_dom
    if k.sum() < 6 or nh[k].mean() == 0:
        return np.nan
    return float(nh[k].var(ddof=1) / nh[k].mean())


def _moran_axial(field: np.ndarray, lag: int, z_mean: float, z_sd: float) -> float:
    a = np.concatenate([field[:, :-lag].ravel(), field[:-lag, :].ravel()])
    b = np.concatenate([field[:, lag:].ravel(), field[lag:, :].ravel()])
    k = np.isfinite(a) & np.isfinite(b)
    if k.sum() < 30 or z_sd == 0:
        return np.nan
    return float(np.mean((a[k] - z_mean) * (b[k] - z_mean)) / (z_sd ** 2))


def _gini(x: np.ndarray) -> float:
    x = np.sort(x.astype(float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


# ---------------------------------------------------------------------------
# Six frozen indicator rounds (R1–R6)
# ---------------------------------------------------------------------------
def compute_round_r1(rc, lab, pstr, st, code, mods, adjust=True) -> dict[str, float]:
    shp = (int(rc[:, 0].max()) + 1, int(rc[:, 1].max()) + 1)
    r0, c0 = rc[:, 0], rc[:, 1]

    def G(v, fill=False, dtype=bool):
        g = np.full(shp, fill, dtype)
        g[r0, c0] = v
        return g

    f: dict[str, float] = {}
    tissue = lab != 2
    region = np.isin(code, [1, 2, 4])
    E = region & (lab == 9)
    S = (lab == 8) & np.isin(code, [1, 2, 3, 4])
    f["n_region"] = int(region.sum())
    if E.sum() < 100:
        return f

    ep = _residualize_epithelial(mods["M3"], E, pstr, adjust)
    ei = _residualize_epithelial(mods["M1"], E, pstr, adjust)
    si, sa = mods["M1"].astype(float), mods["M2"].astype(float)
    Ep = G(np.where(E, ep, np.nan), np.nan, float)
    Ei = G(np.where(E, ei, np.nan), np.nan, float)
    Si = G(np.where(S, si, np.nan), np.nan, float)
    Sa = G(np.where(S, sa, np.nan), np.nan, float)

    es = region & tissue & np.isin(st, [1, 3])
    ss = np.isin(code, [1, 2, 3, 4]) & tissue & np.isin(st, [0, 2])
    ESg, SSg, TIS = G(es), G(ss), G(tissue)
    M3, M1s, M2s = G(es & (st == 3)), G(ss & (st == 2)), G(es & (st == 1))

    # A: correlation length & power spectrum
    for i, fld_ in enumerate((Ep, Ei, Si, Sa), 1):
        f[f"R1.A0{i}"] = _corr_length(fld_)
    fld = np.where(M3, 1.0, np.where(M2s, -1.0, 0.0))
    f["R1.A05"], f["R1.A06"] = _radial_spectrum(fld, ESg)
    _, f["R1.A07"] = _radial_spectrum(np.nan_to_num(Si), G(S & np.isfinite(si)))
    f["R1.A08"] = _corr_length(np.where(ESg, M3.astype(float), np.nan))

    # B: multi-scale variance scaling
    f["R1.B01"] = _var_scaling(M3.astype(float), ESg.astype(float))
    f["R1.B02"] = _var_scaling(M1s.astype(float), SSg.astype(float))
    for key, fld_ in (("R1.B03", Ei), ("R1.B04", Sa), ("R1.B05", Ep)):
        f[key] = _var_scaling(np.nan_to_num(fld_), np.isfinite(fld_).astype(float))

    # C: lacunarity decay
    f["R1.C01"] = _lacunarity_slope(M3, ESg)
    f["R1.C02"] = _lacunarity_slope(M1s, SSg)

    # D: merging scale & topological holes
    if M3.sum() >= 30:
        f["R1.D01"] = merge_scale(M3)
        h0, _ = _holes(M3, TIS)
        f["R1.D02"] = h0 / (M3.sum() * MM_PER_PATCH ** 2)
        if h0 > 0:
            f["R1.D03"] = float(sum(_holes(ndimage.binary_dilation(M3, SQ, iterations=r), TIS)[0] for r in (1, 2, 3)) / h0)
    if M1s.sum() >= 30:
        f["R1.D04"] = merge_scale(M1s)
        h2, _ = _holes(M1s, TIS)
        f["R1.D05"] = h2 / (M1s.sum() * MM_PER_PATCH ** 2)
        _, inside = _holes(ndimage.binary_dilation(M1s, SQ), TIS)
        if ESg.sum() >= 50:
            f["R1.D06"] = float(inside[ESg].mean())
    if M2s.sum() >= 30:
        f["R1.D07"] = merge_scale(M2s)

    # E: epithelial–stromal neighbourhood coupling
    sin1, n1 = _nbmean(Si, K8)
    sac1, _ = _nbmean(Sa, K8)
    sin3, n3 = _nbmean(Si, RING3)
    e1 = E & (n1[r0, c0] > 0)
    f["R1.E01"] = _spearman_safe(ep[e1], sin1[r0, c0][e1])
    f["R1.E02"] = _spearman_safe(ei[e1], sin1[r0, c0][e1])
    f["R1.E03"] = _spearman_safe(ep[e1], sac1[r0, c0][e1])
    a_, b_ = e1 & (code == 2), e1 & (code == 1)
    f["R1.E04"] = _spearman_safe(ei[a_], sin1[r0, c0][a_]) - _spearman_safe(ei[b_], sin1[r0, c0][b_])
    loc = []
    for wi in np.unique(r0[e1] // 9):
        for wj in np.unique(c0[e1] // 9):
            m = e1 & (r0 // 9 == wi) & (c0 // 9 == wj)
            if m.sum() >= 15:
                v = _spearman_safe(ei[m], sin1[r0, c0][m], min_n=15)
                if np.isfinite(v):
                    loc.append(v)
    if len(loc) >= 4:
        f["R1.E05"] = float(np.std(loc))
    e3 = E & (n3[r0, c0] > 0)
    f["R1.E06"] = f["R1.E02"] - _spearman_safe(ei[e3], sin3[r0, c0][e3])

    # F: spatial mutual information & depth-entropy gradient
    c2 = ndimage.convolve(M1s.astype(float), K8, mode="constant")
    cs = ndimage.convolve(SSg.astype(float), K8, mode="constant")
    k = es & (cs[r0, c0] > 0)
    if k.sum() >= 50:
        f["R1.F01"] = _nmi_binary((st[k] == 3).astype(int), np.minimum(c2[r0, c0][k], 3).astype(int))
    c2r = ndimage.convolve(M1s.astype(float), RING3, mode="constant")
    csr = ndimage.convolve(SSg.astype(float), RING3, mode="constant")
    k1, k3 = es & (cs[r0, c0] > 0), es & (csr[r0, c0] > 0)
    if k1.sum() >= 50 and k3.sum() >= 50:
        f["R1.F02"] = _nmi_binary((st[k1] == 3).astype(int), (c2[r0, c0][k1] / cs[r0, c0][k1] > 0.5).astype(int)) - _nmi_binary(
            (st[k3] == 3).astype(int), (c2r[r0, c0][k3] / csr[r0, c0][k3] > 0.5).astype(int)
        )
    host = np.isin(lab, [1, 4, 6, 8])
    Hc = (code == 3) & host
    if Hc.sum() >= 30:
        depth = ndimage.distance_transform_edt(~G(Hc))[r0, c0] * MM_PER_PATCH
        xs, ys = [], []
        for lo, hi in ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0)):
            m = region & tissue & (st >= 0) & (depth >= lo) & (depth < hi)
            if m.sum() >= 30:
                p = np.bincount(st[m], minlength=4) / m.sum()
                p = p[p > 0]
                xs.append((lo + hi) / 2.0)
                ys.append(float(-(p * np.log(p)).sum()))
        if len(xs) >= 3:
            f["R1.F03"] = float(stats.theilslopes(ys, xs)[0])

    # G: front-vs-core sliced Wasserstein shift
    fe, ce = E & (code == 2), E & (code == 1)
    if fe.sum() >= 30 and ce.sum() >= 30:
        Z = np.c_[ep, ei]
        sd = np.nanstd(Z[E], axis=0)
        Z = Z / np.where(sd > 0, sd, 1.0)
        ok = np.isfinite(Z).all(axis=1)
        f["R1.G01"] = _sliced_wasserstein(Z[fe & ok], Z[ce & ok])
    fs, cs_ = S & (code == 3), S & (code == 1)
    if fs.sum() >= 30 and cs_.sum() >= 30:
        Z = np.c_[si, sa]
        sd = np.nanstd(Z[S], axis=0)
        Z = Z / np.where(sd > 0, sd, 1.0)
        ok = np.isfinite(Z).all(axis=1)
        f["R1.G02"] = _sliced_wasserstein(Z[fs & ok], Z[cs_ & ok])

    # H: local border convexity & shape ratio
    Eg = G(E)
    ne4 = ndimage.convolve((~Eg).astype(float), np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]), mode="constant", cval=1.0)
    conv = ndimage.convolve((~Eg).astype(float), np.ones((5, 5)) / 25.0, mode="constant", cval=1.0)[r0, c0]
    bd = E & (ne4[r0, c0] > 0)
    b13 = bd & np.isin(st, [1, 3])
    f["R1.H01"] = _spearman_safe(conv[b13], (st[b13] == 1).astype(float))
    f["R1.H02"] = _spearman_safe(conv[bd], ep[bd])
    bs = bd & (n1[r0, c0] > 0)
    f["R1.H03"] = _spearman_safe(conv[bs], sin1[r0, c0][bs])

    def _shape_index(mask_):
        per = sum(int((a & ~b).sum() + (b & ~a).sum()) for a, b in ((mask_[:, :-1], mask_[:, 1:]), (mask_[:-1, :], mask_[1:, :])))
        return per ** 2 / mask_.sum() if mask_.sum() else np.nan

    if M3.sum() >= 30:
        f["R1.H04"] = float(_shape_index(M3) / _shape_index(Eg))

    # I: epithelial nest graph assortativity & size coupling
    L, nl = ndimage.label(Eg, structure=SQ)
    if nl >= 10:
        sizes = np.bincount(L.ravel())
        ids = np.flatnonzero(sizes >= 3)
        ids = ids[ids > 0]
        if len(ids) >= 10:
            keep_mask = np.isin(L, ids)
            bmask = keep_mask & (~ndimage.binary_erosion(keep_mask, SQ))
            pts = np.argwhere(bmask)
            lb = L[bmask]
            pairs = cKDTree(pts).query_pairs(2.9, output_type="ndarray")
            edges = np.unique(np.sort(np.c_[lb[pairs[:, 0]], lb[pairs[:, 1]]], axis=1), axis=0) if len(pairs) else np.zeros((0, 2), int)
            edges = edges[edges[:, 0] != edges[:, 1]]
            s1 = ndimage.sum(M2s, L, ids)
            s3 = ndimage.sum(M3, L, ids)
            cntf = np.maximum(ndimage.sum(np.isfinite(Ep), L, ids), 1.0)
            vp = dict(zip(ids, np.asarray(ndimage.sum(np.nan_to_num(Ep), L, ids)) / cntf))
            vi = dict(zip(ids, np.asarray(ndimage.sum(np.nan_to_num(Ei), L, ids)) / cntf))
            if len(edges) >= 10:
                a1 = np.array([vp[x] for x in edges[:, 0]])
                a2 = np.array([vp[x] for x in edges[:, 1]])
                f["R1.I01"] = float(np.corrcoef(np.r_[a1, a2], np.r_[a2, a1])[0, 1])
                b1 = np.array([vi[x] for x in edges[:, 0]])
                b2 = np.array([vi[x] for x in edges[:, 1]])
                f["R1.I02"] = float(np.corrcoef(np.r_[b1, b2], np.r_[b2, b1])[0, 1])
            deg = {x: 0 for x in ids}
            for x, y in edges:
                deg[x] += 1
                deg[y] += 1
            f["R1.I03"] = _spearman_safe(np.array([deg[x] for x in ids]), np.array([vp[x] for x in ids]), min_n=10)
            k = (s1 + s3) >= 3
            if k.sum() >= 10:
                f["R1.I04"] = _spearman_safe(np.log(sizes[ids][k]), (s1 / np.maximum(s1 + s3, 1.0))[k], min_n=10)
    return f


def compute_round_r2(rc, lab, pstr, st, code, mods, adjust=True) -> dict[str, float]:
    shp = (int(rc[:, 0].max()) + 1, int(rc[:, 1].max()) + 1)
    r0, c0 = rc[:, 0], rc[:, 1]

    def G(v, fill=False, dtype=bool):
        g = np.full(shp, fill, dtype)
        g[r0, c0] = v
        return g

    f: dict[str, float] = {}
    tissue = lab != 2
    region = np.isin(code, [1, 2, 4])
    E = region & (lab == 9)
    S = (lab == 8) & np.isin(code, [1, 2, 3, 4])
    f["n_region"] = int(region.sum())
    if E.sum() < 100:
        return f

    ep = _residualize_epithelial(mods["M3"], E, pstr, adjust)
    si, sa = mods["M1"].astype(float), mods["M2"].astype(float)
    es = region & tissue & np.isin(st, [1, 3])
    ss = np.isin(code, [1, 2, 3, 4]) & tissue & np.isin(st, [0, 2])
    if es.sum() < 50:
        return f
    ESg, SSg = G(es), G(ss)
    M3, M1, M2, M0 = G(es & (st == 3)), G(es & (st == 1)), G(ss & (st == 2)), G(ss & (st == 0))

    host = np.isin(lab, [1, 4, 6, 8])
    Hc = (code == 3) & host
    Dg = ndimage.distance_transform_edt(~G(Hc)) if Hc.sum() >= 30 else None

    # J: island point pattern & size power-law
    _, _, cen3 = _islands(M3, 2)
    f["R2.J01"], f["R2.J02"] = _clark_evans(cen3, float(es.sum()))
    L3, n3 = ndimage.label(M3, structure=SQ)
    if n3 >= 10:
        s_ = np.sort(np.bincount(L3.ravel())[1:])
        u = np.unique(s_)
        ccdf = np.array([(s_ >= x).sum() for x in u])
        if len(u) >= 4:
            f["R2.J03"] = float(np.polyfit(np.log(u), np.log(ccdf), 1)[0])
    if n3 >= 1:
        sz = np.bincount(L3.ravel())[1:]
        big = int(np.argmax(sz)) + 1
        f["R2.J04"] = float(sz.max() / sz.sum())
        bb = np.argwhere(L3 == big)
        de = np.argwhere(ESg)
        f["R2.J06"] = float(np.hypot(*(bb.max(0) - bb.min(0) + 1)) / np.hypot(*(de.max(0) - de.min(0) + 1)))
    _, _, cen1 = _islands(M1, 2)
    _, f["R2.J05"] = _clark_evans(cen1, float(es.sum()))

    # L: structure tensor anisotropy & alignment to invasive front
    coh, _, tr = _struct_tensor(M3.astype(float))
    k = ESg & (tr > 0)
    if k.sum() >= 50:
        f["R2.L01"] = float((coh[k] * tr[k]).sum() / tr[k].sum())
    if Dg is not None:
        Ds = ndimage.gaussian_filter(Dg, 2)
        gy, gx = np.gradient(Ds)
        phi = np.arctan2(gy, gx)
        phi = np.where(np.hypot(gx, gy) > 1e-3, phi, np.nan)
        one = np.ones(shp)
        f["R2.L02"] = _alignment(M3.astype(float), ESg, phi, one)
        f["R2.L03"] = _alignment(M2.astype(float), SSg, phi, one)
        f["R2.L05"] = _alignment(M1.astype(float), ESg, phi, one)
        Ep = G(np.where(E, ep, np.nan), np.nan, float)
        Ef = np.where(np.isfinite(Ep), Ep - np.nanmean(Ep), 0.0)
        f["R2.L06"] = _alignment(Ef, G(E), phi, one)

    # O: invasive-front run length & transition rate
    fb = G(es & (code == 2))
    if fb.sum() >= 30:
        for key, s_ in (("R2.O01", 3), ("R2.O02", 1)):
            Lb, nb = ndimage.label(fb & G(st == s_), structure=SQ)
            if nb >= 3:
                f[key] = float(np.bincount(Lb.ravel())[1:].mean() * MM_PER_PATCH)
        Sg = G(st, -1, int)
        e_same = e_diff = 0
        for a, b, ma, mb in ((Sg[:, :-1], Sg[:, 1:], fb[:, :-1], fb[:, 1:]), (Sg[:-1], Sg[1:], fb[:-1], fb[1:])):
            m = ma & mb
            e_diff += int((a[m] != b[m]).sum())
            e_same += int(m.sum())
        if e_same >= 30:
            f["R2.O03"] = e_diff / e_same
    rim = G(ss & (code == 3))
    if rim.sum() >= 30:
        Sg = G(st, -1, int)
        tot = dif = 0
        for a, b, ma, mb in ((Sg[:, :-1], Sg[:, 1:], rim[:, :-1], rim[:, 1:]), (Sg[:-1], Sg[1:], rim[:-1], rim[1:])):
            m = ma & mb
            dif += int((a[m] != b[m]).sum())
            tot += int(m.sum())
        if tot >= 30:
            f["R2.O05"] = dif / tot

    # P: zlib spatial compressibility ratio
    reg_g = G(region & tissue & (st >= 0))
    Sg = G(st, -1, int)
    if reg_g.sum() >= 200:
        rng = np.random.default_rng(0)
        for key, msk in (("R2.P01", reg_g), ("R2.P02", ESg)):
            arr = np.where(msk, Sg, 9).astype(np.uint8)
            obs = len(zlib.compress(arr.tobytes(), 9))
            idx = np.flatnonzero(msk.ravel())
            perm = []
            for _ in range(5):
                buf = arr.ravel().copy()
                buf[idx] = rng.permutation(buf[idx])
                perm.append(len(zlib.compress(buf.tobytes(), 9)))
            f[key] = obs / float(np.mean(perm))

    # Q: angular sector heterogeneity
    if region.sum() >= 200:
        cy, cx = rc[region].mean(axis=0)
        ang = (np.degrees(np.arctan2(r0 - cy, c0 - cx)) + 360.0) % 360.0
        sector_bin = (ang // 10.0).astype(int)

        def _sector(mask, sel):
            out = np.full(36, np.nan)
            for j in range(36):
                m = mask & (sector_bin == j)
                if m.sum() >= 20:
                    out[j] = float(sel[m].mean())
            return out

        v3 = _sector(es, st == 3)
        f["R2.Q02"] = _circ_corr_len(v3)
        v1 = _sector(es, st == 1)
        f["R2.Q04"] = float(np.nanstd(v1)) if np.isfinite(v1).sum() >= 12 else np.nan
        vr = _sector(ss & (code == 3), st == 2)
        f["R2.Q03"] = _circ_corr_len(vr)

    # S: territory adjacency graph mean degree
    T = np.zeros(shp, dtype=int)
    off = 0
    owner: dict[int, int] = {}
    for s_, mask_ in ((3, M3), (1, M1), (2, M2), (0, M0)):
        L, nn = ndimage.label(mask_, structure=SQ)
        T[L > 0] = L[L > 0] + off
        for j in range(1, nn + 1):
            owner[j + off] = s_
        off += nn
    pairs: set[tuple[int, int]] = set()
    for a, b_ in ((T[:, :-1], T[:, 1:]), (T[:-1], T[1:])):
        m = (a > 0) & (b_ > 0) & (a != b_)
        for x, y in zip(a[m], b_[m]):
            pairs.add((int(min(x, y)), int(max(x, y))))
    deg = np.zeros(off + 1, dtype=float)
    size = np.bincount(T.ravel(), minlength=off + 1)
    for x, y in pairs:
        deg[x] += 1.0
        deg[y] += 1.0
    for key, s_ in (("R2.S01", 3), ("R2.S02", 1)):
        ids = [i for i, o in owner.items() if o == s_ and size[i] >= 3]
        if len(ids) >= 5:
            f[key] = float(deg[ids].mean())

    # T: domain internal thickness
    for key, mask_ in (("R2.T01", M3), ("R2.T02", M1), ("R2.T03", M2), ("R2.T05", M0)):
        if mask_.sum() >= 30:
            f[key] = float(ndimage.distance_transform_edt(np.pad(mask_, 1))[1:-1, 1:-1][mask_].mean() * MM_PER_PATCH)
    if np.isfinite(f.get("R2.T01", np.nan)) and np.isfinite(f.get("R2.T02", np.nan)):
        f["R2.T04"] = f["R2.T01"] / f["R2.T02"]

    # U: Cell-cycle / Metabolic-stress boundary microenvironment
    inter = np.zeros(shp, dtype=bool)
    for a, b_, sl_a, sl_b in (
        (M3[:, :-1], M1[:, 1:], (slice(None), slice(None, -1)), (slice(None), slice(1, None))),
        (M1[:, :-1], M3[:, 1:], (slice(None), slice(None, -1)), (slice(None), slice(1, None))),
        (M3[:-1], M1[1:], (slice(None, -1), slice(None)), (slice(1, None), slice(None))),
        (M1[:-1], M3[1:], (slice(None, -1), slice(None)), (slice(1, None), slice(None))),
    ):
        m = a & b_
        inter[sl_a] |= m
        inter[sl_b] |= m
    iv = inter[r0, c0] & es
    if iv.sum() >= 30:
        strn = ndimage.convolve(G(lab == 8).astype(float), K8, mode="constant")[r0, c0] > 0
        f["R2.U02"] = float(strn[iv].mean() - strn[es].mean())
        if Dg is not None:
            dep = Dg[r0, c0] * MM_PER_PATCH
            f["R2.U03"] = float(dep[iv].mean() - dep[es].mean())
        n2 = ndimage.convolve(M2.astype(float), K8, mode="constant")[r0, c0]
        f["R2.U04"] = float(n2[iv].mean() - n2[es].mean())

    # V: relative distance of epithelial states to stroma
    e1, e3 = es & (st == 1), es & (st == 3)
    if e1.sum() >= 30 and e3.sum() >= 30:
        for key, tgt in (("R2.V01", G(lab == 8)), ("R2.V02", M2), ("R2.V03", M0)):
            if tgt.sum() >= 20:
                d = ndimage.distance_transform_edt(~tgt)[r0, c0] * MM_PER_PATCH
                f[key] = float(d[e1].mean() - d[e3].mean())
        if M2.sum() >= 20:
            d = ndimage.distance_transform_edt(~M2)[r0, c0] * MM_PER_PATCH
            idx = np.flatnonzero(es)
            s3 = st[idx] == 3
            rng = np.random.default_rng(1)
            f["R2.V04"] = float(d[idx[s3]].mean() - np.mean([d[idx[rng.permutation(s3)]].mean() for _ in range(10)]))

    # Y: nested multi-scale variance R^2
    f["R2.Y01"] = _nested_r2(M3.astype(float), ESg.astype(float))
    f["R2.Y02"] = _nested_r2(M2.astype(float), SSg.astype(float))
    Si = G(np.where(S, si, np.nan), np.nan, float)
    f["R2.Y03"] = _nested_r2(np.nan_to_num(Si), np.isfinite(Si).astype(float))

    # Z: spatial roughness
    f["R2.Z01"] = _roughness(G(np.where(E, ep, np.nan), np.nan, float))
    f["R2.Z02"] = _roughness(G(np.where(S, sa, np.nan), np.nan, float))
    return f


def compute_round_r3(rc, lab, pstr, st, code, tissue_proba, mods, adjust=True) -> dict[str, float]:
    n = len(lab)
    shp = (int(rc[:, 0].max()) + 1, int(rc[:, 1].max()) + 1)
    r0, c0 = rc[:, 0], rc[:, 1]

    def G(v, fill=False, dtype=bool):
        g = np.full(shp, fill, dtype)
        g[r0, c0] = v
        return g

    f: dict[str, float] = {}
    region = np.isin(code, [1, 2, 4])
    E = region & (lab == 9)
    c14 = np.isin(code, [1, 2, 3, 4])
    f["n_region"] = int(region.sum())
    if E.sum() < 100:
        return f

    ep = _residualize_epithelial(mods["M3"], E, pstr, adjust)
    si, sa = mods["M1"].astype(float), mods["M2"].astype(float)
    es = c14 & (lab == 9) & np.isin(st, [1, 3])
    ss = c14 & (lab == 8) & np.isin(st, [0, 2])
    S = c14 & (lab == 8)
    if es.sum() < 50:
        return f

    lymg = G(lab == 4)
    Ll, _ = ndimage.label(lymg, structure=SQ)
    big = np.flatnonzero(np.bincount(Ll.ravel())[1:] >= 4) + 1
    hab = {
        "ADI": lab == 1,
        "MUS": lab == 6,
        "MUC": lab == 5,
        "LYM": np.isin(Ll, big)[r0, c0] if len(big) else np.zeros(n, dtype=bool),
        "NORM": lab == 7,
        "NEC": tissue_proba[:, 2] >= 0.3,
    }
    dist = {h: (ndimage.distance_transform_edt(~G(m))[r0, c0] if m.sum() >= 3 else np.full(n, np.inf)) for h, m in hab.items()}
    near = {h: (dist[h] <= 2) & (~hab[h]) for h in hab}
    s1 = (st == 1).astype(float)
    s2 = (st == 2).astype(float)
    sde, sds, sdi = float(np.nanstd(ep[E])), float(np.nanstd(sa[S])), float(np.nanstd(si[S]))

    for i, h in enumerate(("ADI", "MUS", "MUC", "LYM", "NORM", "NEC"), 1):
        m = es & near[h]
        if m.sum() >= 20:
            f[f"R3.A0{i}"] = float(s1[m].mean() - s1[es].mean())
            me = m & E & np.isfinite(ep)
            if me.sum() >= 20 and sde > 0:
                f[f"R3.B0{i}"] = float((ep[me].mean() - np.nanmean(ep[E])) / sde)
    for i, h in enumerate(("ADI", "MUS", "MUC", "NORM", "NEC"), 1):
        m = ss & near[h]
        if m.sum() >= 20:
            f[f"R3.C0{i}"] = float(s2[m].mean() - s2[ss].mean())
        m = S & near[h] & np.isfinite(sa)
        if m.sum() >= 20 and sds > 0:
            f[f"R3.D0{i}"] = float((sa[m].mean() - np.nanmean(sa[S])) / sds)
    for i, h in enumerate(("ADI", "MUC", "NEC"), 1):
        m = S & near[h] & np.isfinite(si)
        if m.sum() >= 20 and sdi > 0:
            f[f"R3.E0{i}"] = float((si[m].mean() - np.nanmean(si[S])) / sdi)

    # F: peritumoural tumour satellites
    outd = ndimage.distance_transform_edt(~G(region))[r0, c0]
    sat = (lab == 9) & (~region) & (outd <= 9) & np.isin(st, [1, 3])
    main = region & (lab == 9) & np.isin(st, [1, 3])
    if sat.sum() >= 15 and main.sum() >= 50:
        f["R3.F01"] = float(s1[sat].mean() - s1[main].mean())
        if sde > 0 and np.isfinite(ep[sat]).sum() >= 15:
            ep_s = mods["M3"].astype(float)
            f["R3.F02"] = float((np.nanmean(ep_s[sat]) - np.nanmean(ep_s[main])) / np.nanstd(ep_s[main]))
        f["R3.F03"] = _spearman_safe(outd[sat], s1[sat], min_n=15)
        s2g = G((lab == 8) & (st == 2))
        a = ndimage.convolve(s2g.astype(float), K8, mode="constant")[r0, c0]
        b = ndimage.convolve(G((lab == 8) & np.isin(st, [0, 2])).astype(float), K8, mode="constant")[r0, c0]
        fb = region & (code == 2) & (lab == 9) & np.isin(st, [1, 3])
        ks, kf = sat & (b > 0), fb & (b > 0)
        if ks.sum() >= 10 and kf.sum() >= 20:
            f["R3.F04"] = float((a[ks] / b[ks]).mean() - (a[kf] / b[kf]).mean())

    # G: half-depth attenuation profiles
    host = np.isin(lab, [1, 4, 6, 8])
    Hc = (code == 3) & host
    if Hc.sum() >= 30:
        dep = ndimage.distance_transform_edt(~G(Hc))[r0, c0] * MM_PER_PATCH
        er = es & region
        sr = ss & region
        f["R3.G01"], f["R3.G04"] = _half_depth(dep, s1, er)
        f["R3.G02"], _ = _half_depth(dep, s2, sr)
        f["R3.G03"], _ = _half_depth(dep, ep, E)

    # H: gradients toward adipose and muscle
    for key, h in (("R3.H01", "ADI"), ("R3.H02", "MUS")):
        m = es & (dist[h] <= 9)
        if m.sum() >= 30:
            f[key] = _spearman_safe(dist[h][m], s1[m])

    # I–M: habitat breadth, lymphoid distance, mucin embedding, local mixing
    keys = ("ADI", "MUS", "MUC", "LYM", "NORM", "NEC")
    nb = sum(near[h].astype(int) for h in keys) + (ndimage.distance_transform_edt(~G(lab == 8))[r0, c0] <= 2).astype(int)
    e1, e3 = es & (st == 1), es & (st == 3)
    if e1.sum() >= 30 and e3.sum() >= 30:
        f["R3.I01"] = float(nb[e1].mean() - nb[e3].mean())
        if np.isfinite(dist["LYM"]).any() and len(big):
            f["R3.J01"] = float((dist["LYM"][e3].mean() - dist["LYM"][e1].mean()) * MM_PER_PATCH)
    m = es & E & (dist["NORM"] <= 18)
    if m.sum() >= 30:
        f["R3.K01"] = _spearman_safe(dist["NORM"][m], ep[m])
    mucn = ndimage.convolve(G(lab == 5).astype(float), K8, mode="constant")[r0, c0]
    m = es & (mucn >= 4)
    if m.sum() >= 15:
        f["R3.L01"] = float(s1[m].mean() - s1[es].mean())

    def _simpson(mask_):
        g3 = ndimage.convolve(G(es & (st == 3)).astype(float), np.ones((5, 5)), mode="constant")[r0, c0]
        g1 = ndimage.convolve(G(es & (st == 1)).astype(float), np.ones((5, 5)), mode="constant")[r0, c0]
        t = g3 + g1
        k = mask_ & (t >= 5)
        if k.sum() < 20:
            return np.nan
        p = g3[k] / t[k]
        return float((2.0 * p * (1.0 - p)).mean())

    base = _simpson(es)
    for key, h in (("R3.M01", "ADI"), ("R3.M02", "MUS")):
        v = _simpson(es & near[h])
        f[key] = float(v - base) if np.isfinite(v) and np.isfinite(base) else np.nan
    return f


def compute_round_r4(rc, lab, pstr, st, code, mods, adjust=True) -> dict[str, float]:
    shp = (int(rc[:, 0].max()) + 1, int(rc[:, 1].max()) + 1)
    r0, c0 = rc[:, 0], rc[:, 1]

    def G(v, fill=False, dtype=bool):
        g = np.full(shp, fill, dtype)
        g[r0, c0] = v
        return g

    f: dict[str, float] = {}
    tissue = lab != 2
    region = np.isin(code, [1, 2, 4])
    E = region & (lab == 9)
    S = (lab == 8) & np.isin(code, [1, 2, 3, 4])
    f["n_region"] = int(region.sum())
    if E.sum() < 100:
        return f

    ep = _residualize_epithelial(mods["M3"], E, pstr, adjust)
    si, sa = mods["M1"].astype(float), mods["M2"].astype(float)
    es = region & tissue & np.isin(st, [1, 3])
    ss = np.isin(code, [1, 2, 3, 4]) & tissue & np.isin(st, [0, 2])
    reg = region & tissue & (st >= 0)
    if es.sum() < 50:
        return f

    ESg, SSg, REG = G(es), G(ss), G(reg)
    M = {s_: G((es if s_ in (1, 3) else ss) & (st == s_)) for s_ in (0, 1, 2, 3)}
    Sg = G(np.where(reg | ss, st, -1), -1, int)

    # A: 4x4 coarse-graining retention
    H4 = -(-shp[0] // 4) * 4
    W4 = -(-shp[1] // 4) * 4
    P = np.full((H4, W4), -1)
    P[: shp[0], : shp[1]] = Sg
    blocks = P.reshape(H4 // 4, 4, W4 // 4, 4).transpose(0, 2, 1, 3).reshape(H4 // 4, W4 // 4, 16)
    cnt = np.stack([(blocks == s_).sum(-1) for s_ in range(4)], axis=-1)
    maj = np.where(cnt.sum(-1) >= 4, cnt.argmax(-1), -1)
    majp = maj[r0 // 4, c0 // 4]
    for key, s_, dom in (("R4.A01", 3, es), ("R4.A02", 1, es), ("R4.A03", 2, ss)):
        m = dom & (st == s_)
        if m.sum() >= 30:
            f[key] = float((majp[m] == s_).mean())

    def _diff_rate(grid_lab):
        t = d = 0
        for a, b in ((grid_lab[:, :-1], grid_lab[:, 1:]), (grid_lab[:-1], grid_lab[1:])):
            k = np.isin(a, [1, 3]) & np.isin(b, [1, 3])
            t += int(k.sum())
            d += int((a[k] != b[k]).sum())
        return d / t if t >= 20 else np.nan

    r_c = _diff_rate(np.where(np.isin(maj, [1, 3]), maj, -1))
    r_f = _diff_rate(np.where(ESg, Sg, -1))
    if np.isfinite(r_c) and np.isfinite(r_f) and r_f > 0:
        f["R4.A04"] = float(r_c / r_f)

    # C: local same-state excess
    for key, s_, dom, rad in (("R4.C01", 3, ESg, 4), ("R4.C02", 1, ESg, 4), ("R4.C04", 2, SSg, 4), ("R4.C05", 3, ESg, 9)):
        K = _disc_kernel(rad, exclude_center=True)
        a = ndimage.convolve(M[s_].astype(float), K, mode="constant")[r0, c0]
        b = ndimage.convolve(dom.astype(float), K, mode="constant")[r0, c0]
        m = M[s_][r0, c0] & (b >= 5)
        if m.sum() >= 30:
            f[key] = float((a[m] / b[m]).mean() - M[s_].sum() / dom.sum())

    # D: unconstrained dispersion robustness variants (R4.D01 = >= 2-patch islands)
    L3, n3 = ndimage.label(M[3], structure=SQ)
    if M[3].sum() >= 30:
        sz = np.bincount(L3.ravel())
        keep_2p = np.flatnonzero((np.arange(len(sz)) > 0) & (sz >= 2))
        M2p = np.isin(L3, keep_2p) & M[3]
        if M2p.sum() >= 30:
            f["R4.D01"] = merge_scale(M2p)
        RL, nr = ndimage.label(G(region), structure=SQ)
        if nr >= 1:
            big = int(np.argmax(np.bincount(RL.ravel())[1:])) + 1
            Mb = M[3] & (RL == big)
            if Mb.sum() >= 30:
                f["R4.D02"] = merge_scale(Mb)
        pts = np.argwhere(M[3])
        lb = L3[M[3]]
        if n3 >= 2:
            tree = cKDTree(pts)
            k_nn = min(30, len(pts))
            d, ix = tree.query(pts, k=k_nn)
            other = lb[ix] != lb[:, None]
            dd = np.where(other, d, np.inf).min(axis=1)
            dd = dd[np.isfinite(dd)]
            if len(dd) >= 30:
                f["R4.D03"] = float(dd.mean() * MM_PER_PATCH)

    # F & I: territory compactness, elongation, nematic order
    for s_, kc, ke, ko in ((3, "R4.F01", "R4.F04", "R4.I01"), (1, "R4.F02", None, None), (2, "R4.F03", "R4.F05", "R4.I02")):
        c_, e_, o_ = _shape_stats(M[s_])
        f[kc] = c_
        if ke:
            f[ke] = e_
        if ko:
            f[ko] = o_

    # G: 1D axial transect Markov entropy & run lengths
    T = np.where(REG, Sg, -1)
    trans = np.zeros((4, 4), dtype=float)
    runs: dict[int, list[int]] = {1: [], 2: [], 3: []}
    for seqs in (T, T.T):
        for row in seqs:
            prev, run = -1, 0
            for v in row:
                if v >= 0 and prev >= 0:
                    trans[prev, v] += 1.0
                if v == prev and v >= 0:
                    run += 1
                else:
                    if prev in runs and run > 0:
                        runs[prev].append(run)
                    run = 1 if v >= 0 else 0
                prev = int(v)
            if prev in runs and run > 0:
                runs[prev].append(run)
    if trans.sum() >= 100:
        pi = trans.sum(axis=1) / trans.sum()
        pm = trans / np.maximum(trans.sum(axis=1, keepdims=True), 1.0)
        h_row = -(np.where(pm > 0, pm * np.log(np.where(pm > 0, pm, 1.0)), 0.0)).sum(axis=1)
        f["R4.G01"] = float((pi * h_row).sum())
    for key, s_ in (("R4.G02", 3), ("R4.G03", 1), ("R4.G04", 2)):
        if len(runs[s_]) >= 20:
            f[key] = float(np.mean(runs[s_]) * MM_PER_PATCH)

    # H: geodesic-to-Euclidean tortuosity to Inflammatory-EMT
    node = G(np.isin(code, [1, 2, 3, 4]) & tissue)
    idx = -np.ones(shp, dtype=int)
    nodes = np.argwhere(node)
    idx[node] = np.arange(len(nodes))
    if M[2].sum() >= 20 and len(nodes) < 400000:
        rows, cols, weights = [], [], []
        for dy, dx, ww in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, np.sqrt(2.0)), (1, -1, np.sqrt(2.0))):
            if dx >= 0:
                a = idx[max(0, -dy) : shp[0] - max(0, dy), max(0, -dx) : shp[1] - max(0, dx)]
                b = idx[max(0, dy) :, max(0, dx) :][: a.shape[0], : a.shape[1]]
            else:
                a = idx[: shp[0] - dy, -dx:]
                b = idx[dy:, : shp[1] + dx]
            k = (a >= 0) & (b >= 0)
            rows.append(a[k])
            cols.append(b[k])
            weights.append(np.full(int(k.sum()), ww))
        graph = sparse.coo_matrix(
            (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
            shape=(len(nodes), len(nodes)),
        ).tocsr()
        src = idx[M[2]]
        src = src[src >= 0]
        dg = dijkstra(graph, directed=False, indices=src, min_only=True)
        de = ndimage.distance_transform_edt(~M[2])
        for key, s_ in (("R4.H01", 3), ("R4.H02", 1)):
            t = idx[M[s_]]
            ok = t >= 0
            g_ = dg[t[ok]]
            e_ = de[M[s_]][ok]
            k = np.isfinite(g_) & (e_ > 0)
            if k.sum() >= 30:
                f[key] = float(g_[k].mean() / e_[k].mean())

    # K: 2-mm macro-block epithelial–stromal coupling
    blk = (r0 // 18) * 100000 + (c0 // 18)
    vals = []
    for b in np.unique(blk[region]):
        m = blk == b
        if (m & region).sum() < 162:
            continue
        me, ms_, mes, mss = m & E & np.isfinite(ep), m & S & np.isfinite(sa), m & es, m & ss
        vals.append((
            ep[me].mean() if me.sum() >= 10 else np.nan,
            sa[ms_].mean() if ms_.sum() >= 10 else np.nan,
            si[ms_].mean() if ms_.sum() >= 10 else np.nan,
            (st[mes] == 1).mean() if mes.sum() >= 10 else np.nan,
            (st[mss] == 2).mean() if mss.sum() >= 10 else np.nan,
        ))
    if len(vals) >= 6:
        V = np.asarray(vals, dtype=float)
        f["R4.K01"] = _spearman_safe(V[:, 0], V[:, 1], min_n=6)
        f["R4.K02"] = _spearman_safe(V[:, 0], V[:, 2], min_n=6)
        f["R4.K03"] = _spearman_safe(V[:, 3], V[:, 1], min_n=6)
        f["R4.K04"] = _spearman_safe(V[:, 3], V[:, 4], min_n=6)

    # O: epithelial nest state purity
    LN, nn = ndimage.label(G(E), structure=SQ)
    if nn >= 1:
        n3_ = ndimage.sum(M[3], LN, range(1, nn + 1))
        n1_ = ndimage.sum(M[1], LN, range(1, nn + 1))
        tot = n3_ + n1_
        k = tot >= 5
        if k.sum() >= 5:
            p3 = n3_[k] / tot[k]
            f["R4.O01"] = float(np.average(np.maximum(p3, 1.0 - p3), weights=tot[k]))
            f["R4.O02"] = float((np.minimum(p3, 1.0 - p3) >= 0.2).mean())

    # Q: Getis-Ord hot/cold spots
    K5 = np.ones((5, 5), dtype=float)

    def _gi_z(mk, dom):
        p = mk.sum() / max(dom.sum(), 1)
        a = ndimage.convolve(mk.astype(float), K5, mode="constant")
        nn_ = ndimage.convolve(dom.astype(float), K5, mode="constant")
        return np.where(nn_ >= 5, (a - p * nn_) / np.sqrt(np.maximum(nn_ * p * (1.0 - p), 1e-9)), 0.0)

    z3, z1, z2 = _gi_z(M[3], ESg), _gi_z(M[1], ESg), _gi_z(M[2], SSg)
    hot3, hot1 = (z3 > 2.58) & ESg, (z1 > 2.58) & ESg
    hot2, cold2 = (z2 > 2.58) & SSg, (z2 < -2.58) & SSg
    f["R4.Q01"] = float(ndimage.label(hot3, structure=SQ)[1] / (ESg.sum() * MM_PER_PATCH ** 2))
    f["R4.Q02"] = float(hot2.sum() / max(SSg.sum(), 1))
    nc = ndimage.distance_transform_edt(~cold2) <= 3 if cold2.any() else np.zeros(shp, dtype=bool)
    nh = ndimage.distance_transform_edt(~hot2) <= 3 if hot2.any() else np.zeros(shp, dtype=bool)
    for key, hot in (("R4.Q03", hot3), ("R4.Q04", hot1)):
        if hot.sum() >= 20:
            f[key] = float(nc[hot].mean() - nh[hot].mean())

    # R: radial gradients from tumour centroid
    cy, cx = rc[region].mean(axis=0)
    rad = np.hypot(r0 - cy, c0 - cx)
    rad = rad / max(float(rad[region].max()), 1.0)
    b5 = np.minimum((rad * 5.0).astype(int), 4)
    for key, dom, val in (("R4.R01", es, (st == 3).astype(float)), ("R4.R02", ss & region, (st == 2).astype(float)), ("R4.R03", E & np.isfinite(ep), ep)):
        xs, ys = [], []
        for j in range(5):
            m = dom & (b5 == j)
            if m.sum() >= 20:
                xs.append(j / 5.0 + 0.1)
                ys.append(float(val[m].mean()))
        if len(xs) >= 4:
            f[key] = float(stats.theilslopes(ys, xs)[0])

    # S: boundary box-counting fractal dimension
    for key, s_ in (("R4.S01", 3), ("R4.S02", 2), ("R4.S03", 1)):
        f[key] = _box_dimension(M[s_])
    return f


def compute_round_r5(rc, lab, pstr, st, code, mods, adjust=True) -> dict[str, float]:
    shp = (int(rc[:, 0].max()) + 1, int(rc[:, 1].max()) + 1)
    r0, c0 = rc[:, 0], rc[:, 1]

    def G(v, fill=False, dtype=bool):
        g = np.full(shp, fill, dtype)
        g[r0, c0] = v
        return g

    f: dict[str, float] = {}
    tissue = lab != 2
    region = np.isin(code, [1, 2, 4])
    E = region & (lab == 9)
    S = (lab == 8) & np.isin(code, [1, 2, 3, 4])
    f["n_region"] = int(region.sum())
    if E.sum() < 100:
        return f

    ep = _residualize_epithelial(mods["M3"], E, pstr, adjust)
    si, sa = mods["M1"].astype(float), mods["M2"].astype(float)
    es = region & tissue & np.isin(st, [1, 3])
    ss = np.isin(code, [1, 2, 3, 4]) & tissue & np.isin(st, [0, 2])
    if es.sum() < 50:
        return f

    ESg, SSg = G(es), G(ss)
    M = {s_: G((es if s_ in (1, 3) else ss) & (st == s_)) for s_ in (0, 1, 2, 3)}
    Fe3 = G(np.where(E, ep, np.nan), np.nan, float)
    Fs2 = G(np.where(S, sa, np.nan), np.nan, float)
    Fs1 = G(np.where(S, si, np.nan), np.nan, float)
    I3 = np.where(ESg, M[3].astype(float), np.nan)
    I2 = np.where(SSg, M[2].astype(float), np.nan)
    STRg = G(lab == 8)

    # DD: distance decay across 1-mm windows
    keys = (r0 // 9) * 100000 + (c0 // 9)
    for key, dom, val in (
        ("DD01", es, (st == 3).astype(float)),
        ("DD02", ss, (st == 2).astype(float)),
        ("DD03", E & np.isfinite(ep), ep),
        ("DD04", S & np.isfinite(sa), sa),
    ):
        u, inv = np.unique(keys[dom], return_inverse=True)
        cnt = np.bincount(inv)
        means = np.bincount(inv, val[dom]) / np.maximum(cnt, 1)
        k = cnt >= 10
        if k.sum() >= 6:
            uk, mk = u[k], means[k]
            if len(uk) > 400:
                sel = np.random.default_rng(0).choice(len(uk), 400, replace=False)
                uk, mk = uk[sel], mk[sel]
            cy = (uk // 100000) * 9.0 * MM_PER_PATCH
            cx = (uk % 100000) * 9.0 * MM_PER_PATCH
            d = pdist(np.c_[cy, cx])
            dv = pdist(mk[:, None], "cityblock")
            f[f"R5.{key}"] = float(np.polyfit(d, dv, 1)[0])

    # H/X/E: Hanski metapopulation connectivity, stromal exposure, stromal enclosure
    for s_, kh, kx, ke in ((3, "R5.H01", "R5.X01", "R5.E01"), (1, "R5.H02", "R5.X02", "R5.E02"), (2, "R5.H03", None, None)):
        L, nl = ndimage.label(M[s_], structure=SQ)
        if nl < 3:
            continue
        idsz = np.bincount(L.ravel())[1:]
        cen = np.array(ndimage.center_of_mass(M[s_], L, range(1, nl + 1))) * MM_PER_PATCH
        tree = cKDTree(cen)
        dm = tree.sparse_distance_matrix(tree, 2.5, output_type="coo_matrix")
        off = dm.row != dm.col
        sc = np.bincount(dm.row[off], np.exp(-dm.data[off] / 0.5) * idsz[dm.col[off]], minlength=nl)
        f[kh] = float(np.average(np.log1p(sc), weights=idsz))
        if kx:
            dil = ndimage.binary_dilation(M[s_], N4) & (~M[s_]) & G(tissue)
            Lr = ndimage.grey_dilation(L, footprint=N4) * dil
            big = np.flatnonzero(idsz >= 2) + 1
            if len(big) >= 3:
                tot = ndimage.sum(dil, Lr, big)
                strn = ndimage.sum(dil & STRg, Lr, big)
                k = tot > 0
                if k.sum() >= 3:
                    f[kx] = float((strn[k] / tot[k]).mean())
            touch = ndimage.maximum(ndimage.binary_dilation(STRg, SQ), L, range(1, nl + 1))
            f[ke] = float(1.0 - np.mean(touch))

    # B: backbone fraction of largest epithelial component
    Le, ne = ndimage.label(ESg, structure=SQ)
    if ne >= 1:
        bige = int(np.bincount(Le.ravel())[1:].max())
        for key, s_ in (("R5.B01", 3), ("R5.B02", 1)):
            L, nl = ndimage.label(M[s_], structure=SQ)
            if nl:
                f[key] = float(np.bincount(L.ravel())[1:].max() / bige)

    # K: Bernoulli spatial scan statistic
    total_n = float(es.sum())
    for s_, ks in ((3, "R5.K01"), (1, "R5.K03")):
        total_x = float(M[s_].sum())
        if total_x < 20 or total_x == total_n:
            continue
        best = 0.0
        for rad in (4, 9):
            k_disc = _disc_kernel(rad, exclude_center=False)
            x = ndimage.convolve(M[s_].astype(float), k_disc, mode="constant")
            nn = ndimage.convolve(ESg.astype(float), k_disc, mode="constant")
            k = ESg & (nn >= 10)
            val = float(_bernoulli_llr(x[k], nn[k], total_x, total_n).max()) if k.any() else 0.0
            if val > best:
                best = val
        f[ks] = float(best / total_n)

    # L: local indicators of spatial association (LISA)
    def _lisa(field, dom):
        z = (field - np.nanmean(field[dom])) / np.nanstd(field[dom])
        zz = np.where(np.isfinite(z), z, 0.0)
        c = np.isfinite(z).astype(float)
        cnt_nb = ndimage.convolve(c, K8, mode="constant")
        lag = ndimage.convolve(zz, K8, mode="constant") / np.maximum(cnt_nb, 1.0)
        k = dom & np.isfinite(z) & (cnt_nb > 0)
        return z[k], lag[k]

    for key, fld_, dom, quad in (
        ("R5.L01", Fe3, G(E), "HH"),
        ("R5.L02", Fe3, G(E), "HL"),
        ("R5.L03", Fe3, G(E), "LH"),
        ("R5.L04", Fs1, G(S), "HH"),
        ("R5.L05", Fs2, G(S), "HL"),
    ):
        if np.isfinite(fld_[dom]).sum() >= 50:
            z, lg = _lisa(fld_, dom)
            m = {"HH": (z > 1) & (lg > 0.5), "HL": (z > 1) & (lg < -0.5), "LH": (z < -1) & (lg > 0.5)}[quad]
            f[key] = float(m.mean())

    # I: long-range vs short-range mutual information ratio
    for key, dom, a in (("R5.I01", es, 3), ("R5.I02", ss, 2)):
        Ma, Md = G(dom & (st == a)).astype(float), G(dom).astype(float)
        y = (st[dom] == a).astype(int)
        res = []
        for K_ in (_ring_kernel(1, 1), _ring_kernel(5, 9)):
            na = ndimage.convolve(Ma, K_, mode="constant")[r0, c0][dom]
            nd = ndimage.convolve(Md, K_, mode="constant")[r0, c0][dom]
            k = nd > 0
            res.append(_mi_categorical(y[k], (na[k] / np.maximum(nd[k], 1.0) > 0.5).astype(int)) if k.sum() >= 50 else np.nan)
        if np.isfinite(res).all() and res[0] > 0:
            f[key] = float(res[1] / res[0])

    # T: quadratic trend-surface R^2
    yy, xx = np.mgrid[0 : shp[0], 0 : shp[1]]
    yy = yy / max(shp)
    xx = xx / max(shp)
    for key, fld_ in (("R5.T01", Fe3), ("R5.T02", Fs2), ("R5.T03", Fs1), ("R5.T04", I3), ("R5.T05", I2)):
        k = np.isfinite(fld_)
        if k.sum() >= 50 and np.nanstd(fld_) > 0:
            xd = np.c_[np.ones(int(k.sum())), xx[k], yy[k], xx[k] ** 2, yy[k] ** 2, xx[k] * yy[k]]
            yv = fld_[k]
            beta, *_ = np.linalg.lstsq(xd, yv, rcond=None)
            f[key] = float(1.0 - ((yv - xd @ beta) ** 2).sum() / ((yv - yv.mean()) ** 2).sum())

    # V: semivariogram nugget-to-sill ratio
    for key, fld_ in (("R5.V01", Fe3), ("R5.V02", Fs2), ("R5.V03", I3), ("R5.V04", I2)):
        g = _semivariogram(fld_, (1, 2, 9, 10, 11, 12))
        if np.isfinite(g[:2]).all() and np.isfinite(g[2:]).any():
            nug = max(2.0 * g[0] - g[1], 0.0)
            sill = float(np.nanmean(g[2:]))
            if sill > 0:
                f[key] = float(min(nug / sill, 1.5))

    # P: 8-neighbour linear predictability R^2
    for key, fld_ in (("R5.P01", Fe3), ("R5.P02", Fs2), ("R5.P03", Fs1)):
        v = np.where(np.isfinite(fld_), fld_, 0.0)
        c = np.isfinite(fld_).astype(float)
        cnt_nb = ndimage.convolve(c, K8, mode="constant")
        nb = ndimage.convolve(v, K8, mode="constant") / np.maximum(cnt_nb, 1.0)
        k = np.isfinite(fld_) & (cnt_nb > 0)
        if k.sum() >= 50 and np.std(fld_[k]) > 0:
            f[key] = float(np.corrcoef(fld_[k], nb[k])[0, 1] ** 2)

    # U: mean Euler characteristic density across superlevel sets
    for key, fld_, dom in (("R5.U01", Fe3, G(E)), ("R5.U02", Fs2, G(S))):
        k = np.isfinite(fld_) & dom
        if k.sum() >= 100:
            chis = []
            for q in np.percentile(fld_[k], np.arange(10, 100, 10)):
                mq = k & (fld_ >= q)
                nc = ndimage.label(mq, structure=SQ)[1]
                p_ = np.pad(~mq, 1, constant_values=True)
                lh, nh = ndimage.label(p_)
                edge = set(np.unique(np.r_[lh[0], lh[-1], lh[:, 0], lh[:, -1]]))
                chis.append(nc - (nh - len(edge - {0})))
            f[key] = float(np.mean(chis) / (k.sum() * MM_PER_PATCH ** 2))

    # Q: permutation-controlled peripheral depth preference
    host = np.isin(lab, [1, 4, 6, 8])
    Hc = (code == 3) & host
    if Hc.sum() >= 30:
        dep = ndimage.distance_transform_edt(~G(Hc))[r0, c0] * MM_PER_PATCH
        idx = np.flatnonzero(es)
        rng = np.random.default_rng(2)
        for key, s_ in (("R5.Q01", 3), ("R5.Q02", 1)):
            lbl = st[idx] == s_
            if lbl.sum() >= 30:
                f[key] = float(dep[idx[lbl]].mean() - np.mean([dep[idx[rng.permutation(lbl)]].mean() for _ in range(10)]))
    return f


def compute_round_r6(rc, lab, pstr, st, code, mods, adjust=True) -> dict[str, float]:
    shp = (int(rc[:, 0].max()) + 1, int(rc[:, 1].max()) + 1)
    r0, c0 = rc[:, 0], rc[:, 1]

    def G(v, fill=False, dtype=bool):
        g = np.full(shp, fill, dtype)
        g[r0, c0] = v
        return g

    f: dict[str, float] = {}
    tissue = lab != 2
    region = np.isin(code, [1, 2, 4])
    E = region & (lab == 9)
    S = (lab == 8) & np.isin(code, [1, 2, 3, 4])
    f["n_region"] = int(region.sum())
    if E.sum() < 100:
        return f

    ep = _residualize_epithelial(mods["M3"], E, pstr, adjust)
    si, sa = mods["M1"].astype(float), mods["M2"].astype(float)
    es = region & tissue & np.isin(st, [1, 3])
    ss = np.isin(code, [1, 2, 3, 4]) & tissue & np.isin(st, [0, 2])
    if es.sum() < 50:
        return f

    TIS, ESg = G(tissue), G(es)
    Mg = {3: G(es & (st == 3)), 1: G(es & (st == 1)), 2: G(ss & (st == 2))}
    dom_of = {3: es, 1: es, 2: ss}
    labs = {s_: ndimage.label(Mg[s_], structure=SQ) for s_ in Mg}
    dist = {s_: (ndimage.distance_transform_edt(~Mg[s_])[r0, c0] if Mg[s_].sum() >= 10 else None) for s_ in Mg}

    # A01–04 / B01–04 / C01–04: small-island, desert, Fano, singleton fractions
    for s_, fam in ((3, "A"), (1, "B"), (2, "C")):
        L, nl = labs[s_]
        dom = dom_of[s_]
        if Mg[s_].sum() < 10 or nl < 1:
            continue
        sz = np.bincount(L.ravel())[1:]
        f[f"R6.{fam}01"] = float(sz[sz <= 3].sum() / sz.sum())
        f[f"R6.{fam}02"] = float((dist[s_][dom] > 3).mean())
        f[f"R6.{fam}03"] = _quadrat_fano(r0, c0, dom, st == s_, 4, 4)
        f[f"R6.{fam}04"] = float((sz == 1).sum() / sz.sum())

    # A05–12: Cell-cycle island spacing & dispersion (R6.A07 = tissue-geodesic merge_scale)
    M3 = Mg[3]
    L3, n3 = labs[3]
    if M3.sum() >= 30:
        f["R6.A05"] = float((dist[3][es] > 5).mean())
        rt = region & tissue
        far = rt & (dist[3] > 3)
        if far.sum() >= 20:
            f["R6.A06"] = float((es & (st == 1))[far].mean())
        f["R6.A07"] = merge_scale(M3, tissue=TIS)
        f["R6.A09"] = _quadrat_fano(r0, c0, es, st == 3, 9, 10)
        sz3 = np.bincount(L3.ravel())[1:]
        f["R6.A11"] = float(n3 / (es.sum() * MM_PER_PATCH ** 2))
        f["R6.A12"] = float(sz3.mean() * MM_PER_PATCH ** 2)
        if n3 >= 5:
            cen = np.array(ndimage.center_of_mass(M3, L3, range(1, n3 + 1))) * MM_PER_PATCH
            dd, _ = cKDTree(cen).query(cen, k=4)
            f["R6.A08"] = float(dd[:, 3].mean())
            nn = dd[:, 1]
            if nn.mean() > 0:
                f["R6.A10"] = float(nn.std() / nn.mean())

    # E: cross-state epithelial distances
    if dist[1] is not None and M3.sum() >= 10:
        f["R6.E01"] = float(dist[1][es & (st == 3)].mean() * MM_PER_PATCH)
    if dist[3] is not None and Mg[1].sum() >= 10:
        f["R6.E02"] = float(dist[3][es & (st == 1)].mean() * MM_PER_PATCH)

    # F: axial Moran correlogram
    I3 = np.where(ESg, M3.astype(float), np.nan)
    v = I3[ESg]
    if ESg.sum() >= 100 and v.std() > 0:
        mi = {h: _moran_axial(I3, h, float(v.mean()), float(v.std())) for h in (1, 4, 9)}
        f["R6.F02"], f["R6.F03"] = mi[4], mi[9]
        if np.isfinite(mi[1]) and mi[1] > 0 and np.isfinite(mi[9]):
            f["R6.F04"] = float(mi[9] / mi[1])

    # G: invasive front minus core differences
    if M3.sum() >= 30:
        sz3_full = np.bincount(L3.ravel())
        small = (sz3_full <= 3)[L3[r0, c0]] & (L3[r0, c0] > 0)
        g_fc: dict[int, tuple[float, float, float]] | None = {}
        for c_ in (1, 2):
            d_ = es & (code == c_)
            m_ = d_ & (st == 3)
            if d_.sum() < 30 or m_.sum() < 15:
                g_fc = None
                break
            g_fc[c_] = (merge_scale(G(m_)), float(small[m_].mean()), float((dist[3][d_] > 3).mean()))
        if g_fc is not None:
            for i, key in enumerate(("R6.G01", "R6.G02", "R6.G03")):
                if np.isfinite(g_fc[1][i]) and np.isfinite(g_fc[2][i]):
                    f[key] = float(g_fc[2][i] - g_fc[1][i])

    # H: singletons vs large islands microenvironmental contrast
    if n3 >= 3:
        szp = np.bincount(L3.ravel())[L3]
        single = M3 & (szp == 1)
        big = M3 & (szp >= 10)
        Fe = G(np.where(E, ep, np.nan), np.nan, float)
        a, b = Fe[single], Fe[big]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        sd = float(np.nanstd(ep[E]))
        if len(a) >= 5 and len(b) >= 10 and sd > 0:
            f["R6.H01"] = float((a.mean() - b.mean()) / sd)
        Sg = G(S)
        ns_ = ndimage.binary_dilation(single, SQ) & Sg
        nb_ = ndimage.binary_dilation(big, SQ) & (~big) & Sg
        for key, val in (("R6.H02", si), ("R6.H03", sa)):
            Fv = G(np.where(S, val, np.nan), np.nan, float)
            a, b = Fv[ns_], Fv[nb_]
            a, b = a[np.isfinite(a)], b[np.isfinite(b)]
            sd = float(np.nanstd(val[S]))
            if len(a) >= 5 and len(b) >= 10 and sd > 0:
                f[key] = float((a.mean() - b.mean()) / sd)

    # I/K/L: perimeter-area scaling, log2 island-size entropy, island-size Gini
    for s_, i in ((3, 1), (1, 2), (2, 3)):
        L, nl = labs[s_]
        if nl < 5:
            continue
        sz = np.bincount(L.ravel())[1:]
        h = np.bincount(np.floor(np.log2(sz)).astype(int)) / nl
        h = h[h > 0]
        f[f"R6.K0{i}"] = float(-(h * np.log(h)).sum())
        f[f"R6.L0{i}"] = _gini(sz)
        Mk = Mg[s_]
        P_ = np.pad(Mk, 1)
        exp_ = (4 - (P_[:-2, 1:-1].astype(int) + P_[2:, 1:-1] + P_[1:-1, :-2] + P_[1:-1, 2:])) * Mk
        per = ndimage.sum(exp_, L, range(1, nl + 1))
        k = sz >= 2
        if k.sum() >= 5 and len(np.unique(sz[k])) >= 3:
            f[f"R6.I0{i}"] = float(np.polyfit(np.log(sz[k]), np.log(per[k]), 1)[0])
    return f


def compute_pathtopo_features(
    rc: np.ndarray,
    tissue_labels: np.ndarray,
    tissue_proba: np.ndarray,
    states: np.ndarray,
    compartment_code: np.ndarray,
    module_matrix: np.ndarray,
    *,
    rounds: Sequence[str] = ("r1", "r2", "r3", "r4", "r5", "r6"),
    retained_ids: Sequence[str] | None = None,
    adjust_admixture: bool = True,
) -> dict[str, float]:
    """Compute PathTopo spatial architecture indicators for one whole-slide image.

    Parameters
    ----------
    rc : np.ndarray (N, 2)
        Integer `(row, col)` coordinates on the 112-um grid.
    tissue_labels : np.ndarray (N,)
        1-based Kather tissue class IDs (DEB already replaced).
    tissue_proba : np.ndarray (N, 9)
        9-class tissue probabilities (`ADI..TUM`); stromal admixture is `STR + LYM`.
    states : np.ndarray (N,)
        Pathway state IDs (`0..3`).
    compartment_code : np.ndarray (N,)
        Compartment codes (`0..4`) from `delineate_compartments`.
    module_matrix : np.ndarray (N, 7)
        Module scores `M1..M7` from `aggregate_pathway_modules`.
    retained_ids : Sequence[str] | None
        If provided (e.g., the 178 retained indicator IDs), returns an ordered dict
        containing exactly those keys (filling unavailable indicators with `NaN`).
    """
    pstr = (tissue_proba[:, 7] + tissue_proba[:, 3]).astype(np.float64)
    mods = {"M1": module_matrix[:, 0], "M2": module_matrix[:, 1], "M3": module_matrix[:, 2]}
    st_int = states.astype(int)

    dispatch = {
        "r1": lambda: compute_round_r1(rc, tissue_labels, pstr, st_int, compartment_code, mods, adjust=adjust_admixture),
        "r2": lambda: compute_round_r2(rc, tissue_labels, pstr, st_int, compartment_code, mods, adjust=adjust_admixture),
        "r3": lambda: compute_round_r3(rc, tissue_labels, pstr, st_int, compartment_code, tissue_proba, mods, adjust=adjust_admixture),
        "r4": lambda: compute_round_r4(rc, tissue_labels, pstr, st_int, compartment_code, mods, adjust=adjust_admixture),
        "r5": lambda: compute_round_r5(rc, tissue_labels, pstr, st_int, compartment_code, mods, adjust=adjust_admixture),
        "r6": lambda: compute_round_r6(rc, tissue_labels, pstr, st_int, compartment_code, mods, adjust=adjust_admixture),
    }

    raw: dict[str, float] = {}
    for rnd in rounds:
        key = rnd.lower()
        if key not in dispatch:
            raise ValueError(f"Unknown indicator round: {rnd}")
        raw.update(dispatch[key]())

    if retained_ids is not None:
        return {fid: float(raw.get(fid, np.nan)) for fid in retained_ids}
    return raw


def aggregate_patient_features(
    slide_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    patient_col: str = "patient_id",
    weight_col: str = "n_region",
) -> pd.DataFrame:
    """Aggregate multi-slide patient features by tumour-region area-weighted averaging."""
    rows = []
    for pid, grp in slide_df.groupby(patient_col, sort=True):
        w = grp[weight_col].fillna(0.0).to_numpy(dtype=float) + 1e-9
        rec: dict[str, object] = {patient_col: pid, "n_slides": int(len(grp))}
        for col in feature_cols:
            vals = grp[col].to_numpy(dtype=float)
            ok = np.isfinite(vals)
            rec[col] = float(np.average(vals[ok], weights=w[ok])) if ok.any() else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def compute_pathtopo_index(
    cohort_df: pd.DataFrame,
    *,
    cohort_col: str | None = None,
    indicators: Sequence[str] = PROGNOSTIC_12_ORDER,
    directions: Mapping[str, int] = PROGNOSTIC_12_DIRECTIONS,
) -> pd.Series:
    """Compute the equal-weighted, direction-aligned PathTopo index within each cohort.

    Each of the 12 stage-independent prognostic indicators is z-standardized within
    the cohort, multiplied by its pre-specified risk sign (`+1` or `-1`), averaged
    across the 12 indicators (missing values imputed to 0 after z-scoring), and
    re-standardized within the cohort so 1 unit equals 1 cohort s.d.
    """
    missing_cols = [c for c in indicators if c not in cohort_df.columns]
    if missing_cols:
        raise KeyError(f"Missing required PathTopo indicators: {missing_cols}")

    out = pd.Series(np.nan, index=cohort_df.index, name="pathtopo_index", dtype=float)
    groups = [(None, cohort_df)] if cohort_col is None else list(cohort_df.groupby(cohort_col, sort=False))
    for _, grp in groups:
        if len(grp) < 2:
            raise ValueError("Computing a within-cohort z-standardized PathTopo index requires >= 2 patients per cohort.")
        z_sum = np.zeros(len(grp), dtype=float)
        for fid in indicators:
            s = grp[fid].astype(float)
            sd = float(s.std(ddof=1))
            z = ((s - float(s.mean())) / sd).fillna(0.0) if (np.isfinite(sd) and sd > 0) else pd.Series(0.0, index=grp.index)
            z_sum += z.to_numpy() * float(directions[fid])
        raw_idx = z_sum / float(len(indicators))
        raw_sd = float(np.std(raw_idx, ddof=1))
        out.loc[grp.index] = (raw_idx - float(np.mean(raw_idx))) / raw_sd if raw_sd > 0 else 0.0
    return out


def plot_pathtopo_overview(
    rc: np.ndarray,
    tissue_labels: np.ndarray,
    compartment_code: np.ndarray,
    states: np.ndarray,
    peri_island_zones: Mapping[str, np.ndarray],
    output_png: str | Path,
    *,
    slide_name: str = "",
    qc_summary: Mapping[str, object] | None = None,
    dpi: int = 300,
) -> Path:
    """Render a clean 4-panel whole-slide architectural overview (tissue, compartments, states, peri-island zones)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch

    shp = (int(rc[:, 0].max()) + 1, int(rc[:, 1].max()) + 1)
    r0, c0 = rc[:, 0], rc[:, 1]
    bg = np.array(to_rgb("#F8FAFC"))

    def _canvas() -> np.ndarray:
        img = np.empty(shp + (3,), dtype=float)
        img[:, :] = bg
        return img

    # 1. Tissue classes (calm editorial tones)
    tissue_palette = {
        1: "#F4E3B2",  # ADI
        2: "#F8FAFC",  # BACK
        3: "#C7B8E6",  # DEB (replaced)
        4: "#5FA6D6",  # LYM
        5: "#A8DADC",  # MUC
        6: "#C9B09A",  # MUS
        7: "#8FC9A3",  # NORM
        8: "#E8B4B8",  # STR
        9: "#C9545A",  # TUM
    }
    img_tissue = _canvas()
    for cid, hex_col in tissue_palette.items():
        m = tissue_labels == cid
        if m.any():
            img_tissue[r0[m], c0[m]] = to_rgb(hex_col)

    # 2. Compartments
    comp_palette = {
        0: "#DCE3EC",
        1: "#4B74B8",
        2: "#D4656A",
        3: "#E39B4B",
        4: "#94A3B8",
    }
    img_comp = _canvas()
    for cid, hex_col in comp_palette.items():
        m = compartment_code == cid
        if m.any():
            img_comp[r0[m], c0[m]] = to_rgb(hex_col)

    # 3. Four pathway states
    state_palette = {
        3: "#4B74B8",  # Cell-cycle
        1: "#E39B4B",  # Metabolic-stress
        2: "#3B9C8B",  # Inflammatory-EMT
        0: "#A4B0BE",  # Low-activity
    }
    img_state = _canvas()
    for sid, hex_col in state_palette.items():
        m = states == sid
        if m.any():
            img_state[r0[m], c0[m]] = to_rgb(hex_col)

    # 4. Cell-cycle islands & peri-island zones
    img_zone = _canvas()
    img_zone[r0, c0] = to_rgb("#E2E8F0")
    for zkey, hex_col in (
        ("OP", "#94BCE3"),  # Outer periphery
        ("OB", "#8874C4"),  # Inter-island stroma
        ("IE", "#4B74B8"),  # Island edge
        ("II", "#1E3A5F"),  # Island interior
    ):
        m = peri_island_zones.get(zkey)
        if m is not None and m.any():
            img_zone[r0[m], c0[m]] = to_rgb(hex_col)

    # Crop display window to main tissue components (>= 10 tiles) to avoid stray 1-tile edge specks
    occ = np.zeros(shp, dtype=bool)
    occ[r0, c0] = True
    cc_lab, n_cc = ndimage.label(ndimage.binary_dilation(occ, structure=SQ), structure=SQ)
    cc_sizes = np.bincount(cc_lab.ravel()) if n_cc else np.array([0])
    keep_cc = np.flatnonzero((np.arange(len(cc_sizes)) > 0) & (cc_sizes >= 10))
    view_mask = (occ & np.isin(cc_lab, keep_cc)) if len(keep_cc) else occ
    vr, vc = np.where(view_mask)
    pad = 3
    r_lo, r_hi = max(int(vr.min()) - pad, 0), min(int(vr.max()) + pad + 1, shp[0])
    c_lo, c_hi = max(int(vc.min()) - pad, 0), min(int(vc.max()) + pad + 1, shp[1])

    img_tissue = img_tissue[r_lo:r_hi, c_lo:c_hi]
    img_comp = img_comp[r_lo:r_hi, c_lo:c_hi]
    img_state = img_state[r_lo:r_hi, c_lo:c_hi]
    img_zone = img_zone[r_lo:r_hi, c_lo:c_hi]

    crop_h, crop_w = img_tissue.shape[:2]
    aspect = crop_h / max(crop_w, 1)
    panel_w = 3.1
    fig_h = max(3.9, min(6.2, panel_w * aspect + 1.45))
    fig, axes = plt.subplots(1, 4, figsize=(13.6, fig_h), facecolor="white")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.19, wspace=0.08)

    panels = [
        ("a  Tissue classes (UNI2-h probe)", img_tissue, [
            Patch(fc=tissue_palette[9], label="TUM"),
            Patch(fc=tissue_palette[8], label="STR"),
            Patch(fc=tissue_palette[5], label="MUC"),
            Patch(fc=tissue_palette[4], label="LYM"),
            Patch(fc=tissue_palette[6], label="MUS"),
            Patch(fc=tissue_palette[1], label="ADI"),
            Patch(fc=tissue_palette[7], label="NORM"),
        ]),
        ("b  Tumour compartments & QC", img_comp, [
            Patch(fc=comp_palette[1], label="Core"),
            Patch(fc=comp_palette[2], label="Margin (inner)"),
            Patch(fc=comp_palette[3], label="Margin (rim)"),
            Patch(fc=comp_palette[4], label="Luminal band"),
            Patch(fc=comp_palette[0], label="Other"),
        ]),
        ("c  Four pathway states (K = 4)", img_state, [
            Patch(fc=state_palette[3], label="Cell-cycle"),
            Patch(fc=state_palette[1], label="Metab.-stress"),
            Patch(fc=state_palette[2], label="Inflam.-EMT"),
            Patch(fc=state_palette[0], label="Low-activity"),
        ]),
        ("d  Cell-cycle peri-island zones", img_zone, [
            Patch(fc="#1E3A5F", label="Island interior"),
            Patch(fc="#4B74B8", label="Island edge"),
            Patch(fc="#8874C4", label="Inter-island"),
            Patch(fc="#94BCE3", label="Periphery"),
        ]),
    ]

    for idx_ax, (ax, (title, img, handles)) in enumerate(zip(axes, panels)):
        ax.imshow(img, interpolation="nearest")
        ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold", color="#0F172A", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.7)
        if idx_ax == 0 and crop_w >= 14:
            bar_px = 1.0 / MM_PER_PATCH  # 1 mm in 112-um grid tiles
            x1 = crop_w - 3.0
            x0 = x1 - bar_px
            y0 = crop_h - 3.5
            ax.plot([x0, x1], [y0, y0], color="#0F172A", lw=2.0, solid_capstyle="butt")
            ax.text((x0 + x1) / 2.0, y0 - 1.6, "1 mm", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F172A")
        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.025),
            ncol=2 if len(handles) <= 5 else 4,
            fontsize=7.0,
            frameon=False,
            handlelength=1.0,
            handletextpad=0.32,
            columnspacing=0.65,
        )

    subtitle = f"PathTopo spatial overview: {slide_name}" if slide_name else "PathTopo spatial overview"
    if qc_summary:
        subtitle += (
            f"   |   {qc_summary['n_patches']:,} tiles (112 µm)   ·   "
            f"Core {qc_summary['core']:,}   ·   Margin {qc_summary['margin_total']:,}   ·   "
            f"QC {'PASS' if qc_summary['qc_passed'] else 'FAIL'}"
        )
    fig.suptitle(subtitle, x=0.02, y=0.955, ha="left", fontsize=11, fontweight="bold", color="#0F172A")

    output_png = Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=dpi, facecolor="white")
    plt.close(fig)
    return output_png
