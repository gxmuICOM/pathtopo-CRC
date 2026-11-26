"""Step 01: WSI tiling, UNI2-h feature extraction, 9-class tissue classification, and tumour compartmentalization.

Implements the physical 112-um (224 px at 0.50 um/px) non-overlapping patch grid,
UNI2-h embedding interface, linear tissue-class probe (Kather 9 classes with the
pre-specified DEB -> second-highest-class replacement rule), smoothed tumour-bed
delineation (morphological closing radius = 2 patches, >= 10-patch 8-connected
components, hole filling, geodesic 500-um rim through tissue excluding NORM),
and Immunoscore-style tumour core / invasive margin / luminal band partitioning.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy import ndimage
from scipy.special import softmax
from skimage.graph import MCP_Geometric

# Canonical 1-based tissue classes matching the UNI2-h linear probe (indices 0..8 -> labels 1..9)
TISSUE_CLASSES: tuple[str, ...] = (
    "ADI",   # 1: Adipose
    "BACK",  # 2: Background / glass
    "DEB",   # 3: Debris / necrosis (replaced by second-highest class in downstream compartments)
    "LYM",   # 4: Lymphocytes
    "MUC",   # 5: Mucus
    "MUS",   # 6: Smooth muscle
    "NORM",  # 7: Normal mucosa
    "STR",   # 8: Cancer-associated stroma
    "TUM",   # 9: Colorectal adenocarcinoma epithelium
)
CLASS_TO_ID: dict[str, int] = {name: i + 1 for i, name in enumerate(TISSUE_CLASSES)}
HOST_CLASS_IDS: tuple[int, ...] = (1, 4, 6, 8)  # ADI, LYM, MUS, STR

PATCH_FOV_UM: float = 112.0
TARGET_MPP: float = 0.5
PATCH_PX: int = 224
MIN_TUMOUR_COMPONENT: int = 10
TUMOUR_CLOSE_RADIUS: int = 2
RIM_RADIUS_UM: float = 500.0
INNER_BAND_PATCHES: float = 4.5
MIN_COMPARTMENT_PATCHES: int = 50

COMPARTMENT_NAMES: dict[int, str] = {
    0: "Other tissue",
    1: "Tumour core",
    2: "Invasive margin (inner host-side band)",
    3: "Invasive margin (outer 0.5-mm rim)",
    4: "Luminal-side border band (excluded)",
}

_GY, _GX = np.mgrid[-4:5, -4:5]
_HOST_DISC: np.ndarray = ((_GY ** 2 + _GX ** 2) <= INNER_BAND_PATCHES ** 2).astype(float)


def _disk(radius: int) -> np.ndarray:
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return (x * x + y * y) <= radius * radius


def build_uni2h_encoder(checkpoint_path: str | Path, device: str = "cuda"):
    """Instantiate the UNI2-h ViT-giant/14 pathology foundation encoder via timm.

    Users must obtain UNI2-h weights directly from MahmoodLab under its official
    HuggingFace license; PathTopo does not redistribute foundation-model weights.
    """
    import timm
    import timm.layers
    import torch

    ckpt = Path(checkpoint_path)
    if not ckpt.is_file():
        raise FileNotFoundError(f"UNI2-h checkpoint not found: {ckpt}")

    model = timm.create_model(
        model_name="vit_giant_patch14_224",
        pretrained=False,
        img_size=PATCH_PX,
        patch_size=14,
        depth=24,
        num_heads=24,
        init_values=1e-5,
        embed_dim=1536,
        mlp_ratio=2.66667 * 2,
        num_classes=0,
        no_embed_class=True,
        mlp_layer=timm.layers.SwiGLUPacked,
        act_layer=torch.nn.SiLU,
        reg_tokens=8,
        dynamic_img_size=True,
    )
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def extract_uni2h_features_from_wsi(
    wsi_path: str | Path,
    uni2h_checkpoint: str | Path,
    output_h5: str | Path,
    *,
    target_mpp: float = TARGET_MPP,
    patch_size: int = PATCH_PX,
    min_tissue_fraction: float = 0.5,
    batch_size: int = 128,
    device: str = "cuda",
) -> Path:
    """Tile a whole-slide image onto a 112-um grid and extract 1,536-d UNI2-h embeddings.

    Parameters
    ----------
    wsi_path : str | Path
        Path to an OpenSlide-compatible whole-slide image (e.g., `.svs`, `.ndpi`, `.mrxs`).
    uni2h_checkpoint : str | Path
        Path to user-supplied UNI2-h `pytorch_model.bin`.
    output_h5 : str | Path
        Destination HDF5 path storing `features`, `coords`, and physical geometry attributes.
    """
    import openslide
    import torch
    from PIL import Image
    from skimage.color import rgb2gray
    from skimage.filters import threshold_otsu

    wsi_path = Path(wsi_path)
    output_h5 = Path(output_h5)
    output_h5.parent.mkdir(parents=True, exist_ok=True)

    slide = openslide.OpenSlide(str(wsi_path))
    width, height = slide.dimensions
    mpp_x = float(slide.properties.get("openslide.mpp-x") or slide.properties.get("aperio.MPP"))
    mpp_y = float(slide.properties.get("openslide.mpp-y") or slide.properties.get("aperio.MPP"))
    if not (np.isfinite(mpp_x) and mpp_x > 0 and np.isfinite(mpp_y) and mpp_y > 0):
        slide.close()
        raise ValueError(f"Slide lacks valid MPP metadata: {wsi_path.name}")

    stride_x = (patch_size * target_mpp) / mpp_x
    stride_y = (patch_size * target_mpp) / mpp_y
    best_level = slide.get_best_level_for_downsample(target_mpp / min(mpp_x, mpp_y))
    ds = float(slide.level_downsamples[best_level])
    read_x = max(1, int(round(stride_x / ds)))
    read_y = max(1, int(round(stride_y / ds)))
    footprint_x = read_x * ds
    footprint_y = read_y * ds

    # Coarse Otsu foreground mask on thumbnail (~32 um/px)
    thumb_ds = max(16.0, 32.0 / min(mpp_x, mpp_y))
    tw = max(1, int(round(width / thumb_ds)))
    th = max(1, int(round(height / thumb_ds)))
    thumb_rgb = np.asarray(slide.get_thumbnail((tw, th)).convert("RGB"))
    gray = rgb2gray(thumb_rgb)
    thresh = threshold_otsu(gray)
    tissue_mask = gray < thresh
    sx = width / tissue_mask.shape[1]
    sy = height / tissue_mask.shape[0]

    coords_list = []
    tf_list = []
    nx = int(width // stride_x)
    ny = int(height // stride_y)
    for iy in range(ny):
        y0 = int(round(iy * stride_y))
        my0 = max(0, int(np.floor(y0 / sy)))
        my1 = min(tissue_mask.shape[0], int(np.ceil((y0 + footprint_y) / sy)))
        for ix in range(nx):
            x0 = int(round(ix * stride_x))
            mx0 = max(0, int(np.floor(x0 / sx)))
            mx1 = min(tissue_mask.shape[1], int(np.ceil((x0 + footprint_x) / sx)))
            frac = float(tissue_mask[my0:my1, mx0:mx1].mean()) if (my1 > my0 and mx1 > mx0) else 0.0
            if frac >= min_tissue_fraction:
                coords_list.append((x0, y0))
                tf_list.append(frac)

    if not coords_list:
        slide.close()
        raise RuntimeError(f"No foreground tissue patches found in {wsi_path.name}")

    coords = np.asarray(coords_list, dtype=np.int64)
    tissue_frac = np.asarray(tf_list, dtype=np.float32)

    encoder = build_uni2h_encoder(uni2h_checkpoint, device=device)
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

    n_patches = len(coords)
    features = np.empty((1, n_patches, 1536), dtype=np.float32)
    use_amp = device.startswith("cuda") and torch.cuda.is_available()
    for start in range(0, n_patches, batch_size):
        end = min(start + batch_size, n_patches)
        batch_imgs = []
        for x0, y0 in coords[start:end]:
            im = slide.read_region((int(x0), int(y0)), best_level, (read_x, read_y)).convert("RGB")
            im = im.resize((patch_size, patch_size), Image.Resampling.BILINEAR)
            arr = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
            batch_imgs.append((arr - mean) / std)
        tensor = torch.from_numpy(np.stack(batch_imgs, axis=0)).to(device)
        with torch.inference_mode():
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    emb = encoder(tensor)
            else:
                emb = encoder(tensor)
        features[0, start:end] = emb.detach().float().cpu().numpy()
    slide.close()

    ckpt_sha = hashlib.sha256(Path(uni2h_checkpoint).read_bytes()).hexdigest()
    with h5py.File(output_h5, "w") as fh:
        fh.create_dataset(
            "features",
            data=features,
            dtype="float32",
            chunks=(1, min(n_patches, 64), 1536),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
        )
        fh.create_dataset("coords", data=coords[np.newaxis, :, :], dtype="int64", compression="gzip")
        fh.create_dataset("tissue_fraction", data=tissue_frac, dtype="float32", compression="gzip")
        fh.attrs["slide_name"] = wsi_path.stem
        fh.attrs["svs_filename"] = wsi_path.name
        fh.attrs["level0_width"] = width
        fh.attrs["level0_height"] = height
        fh.attrs["level0_mpp_x"] = mpp_x
        fh.attrs["level0_mpp_y"] = mpp_y
        fh.attrs["level0_read_footprint_x"] = float(footprint_x)
        fh.attrs["level0_read_footprint_y"] = float(footprint_y)
        fh.attrs["level0_stride_x"] = float(stride_x)
        fh.attrs["level0_stride_y"] = float(stride_y)
        fh.attrs["target_mpp"] = float(target_mpp)
        fh.attrs["target_patch_size"] = int(patch_size)
        fh.attrs["target_physical_patch_um"] = float(patch_size * target_mpp)
        fh.attrs["feature_dim"] = 1536
        fh.attrs["accepted_patches"] = n_patches
        fh.attrs["extraction_complete"] = True
        fh.attrs["model_checkpoint_sha256"] = ckpt_sha
    return output_h5


def load_uni2h_features_h5(h5_path: str | Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load UNI2-h 1,536-d patch embeddings and patch-centre coordinates in micrometres.

    Supports both `(1, N, 1536)` and `(N, 1536)` feature datasets, deriving patch
    centres from `coords_center_um` when present or from `(coords + footprint/2) * mpp`.
    """
    h5_path = Path(h5_path)
    with h5py.File(h5_path, "r") as fh:
        raw_feat = fh["features"]
        features = (raw_feat[0] if raw_feat.ndim == 3 and raw_feat.shape[0] == 1 else raw_feat[:]).astype(np.float32)

        if "coords_center_um" in fh:
            coords_um = fh["coords_center_um"][:].astype(np.float64)
        else:
            raw_coords = fh["coords"]
            xy_px = (raw_coords[0] if raw_coords.ndim == 3 and raw_coords.shape[0] == 1 else raw_coords[:]).astype(np.float64)
            mpp = np.array([float(fh.attrs["level0_mpp_x"]), float(fh.attrs["level0_mpp_y"])], dtype=np.float64)
            wh = np.array([float(fh.attrs["level0_read_footprint_x"]), float(fh.attrs["level0_read_footprint_y"])], dtype=np.float64)
            coords_um = (xy_px + wh / 2.0) * mpp

        meta: dict[str, Any] = {
            "slide_name": str(fh.attrs.get("slide_name", h5_path.stem)),
            "target_physical_patch_um": float(fh.attrs.get("target_physical_patch_um", PATCH_FOV_UM)),
            "feature_dim": int(features.shape[1]),
            "n_patches": int(len(features)),
        }
        for key in ("level0_mpp_x", "level0_mpp_y", "level0_width", "level0_height", "target_mpp"):
            if key in fh.attrs:
                meta[key] = float(fh.attrs[key]) if "mpp" in key else int(fh.attrs[key])

    if features.ndim != 2 or features.shape[1] != 1536:
        raise ValueError(f"Expected (N, 1536) UNI2-h features, got {features.shape}")
    if coords_um.shape != (len(features), 2):
        raise ValueError(f"Coordinate shape mismatch: {coords_um.shape} vs N={len(features)}")
    if not (np.isfinite(features).all() and np.isfinite(coords_um).all()):
        raise ValueError("Non-finite values found in features or coordinates.")
    if len(np.unique(coords_um, axis=0)) != len(features):
        raise ValueError("Duplicate patch coordinates detected; supply one slide per file.")
    return features, coords_um, meta


def classify_tissue_patches(
    features: np.ndarray,
    probe_weights_path: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict 9-class Kather tissue labels from UNI2-h embeddings using exact multinomial logistic weights.

    Applies the pre-specified PathTopo debris replacement rule: tiles initially
    classified as DEB (class 3) are reassigned to their second most probable class.

    Returns
    -------
    labels : np.ndarray (N,), uint8
        Final 1-based tissue class IDs (1..9, with DEB replaced).
    raw_labels : np.ndarray (N,), uint8
        Unmodified 1-based argmax class IDs (1..9).
    probabilities : np.ndarray (N, 9), float32
        Class probabilities in canonical order `TISSUE_CLASSES`.
    """
    weights = np.load(probe_weights_path)
    coef = weights["coef"].astype(np.float64)
    intercept = weights["intercept"].astype(np.float64)
    classes = weights["classes"].astype(int)
    if not np.array_equal(classes, np.arange(1, 10)):
        raise ValueError(f"Unexpected tissue probe classes: {classes}")

    logits = features.astype(np.float64) @ coef.T + intercept
    probs_f64 = softmax(logits, axis=1)
    raw_labels = (probs_f64.argmax(axis=1) + 1).astype(np.uint8)

    # Pre-specified DEB (class 3, index 2) replacement with second-highest-probability class
    adjusted = probs_f64.copy()
    adjusted[raw_labels == 3, 2] = -1.0
    labels = (adjusted.argmax(axis=1) + 1).astype(np.uint8)
    return labels, raw_labels, probs_f64.astype(np.float32)


def delineate_tumour_bed(
    tissue_names: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    grid_shape: tuple[int, int],
    *,
    close_radius: int = TUMOUR_CLOSE_RADIUS,
    min_component: int = MIN_TUMOUR_COMPONENT,
    rim_um: float = RIM_RADIUS_UM,
    fov_um: float = PATCH_FOV_UM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Delineate the smoothed tumour region and geodesic 0.5-mm peritumoural rim.

    Rules:
      - Tumour region: TUM patches -> morphological closing (disk radius = `close_radius`)
        -> 8-connected components >= `min_component` patches -> interior holes filled.
      - Peritumoural rim: non-BACK, non-NORM tissue tiles within `rim_um` geodesic
        distance (through tissue only, never across glass) of the tumour region.
    """
    tissue_grid = np.zeros(grid_shape, dtype=bool)
    tissue_grid[gy, gx] = tissue_names != "BACK"

    tum_grid = np.zeros(grid_shape, dtype=bool)
    tum_grid[gy, gx] = tissue_names == "TUM"

    smoothed = tum_grid
    if close_radius > 0:
        pad = close_radius + 1
        padded = np.pad(tum_grid, pad)
        smoothed = ndimage.binary_closing(padded, structure=_disk(close_radius))[pad:-pad, pad:-pad] | tum_grid

    comp_lab, _ = ndimage.label(smoothed, structure=np.ones((3, 3), dtype=bool))
    comp_sizes = np.bincount(comp_lab.ravel())
    keep = comp_sizes >= min_component
    keep[0] = False
    tumour_region = ndimage.binary_fill_holes(keep[comp_lab])

    bed_code = np.zeros(len(tissue_names), dtype=np.int8)
    bed_code[tumour_region[gy, gx]] = 1
    if tumour_region.any():
        cost = np.where(tissue_grid | tumour_region, 1.0, np.inf)
        mcp = MCP_Geometric(cost)
        dist_grid, _ = mcp.find_costs(np.argwhere(tumour_region))
        rim_grid = (dist_grid * fov_um <= rim_um) & (~tumour_region) & tissue_grid
        bed_code[rim_grid[gy, gx] & (tissue_names != "NORM")] = 2

    bed_mask = np.zeros(grid_shape, dtype=bool)
    bed_mask[gy[bed_code > 0], gx[bed_code > 0]] = True
    return bed_code, tumour_region, bed_mask | tumour_region


def delineate_compartments(
    coords_um: np.ndarray,
    tissue_labels: np.ndarray,
    *,
    fov_um: float = PATCH_FOV_UM,
    close_radius: int = TUMOUR_CLOSE_RADIUS,
    min_patches: int = MIN_COMPARTMENT_PATCHES,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int], dict[str, Any]]:
    """Partition a slide into tumour core, invasive margin (inner + outer), and luminal band.

    Compartment codes (matching the manuscript):
      0 : outside tumour bed
      1 : tumour core (tumour region > 0.5 mm inward from region border)
      2 : invasive margin, inner band (within 0.5 mm of border, >= 50% host tissue outside)
      3 : invasive margin, outer rim (non-NORM tissue within 0.5 mm geodesic outside region)
      4 : luminal-side border band (within 0.5 mm of border, < 50% host tissue outside)

    Objective spatial QC passes when `core >= min_patches` and `(margin_in + margin_out) >= min_patches`.
    """
    rc = np.rint((coords_um - coords_um.min(axis=0)) / fov_um).astype(int)[:, ::-1]
    grid_shape = (int(rc[:, 0].max()) + 1, int(rc[:, 1].max()) + 1)
    gy, gx = rc[:, 0], rc[:, 1]

    class_arr = np.asarray(TISSUE_CLASSES)
    tissue_names = class_arr[tissue_labels - 1]
    bed_code, region, _ = delineate_tumour_bed(
        tissue_names, gx, gy, grid_shape, close_radius=close_radius, fov_um=fov_um
    )

    code = np.zeros(len(tissue_labels), dtype=np.uint8)
    if region.any():
        label_grid = np.zeros(grid_shape, dtype=np.uint8)
        label_grid[gy, gx] = tissue_labels
        dist_in = ndimage.distance_transform_edt(region)
        inner_band = region & (dist_in <= INNER_BAND_PATCHES)

        outside = ~region
        host_outside = outside & np.isin(label_grid, HOST_CLASS_IDS)
        host_count = ndimage.convolve(host_outside.astype(float), _HOST_DISC, mode="constant", cval=0.0)
        outside_count = ndimage.convolve(outside.astype(float), _HOST_DISC, mode="constant", cval=1.0)
        is_host_side = host_count >= 0.5 * np.maximum(outside_count, 1.0)

        comp_grid = np.zeros(grid_shape, dtype=np.uint8)
        comp_grid[region & ~inner_band] = 1
        comp_grid[inner_band & is_host_side] = 2
        comp_grid[inner_band & ~is_host_side] = 4

        code = comp_grid[gy, gx].copy()
        code[bed_code == 2] = 3

    counts = {k: int((code == k).sum()) for k in range(5)}
    margin_total = counts[2] + counts[3]
    qc = {
        "n_patches": int(len(tissue_labels)),
        "core": counts[1],
        "margin_in": counts[2],
        "margin_out": counts[3],
        "margin_total": margin_total,
        "band_luminal": counts[4],
        "other_tissue": counts[0],
        "tumour_region": counts[1] + counts[2] + counts[4],
        "host_side_fraction": counts[2] / max(counts[2] + counts[4], 1),
        "qc_passed": bool((counts[1] >= min_patches) and (margin_total >= min_patches)),
    }
    return code, rc, grid_shape, qc
