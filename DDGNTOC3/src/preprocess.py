from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from sklearn.cluster import KMeans

from .rpca import rpca_alm


@dataclass
class PreprocessBundle:
    """Statistics estimated on Well A only (training well)."""

    log_cols: list[str]
    depth_col: str
    toc_col: str
    min_logs: np.ndarray
    max_logs: np.ndarray
    mu_bg: float
    q_alpha: float
    median_step: float
    beta_L: float
    beta_U: float
    meta: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_cols": self.log_cols,
            "depth_col": self.depth_col,
            "toc_col": self.toc_col,
            "min_logs": self.min_logs.tolist(),
            "max_logs": self.max_logs.tolist(),
            "mu_bg": self.mu_bg,
            "q_alpha": self.q_alpha,
            "median_step": self.median_step,
            "beta_L": self.beta_L,
            "beta_U": self.beta_U,
            "meta": self.meta,
        }


def _sort_by_depth(df: pd.DataFrame, depth_col: str) -> pd.DataFrame:
    return df.sort_values(depth_col).reset_index(drop=True)


def _detect_outliers_kmeans(logs: np.ndarray, n_clusters: int, z_thr: float) -> np.ndarray:
    n = logs.shape[0]
    if n < n_clusters + 2:
        return np.zeros(n, dtype=bool)
    km = KMeans(n_clusters=n_clusters, n_init="auto", random_state=0)
    labels = km.fit_predict(logs)
    centers = km.cluster_centers_
    dist = np.linalg.norm(logs - centers[labels], axis=1)
    med = np.median(dist)
    mad = np.median(np.abs(dist - med)) + 1e-12
    z = 0.6745 * (dist - med) / mad
    return np.abs(z) > z_thr


def _interpolate_along_depth(depth: np.ndarray, values: np.ndarray, kind: str) -> np.ndarray:
    out = values.copy().astype(np.float64)
    n, p = out.shape
    order = np.argsort(depth)
    depth_s = depth[order]
    for j in range(p):
        col = out[order, j]
        mask = np.isfinite(col)
        if mask.sum() < 2:
            continue
        d_good = depth_s[mask]
        v_good = col[mask]
        k = kind
        if k == "cubic" and len(d_good) < 4:
            k = "linear"
        f = interp1d(d_good, v_good, kind=k, bounds_error=False, fill_value="extrapolate")
        col_imp = f(depth_s)
        bad = ~np.isfinite(col)
        col[bad] = col_imp[bad]
        out[order, j] = col
    return out


def build_preprocess_bundle_well_a(
    df_a: pd.DataFrame,
    log_cols: list[str],
    depth_col: str,
    toc_col: str,
    cfg: Mapping[str, Any],
) -> PreprocessBundle:
    pc = cfg["preprocess"]
    logs = df_a[log_cols].to_numpy(dtype=np.float64)
    min_logs = np.nanmin(logs, axis=0)
    max_logs = np.nanmax(logs, axis=0)

    toc = df_a[toc_col].to_numpy(dtype=np.float64)
    mu_bg = float(np.median(toc[toc <= np.median(toc)]))
    alpha = float(pc.get("toc_alpha", 0.95))
    q_alpha = float(np.quantile(toc, alpha))

    steps = np.diff(df_a[depth_col].to_numpy(dtype=np.float64))
    median_step = float(np.median(np.abs(steps[np.isfinite(steps)]))) or 0.125

    denom = max(q_alpha - mu_bg, 1e-8)
    toc_n = np.clip(
        np.where(toc >= q_alpha, 1.0, (toc - mu_bg) / denom),
        0.0,
        1.0,
    )
    d_tn = np.diff(toc_n)
    d_tn = d_tn[np.isfinite(d_tn)]
    beta_L = float(np.quantile(d_tn, 0.05))
    beta_U = float(np.quantile(d_tn, 0.95))

    meta = {
        "outlier_kmeans_clusters": int(pc.get("outlier_kmeans_clusters", 5)),
        "outlier_zscore_threshold": float(pc.get("outlier_zscore_threshold", 3.0)),
        "toc_alpha": alpha,
    }
    return PreprocessBundle(
        log_cols=list(log_cols),
        depth_col=depth_col,
        toc_col=toc_col,
        min_logs=min_logs,
        max_logs=max_logs,
        mu_bg=mu_bg,
        q_alpha=q_alpha,
        median_step=median_step,
        beta_L=beta_L,
        beta_U=beta_U,
        meta=meta,
    )


def apply_preprocessing_pipeline(
    df: pd.DataFrame,
    bundle: PreprocessBundle,
    cfg: Mapping[str, Any],
    *,
    do_rpca: bool = True,
    do_interpolation: bool = True,
    do_outlier: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    pc = cfg["preprocess"]
    depth_col = bundle.depth_col
    log_cols = bundle.log_cols
    toc_col = bundle.toc_col

    df = _sort_by_depth(df, depth_col)
    depth = df[depth_col].to_numpy(dtype=np.float64)
    logs = df[log_cols].to_numpy(dtype=np.float64)
    toc = df[toc_col].to_numpy(dtype=np.float64)

    info: dict[str, Any] = {"n_outliers": 0}

    if do_outlier:
        mask = _detect_outliers_kmeans(
            logs,
            n_clusters=int(pc.get("outlier_kmeans_clusters", 5)),
            z_thr=float(pc.get("outlier_zscore_threshold", 3.0)),
        )
        info["n_outliers"] = int(mask.sum())
        logs = logs.copy()
        logs[mask, :] = np.nan

    if do_interpolation:
        kind = str(pc.get("interp_kind", "cubic"))
        logs = _interpolate_along_depth(depth, logs, kind=kind)
    else:
        logs_df = pd.DataFrame(logs, columns=log_cols)
        logs = logs_df.ffill().bfill().to_numpy(dtype=np.float64)

    if do_rpca:
        lam = pc.get("rpca_lambda", None)
        lam_f = float(lam) if lam is not None else None
        L, _S = rpca_alm(
            logs,
            lam=lam_f,
            max_iter=int(pc.get("rpca_max_iter", 50)),
            tol=float(pc.get("rpca_tol", 1e-6)),
        )
        logs = L

    span = np.maximum(bundle.max_logs - bundle.min_logs, 1e-8)
    logs_mm = (logs - bundle.min_logs) / span
    logs_mm = np.clip(logs_mm, 0.0, 1.0)

    mu_bg = bundle.mu_bg
    q_a = bundle.q_alpha
    denom = max(q_a - mu_bg, 1e-8)
    toc_n = np.empty_like(toc, dtype=np.float64)
    for i, v in enumerate(toc):
        toc_n[i] = 1.0 if v >= q_a else (v - mu_bg) / denom
    toc_n = np.clip(toc_n, 0.0, 1.0)

    out = df.copy()
    for j, c in enumerate(log_cols):
        out[c] = logs_mm[:, j]
    out["TOC_raw"] = toc
    out["TOC_norm"] = toc_n
    return out, info


def inverse_toc_norm(toc_norm: np.ndarray, bundle: PreprocessBundle) -> np.ndarray:
    mu_bg = bundle.mu_bg
    q_a = bundle.q_alpha
    denom = max(q_a - mu_bg, 1e-8)
    y = np.clip(toc_norm.astype(np.float64), 0.0, 1.0)
    return np.where(y >= 1.0, q_a, mu_bg + y * denom)
