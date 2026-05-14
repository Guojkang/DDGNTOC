from __future__ import annotations

import numpy as np


def rpca_alm(
    X: np.ndarray,
    lam: float | None = None,
    max_iter: int = 50,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Robust PCA / PCP: X = L + S with low-rank L and sparse S (Candès et al.).
    Returns (L, S). For denoising logs, use L as the cleaned matrix.
    """
    X = np.asarray(X, dtype=np.float64)
    n, p = X.shape
    if lam is None:
        lam = 1.0 / np.sqrt(max(n, p))

    def svt(z: np.ndarray, tau: float) -> np.ndarray:
        u, s, vt = np.linalg.svd(z, full_matrices=False)
        s = np.maximum(s - tau, 0.0)
        return (u * s) @ vt

    def shrink(z: np.ndarray, tau: float) -> np.ndarray:
        return np.sign(z) * np.maximum(np.abs(z) - tau, 0.0)

    mu = 1.25 / max(np.linalg.norm(X, ord=2), 1e-12)
    Y = np.zeros_like(X)
    L = np.zeros_like(X)
    S = np.zeros_like(X)
    norm_x = np.linalg.norm(X, ord="fro")

    for _ in range(max_iter):
        L = svt(X - S + Y / mu, 1.0 / mu)
        S = shrink(X - L + Y / mu, lam / mu)
        R = X - L - S
        err = np.linalg.norm(R, ord="fro") / (norm_x + 1e-12)
        Y = Y + mu * R
        if err < tol:
            break

    return L, S
