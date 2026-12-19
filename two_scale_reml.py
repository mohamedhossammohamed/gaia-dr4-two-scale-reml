#!/usr/bin/env python3
"""Standalone exact Harville REML estimator for two-scale principal-axis weighting.

Given a block-diagonal astrometric linear model with per-target local nuisance
blocks (e.g., 6 orbital state corrections + 2 phase-angle terms per asteroid),
shared global nuisance columns (e.g., weekly frame rotations, ephemeris state,
solar GM, frame spin), and a scalar signal of interest `b`, this module fits a
two-scale noise covariance on the principal axes of each 2D transit ellipse:

    Sigma_t(s_-, kappa) = s_-^2 * V_t diag(lambda_{t,-}, kappa^2 * lambda_{t,+}) V_t^T

where `V_t` has the eigenvectors of the nominal 2x2 transit covariance `C_t` as
columns (ordered `lambda_{t,-} <= lambda_{t,+}`).

Because astrometric orbit fits absorb nearly all local degrees of freedom along
the precise (`-`) axis, profile ML suffers a systematic Neyman-Scott upward bias
in `kappa = s_+ / s_-`. Exact Harville (1974) REML includes all three
Schur-complement determinant blocks:

    log|X_k^T X_k| = sum_a log|A_{a,k}^T A_{a,k}| + log|H_{glob,k}| + log(d_k^2)

and rebuilds every local and global orthogonal projection from scratch at each
`kappa`. Both scaled normal equations (`solver="normal"`) and unsquared
Tall-Skinny QR (`solver="tsqr"`) are supported.

Usage:
    python3 two_scale_reml.py --self-test
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np

CHI2_1_95 = 3.841458820694124  # 95% quantile of chi^2_1 for profile likelihood CIs


@dataclass
class TwoScaleBlock:
    """Unwhitened astrometric data for a single target (e.g., one asteroid).

    Attributes:
        cov: (n_t, 2, 2) symmetric positive-definite transit covariance matrices.
        e_raw: (n_t, 2) raw astrometric residuals (e.g., delta_ra*, delta_dec).
        g: (n_t, 2) response of the scalar parameter of interest `b`.
        A_local: (n_t, 2, p_loc) target-specific local nuisance Jacobian.
        Z_global: (n_t, 2, p_sub) global nuisance Jacobian on active global columns.
        global_idx: (p_sub,) integer indices into the shared global parameter vector.
    """

    cov: np.ndarray
    e_raw: np.ndarray
    g: np.ndarray
    A_local: np.ndarray
    Z_global: np.ndarray
    global_idx: np.ndarray


@dataclass
class REMLResult:
    """Exact evaluation of the two-scale model at a fixed scale ratio `kappa`."""

    kappa: float
    b_hat: float
    s_b: float
    s_minus: float
    s_plus: float
    d2: float
    dy: float
    rss: float
    N: int
    n_transits: int
    rank_local: int
    rank_global: int
    nu_one: int
    nu_two: int
    logdet_local: float
    logdet_global: float
    logdet_X: float
    neg2logL_reml: float
    neg2logL_ml: float
    cond_scaled: float
    solver: str


@dataclass
class REMLFit:
    """Optimized two-scale REML fit with optional 95% profile-likelihood CI."""

    best: REMLResult
    profile_ci_95: Optional[Tuple[float, float]]
    n_evals: int


def principal_axis_whitener(cov_2x2: np.ndarray, kappa: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the two-scale principal-axis whitening matrices `W_t(kappa)`.

    For each 2x2 symmetric positive-definite covariance matrix `C_t = V_t diag(w) V_t^T`
    with `w_0 <= w_1`, returns `(w, V, W)` where:

        W_t(kappa) = diag(w_0^{-1/2}, kappa^{-1} w_1^{-1/2}) V_t^T

    so that `W_t e_t` projects onto the principal axes via `V_t^T e_t` and satisfies
    `W_t C_t W_t^T = diag(1, 1 / kappa^2)`.
    """
    if not (np.isfinite(kappa) and kappa > 0.0):
        raise ValueError(f"kappa must be finite and > 0, got {kappa}")
    C = np.asarray(cov_2x2, dtype=np.float64)
    if C.ndim != 3 or C.shape[1:] != (2, 2):
        raise ValueError(f"cov_2x2 must have shape (n_t, 2, 2), got {C.shape}")
    w, V = np.linalg.eigh(C)
    if not np.all(w > 0.0):
        raise ValueError("All transit covariance matrices must be positive definite.")
    # V columns are eigenvectors; transpose to apply V^T on the left.
    W = (V / np.sqrt(w)[:, None, :]).transpose(0, 2, 1)
    W[:, 1, :] /= kappa
    return w, V, W


def _local_residualize(
    A: np.ndarray,
    *mats: np.ndarray,
    rcond: float = 1e-10,
) -> Tuple[List[np.ndarray], int, float]:
    """Project `mats` onto the orthogonal complement of `A` via column-scaled SVD."""
    norms = np.linalg.norm(A, axis=0)
    good = norms > 0.0
    if not np.any(good):
        return [m.copy() for m in mats], 0, 0.0
    X = A[:, good] / norms[good]
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    tol = (s[0] * rcond) if (len(s) > 0 and s[0] > 0.0) else 0.0
    keep = s > tol
    r = int(np.sum(keep))
    U = U[:, :r]
    projected = [m - U @ (U.T @ m) for m in mats]
    logdet = 2.0 * (float(np.sum(np.log(norms[good]))) + float(np.sum(np.log(s[keep]))))
    return projected, r, logdet


def _pdinv_scaled(H: np.ndarray, rcond: float = 1e-10) -> Tuple[np.ndarray, int, float, float]:
    """Diagonally scaled symmetric eigendecomposition for normal equations."""
    H = 0.5 * (H + H.T)
    diag = np.diag(H)
    if np.any(diag < 0.0):
        raise ValueError("Global Gram matrix has negative diagonal entries.")
    scale = np.sqrt(np.maximum(diag, 1e-300))
    Hs = H / np.outer(scale, scale)
    ev, V = np.linalg.eigh(Hs)
    tol = max(float(ev[-1]), 0.0) * rcond
    keep = ev > tol
    r = int(np.sum(keep))
    inv = np.where(keep, 1.0 / np.maximum(ev, 1e-300), 0.0)
    pinv = ((V * inv[None, :]) @ V.T) / np.outer(scale, scale)
    if r != len(ev):
        raise np.linalg.LinAlgError(f"Global nuisance block is rank-deficient ({r} < {len(ev)}).")
    logdet = 2.0 * float(np.sum(np.log(scale))) + float(np.sum(np.log(ev)))
    cond_scaled = float(ev[-1] / ev[0])
    return pinv, r, logdet, cond_scaled


def evaluate_reml(
    blocks: Sequence[TwoScaleBlock],
    n_global: int,
    kappa: float,
    solver: str = "normal",
    tsqr_batch_size: int = 32,
) -> REMLResult:
    """Evaluate exact two-scale Harville REML at a fixed `kappa`.

    Args:
        blocks: Sequence of `TwoScaleBlock` instances (one per target).
        n_global: Total number of shared global nuisance columns.
        kappa: Positive ratio `s_+ / s_-` between imprecise and precise axis scales.
        solver: `"normal"` (scaled Gram pseudoinverse) or `"tsqr"` (unsquared Tall-Skinny QR).
        tsqr_batch_size: Number of target blocks stacked per QR reduction step (`solver="tsqr"`).

    Returns:
        `REMLResult` containing `b_hat`, `s_b`, `s_minus`, `s_plus`, `d2`, `logdet_X`,
        `neg2logL_reml`, `neg2logL_ml`, and condition number diagnostics.
    """
    if solver not in ("normal", "tsqr"):
        raise ValueError(f"solver must be 'normal' or 'tsqr', got {solver!r}")

    m = int(n_global)
    rank_local = 0
    local_logdet = 0.0
    ntrans = 0
    ylocal2 = 0.0

    if solver == "normal":
        H = np.zeros((m, m), dtype=np.float64)
        h_ng = np.zeros(m, dtype=np.float64)
        rhs_n = np.zeros(m, dtype=np.float64)
        h_gg = 0.0
        rhs_g = 0.0

        for blk in blocks:
            _, _, W = principal_axis_whitener(blk.cov, kappa=kappa)
            ntr = blk.cov.shape[0]
            ntrans += ntr
            ew = np.einsum("nij,nj->ni", W, blk.e_raw).reshape(-1)
            gw = np.einsum("nij,nj->ni", W, blk.g).reshape(-1)
            A = np.einsum("nij,njk->nik", W, blk.A_local).reshape(2 * ntr, blk.A_local.shape[2])
            Z = np.einsum("nij,njk->nik", W, blk.Z_global).reshape(2 * ntr, blk.Z_global.shape[2])

            (er, gr, Zr), r, ld = _local_residualize(A, ew, gw, Z)
            rank_local += r
            local_logdet += ld

            gidx = np.asarray(blk.global_idx, dtype=int)
            H[np.ix_(gidx, gidx)] += Zr.T @ Zr
            h_ng[gidx] += Zr.T @ gr
            rhs_n[gidx] += Zr.T @ er
            h_gg += float(gr @ gr)
            rhs_g += float(gr @ er)
            ylocal2 += float(er @ er)

        pinv, rank_global, logdet_global, cond_scaled = _pdinv_scaled(H)
        d2 = h_gg - float(h_ng @ (pinv @ h_ng))
        dy = rhs_g - float(h_ng @ (pinv @ rhs_n))
        b_hat = dy / d2
        rss = ylocal2 - float(rhs_n @ (pinv @ rhs_n)) - dy * dy / d2
    else:
        R_acc = np.zeros((0, m + 2), dtype=np.float64)
        batch: List[np.ndarray] = []

        for idx_b, blk in enumerate(blocks):
            _, _, W = principal_axis_whitener(blk.cov, kappa=kappa)
            ntr = blk.cov.shape[0]
            ntrans += ntr
            ew = np.einsum("nij,nj->ni", W, blk.e_raw).reshape(-1)
            gw = np.einsum("nij,nj->ni", W, blk.g).reshape(-1)
            A = np.einsum("nij,njk->nik", W, blk.A_local).reshape(2 * ntr, blk.A_local.shape[2])
            Z = np.einsum("nij,njk->nik", W, blk.Z_global).reshape(2 * ntr, blk.Z_global.shape[2])

            (er, gr, Zr), r, ld = _local_residualize(A, ew, gw, Z)
            rank_local += r
            local_logdet += ld
            ylocal2 += float(er @ er)

            row_block = np.zeros((2 * ntr, m + 2), dtype=np.float64)
            gidx = np.asarray(blk.global_idx, dtype=int)
            row_block[:, gidx] = Zr
            row_block[:, m] = gr
            row_block[:, m + 1] = er
            batch.append(row_block)

            if len(batch) >= tsqr_batch_size or idx_b == len(blocks) - 1:
                M = np.vstack([R_acc] + batch) if len(R_acc) > 0 else np.vstack(batch)
                R_acc = np.linalg.qr(M, mode="r")
                batch = []

        R_nn = R_acc[:m, :m]
        r_gg = float(R_acc[m, m])
        r_ny = R_acc[:m, m + 1]
        r_gy = float(R_acc[m, m + 1])

        rank_global = m
        diag_R = np.abs(np.diag(R_nn))
        if np.any(diag_R <= 0.0):
            raise np.linalg.LinAlgError("Global nuisance block is rank-deficient in TSQR.")
        logdet_global = 2.0 * float(np.sum(np.log(diag_R)))
        col_norms = np.linalg.norm(R_nn, axis=0)
        sv = np.linalg.svd(R_nn / np.maximum(col_norms, 1e-300)[None, :], compute_uv=False)
        cond_scaled = float(sv[0] / sv[-1])

        d2 = r_gg * r_gg
        dy = r_gg * r_gy
        b_hat = r_gy / r_gg
        rss = ylocal2 - float(np.sum(r_ny * r_ny)) - r_gy * r_gy

    if d2 <= 0.0 or rss <= 0.0:
        raise RuntimeError(f"Non-positive d2 ({d2}) or RSS ({rss}) at kappa={kappa}.")

    N = 2 * ntrans
    nu_one = N - rank_local - rank_global - 1
    nu_two = nu_one - 1
    logdet_X = local_logdet + logdet_global + math.log(d2)

    s2_two = rss / nu_two
    s_minus = math.sqrt(s2_two)
    s_plus = kappa * s_minus
    s_b = math.sqrt(s2_two / d2)

    neg2logL_ml = float(N * math.log(rss / N) + 2.0 * ntrans * math.log(kappa))
    neg2logL_reml = float(nu_one * math.log(rss / nu_one) + logdet_X + 2.0 * ntrans * math.log(kappa))

    return REMLResult(
        kappa=float(kappa),
        b_hat=float(b_hat),
        s_b=float(s_b),
        s_minus=float(s_minus),
        s_plus=float(s_plus),
        d2=float(d2),
        dy=float(dy),
        rss=float(rss),
        N=int(N),
        n_transits=int(ntrans),
        rank_local=int(rank_local),
        rank_global=int(rank_global),
        nu_one=int(nu_one),
        nu_two=int(nu_two),
        logdet_local=float(local_logdet),
        logdet_global=float(logdet_global),
        logdet_X=float(logdet_X),
        neg2logL_reml=neg2logL_reml,
        neg2logL_ml=neg2logL_ml,
        cond_scaled=cond_scaled,
        solver=solver,
    )


def _golden_minimize(fn: Callable[[float], float], lo: float, hi: float, tol: float = 1e-6) -> float:
    """Golden-section minimization of a unimodal 1D scalar function on [lo, hi]."""
    invphi = (math.sqrt(5.0) - 1.0) / 2.0
    invphi2 = (3.0 - math.sqrt(5.0)) / 2.0
    a, b = lo, hi
    h = b - a
    c = a + invphi2 * h
    d = a + invphi * h
    fc = fn(c)
    fd = fn(d)
    while abs(b - a) > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = a + invphi2 * (b - a)
            fc = fn(c)
        else:
            a, c, fc = c, d, fd
            d = a + invphi * (b - a)
            fd = fn(d)
    return 0.5 * (a + b)


def _bisect_root(fn: Callable[[float], float], lo: float, hi: float, tol: float = 1e-5) -> float:
    """Bisection root-finder assuming fn(lo) and fn(hi) have opposite signs."""
    flo = fn(lo)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        fmid = fn(mid)
        if abs(hi - lo) <= tol or abs(fmid) <= 1e-9:
            return mid
        if (flo < 0.0 and fmid < 0.0) or (flo > 0.0 and fmid > 0.0):
            lo, flo = mid, fmid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fit_two_scale_reml(
    blocks: Sequence[TwoScaleBlock],
    n_global: int,
    kappa_bounds: Tuple[float, float] = (0.3, 4.0),
    solver: str = "normal",
    tol: float = 1e-5,
    compute_ci: bool = True,
) -> REMLFit:
    """Minimize the exact Harville REML objective over `kappa` and compute a 95% profile CI."""
    eval_count = 0

    def obj(log_k: float) -> float:
        nonlocal eval_count
        eval_count += 1
        return evaluate_reml(blocks, n_global, math.exp(log_k), solver=solver).neg2logL_reml

    log_lo, log_hi = math.log(kappa_bounds[0]), math.log(kappa_bounds[1])
    log_k_hat = _golden_minimize(obj, log_lo, log_hi, tol=tol)
    eval_count += 1
    best = evaluate_reml(blocks, n_global, math.exp(log_k_hat), solver=solver)

    ci: Optional[Tuple[float, float]] = None
    if compute_ci:
        target = best.neg2logL_reml + CHI2_1_95
        delta = lambda lk: obj(lk) - target

        step = 0.02
        lk_left = log_k_hat - step
        while lk_left > log_lo and delta(lk_left) < 0.0:
            step *= 1.8
            lk_left = max(log_lo, log_k_hat - step)
        step = 0.02
        lk_right = log_k_hat + step
        while lk_right < log_hi and delta(lk_right) < 0.0:
            step *= 1.8
            lk_right = min(log_hi, log_k_hat + step)

        lo_ci = math.exp(_bisect_root(delta, lk_left, log_k_hat, tol=tol))
        hi_ci = math.exp(_bisect_root(delta, log_k_hat, lk_right, tol=tol))
        ci = (lo_ci, hi_ci)

    return REMLFit(best=best, profile_ci_95=ci, n_evals=eval_count)


# ---------------------------------------------------------------------------
# Self-test: exact brute-force closure, TSQR equivalence, and V^T e check
# ---------------------------------------------------------------------------

def _make_synthetic_system(
    seed: int = 2026,
    n_targets: int = 16,
    n_transits_per_target: int = 22,
    p_local: int = 8,
    n_global: int = 18,
    b_true: float = 5.0,
    s_minus_true: float = 1.0,
    kappa_true: float = 1.45,
) -> Tuple[List[TwoScaleBlock], int]:
    """Generate a synthetic block-diagonal local + shared global astrometric dataset."""
    rng = np.random.default_rng(seed)
    blocks: List[TwoScaleBlock] = []
    for _ in range(n_targets):
        angles = rng.uniform(0.0, math.pi, size=n_transits_per_target)
        # Highly anisotropic Gaia-like ellipses (precise << imprecise)
        lam_minus = rng.uniform(0.08, 0.25, size=n_transits_per_target) ** 2
        lam_plus = rng.uniform(1.2, 3.5, size=n_transits_per_target) ** 2
        c, s = np.cos(angles), np.sin(angles)
        cov = np.empty((n_transits_per_target, 2, 2), dtype=np.float64)
        cov[:, 0, 0] = c * c * lam_minus + s * s * lam_plus
        cov[:, 0, 1] = c * s * (lam_minus - lam_plus)
        cov[:, 1, 0] = cov[:, 0, 1]
        cov[:, 1, 1] = s * s * lam_minus + c * c * lam_plus

        # Draw noise along principal axes with scales (s_minus_true, kappa_true * s_minus_true)
        w, V = np.linalg.eigh(cov)
        z_noise = rng.standard_normal((n_transits_per_target, 2))
        z_noise[:, 0] *= s_minus_true * np.sqrt(w[:, 0])
        z_noise[:, 1] *= kappa_true * s_minus_true * np.sqrt(w[:, 1])
        # Map principal-axis noise back to sky coordinates via V z
        eps = np.einsum("nij,nj->ni", V, z_noise)

        g = rng.standard_normal((n_transits_per_target, 2))
        A_local = rng.standard_normal((n_transits_per_target, 2, p_local))
        active_g = np.sort(rng.choice(n_global, size=min(8, n_global), replace=False))
        Z_global = rng.standard_normal((n_transits_per_target, 2, len(active_g)))

        beta_loc = rng.standard_normal(p_local)
        beta_glob = np.linspace(-0.3, 0.3, n_global)[active_g]
        e_raw = (
            b_true * g
            + np.einsum("njk,k->nj", A_local, beta_loc)
            + np.einsum("njk,k->nj", Z_global, beta_glob)
            + eps
        )
        blocks.append(TwoScaleBlock(cov=cov, e_raw=e_raw, g=g, A_local=A_local,
                                    Z_global=Z_global, global_idx=active_g))
    return blocks, n_global


def _brute_force_dense_reml(blocks: Sequence[TwoScaleBlock], n_global: int, kappa: float) -> dict:
    """Reference dense full-design QR/SVD implementation of exact Harville REML."""
    n_targets = len(blocks)
    p_loc = blocks[0].A_local.shape[2]
    ntrans = sum(b.cov.shape[0] for b in blocks)
    N = 2 * ntrans
    p_tot = n_targets * p_loc + n_global + 1

    X = np.zeros((N, p_tot), dtype=np.float64)
    y = np.zeros(N, dtype=np.float64)
    row = 0
    for ti, blk in enumerate(blocks):
        _, _, W = principal_axis_whitener(blk.cov, kappa=kappa)
        ntr = blk.cov.shape[0]
        r2 = row + 2 * ntr
        y[row:r2] = np.einsum("nij,nj->ni", W, blk.e_raw).reshape(-1)
        X[row:r2, ti * p_loc:(ti + 1) * p_loc] = np.einsum("nij,njk->nik", W, blk.A_local).reshape(2 * ntr, p_loc)
        Z = np.einsum("nij,njk->nik", W, blk.Z_global).reshape(2 * ntr, blk.Z_global.shape[2])
        X[row:r2, n_targets * p_loc + blk.global_idx] = Z
        X[row:r2, -1] = np.einsum("nij,nj->ni", W, blk.g).reshape(-1)
        row = r2

    Q, R = np.linalg.qr(X, mode="reduced")
    qty = Q.T @ y
    beta = np.linalg.solve(R, qty)
    b_hat = float(beta[-1])
    rss = float(np.sum((y - Q @ qty) ** 2))
    r_last = float(R[-1, -1])
    d2 = r_last * r_last
    logdet_X = 2.0 * float(np.sum(np.log(np.abs(np.diag(R)))))
    nu_one = N - p_tot
    nu_two = nu_one - 1
    s_b = math.sqrt((rss / nu_two) / d2)
    neg2logL_reml = float(nu_one * math.log(rss / nu_one) + logdet_X + 2.0 * ntrans * math.log(kappa))
    return dict(b_hat=b_hat, d2=d2, rss=rss, s_b=s_b, logdet_X=logdet_X, neg2logL_reml=neg2logL_reml)


def run_self_test() -> None:
    """Verify V^T e eigendecomposition, dense REML closure (<1e-12), TSQR match, and recovery."""
    # 1. Eigendecomposition & V^T e check on asymmetric covariance
    theta = 0.63
    lam_m, lam_p = 0.15 ** 2, 2.40 ** 2
    c, s = math.cos(theta), math.sin(theta)
    V_true = np.array([[c, -s], [s, c]])
    C = V_true @ np.diag([lam_m, lam_p]) @ V_true.T
    kappa_test = 1.75
    w, V, W = principal_axis_whitener(C[None, :, :], kappa=kappa_test)
    wcwt = W[0] @ C @ W[0].T
    expected = np.diag([1.0, 1.0 / (kappa_test ** 2)])
    err_wcwt = float(np.max(np.abs(wcwt - expected)))
    # Check V^T e aligns a unit vector along the major axis strictly onto coordinate 1
    e_major = V_true[:, 1]
    z_proj = np.einsum("nji,nj->ni", V, e_major[None, :])[0]
    err_vt_e = abs(abs(z_proj[0]) - 0.0) + abs(abs(z_proj[1]) - 1.0)
    assert err_wcwt < 1e-13, f"W C W^T mismatch: {err_wcwt}"
    assert err_vt_e < 1e-13, f"V^T e projection mismatch: {err_vt_e}"
    print(f"[PASS] Eigendecomposition & V^T e check: max|W C W^T - D|={err_wcwt:.2e}, V^T e err={err_vt_e:.2e}")

    # 2. Exact Schur-complement REML vs brute-force dense QR across kappa values
    blocks, n_global = _make_synthetic_system()
    max_rel_dense = 0.0
    max_rel_tsqr = 0.0
    for k in (0.7, 1.0, 1.45, 2.0):
        res_n = evaluate_reml(blocks, n_global, kappa=k, solver="normal")
        res_q = evaluate_reml(blocks, n_global, kappa=k, solver="tsqr")
        ref = _brute_force_dense_reml(blocks, n_global, kappa=k)
        for field in ("b_hat", "d2", "rss", "s_b", "logdet_X", "neg2logL_reml"):
            v_n = getattr(res_n, field)
            v_q = getattr(res_q, field)
            v_r = ref[field]
            rel_d = abs(v_n - v_r) / max(abs(v_r), 1e-15)
            rel_q = abs(v_q - v_r) / max(abs(v_r), 1e-15)
            max_rel_dense = max(max_rel_dense, rel_d)
            max_rel_tsqr = max(max_rel_tsqr, rel_q)
    assert max_rel_dense < 1e-12, f"Normal-eq REML vs dense exceeded 1e-12: {max_rel_dense}"
    assert max_rel_tsqr < 1e-12, f"TSQR REML vs dense exceeded 1e-12: {max_rel_tsqr}"
    print(f"[PASS] Exact dense REML closure (4 kappas): max_rel(normal)={max_rel_dense:.2e}, max_rel(tsqr)={max_rel_tsqr:.2e}")

    # 3. End-to-end REML optimization and 95% profile-CI recovery
    fit = fit_two_scale_reml(blocks, n_global, solver="normal", compute_ci=True)
    lo, hi = fit.profile_ci_95
    assert lo < 1.45 < hi, f"True kappa=1.45 outside 95% CI [{lo:.4f}, {hi:.4f}]"
    assert abs(fit.best.b_hat - 5.0) < 3.0 * fit.best.s_b
    print(
        f"[PASS] Synthetic recovery: kappa_REML={fit.best.kappa:.4f} "
        f"(95% CI [{lo:.4f}, {hi:.4f}], true=1.45), "
        f"b_hat={fit.best.b_hat:.4f} +/- {fit.best.s_b:.4f} (true=5.00), evals={fit.n_evals}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone two-scale principal-axis Harville REML estimator.")
    parser.add_argument("--self-test", action="store_true", help="Run exact dense closure and recovery self-tests.")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
