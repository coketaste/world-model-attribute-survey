"""Resolution study: resolution of splat colors under a camera survey.

With geometry and opacity fixed, each pixel is linear in the colors,
d = W c, W[p, i] = w_i(p). The color-weight diagonal is H_ii = sum_p W[p, i]^2.
Damped least squares gives c_est = (H + eps I)^-1 W^T d = R c_true with
    R = (H + eps I)^-1 H,  R_ii = 1 - eps [(H + eps I)^-1]_ii.
R_ii is the resolution of primitive i (Fichtner and Trampert 2011 make the
same distinction for seismic tomography): H_ii can be large while R_ii is
small, when other primitives paint the same pixels with the same weights.
"""
import numpy as np
from scipy import sparse

from .raster import ALPHA_MAX, ALPHA_MIN, T_MIN, bin_to_tiles, covariances, project, TILE


def weight_matrix(scene, R, t, K, W, H, chunk=2048):
    """Sparse (pixels x splats) blending weights of one view, same rules as raster.render."""
    cov3d = scene["cov3d"] if "cov3d" in scene else covariances(scene["scales"], scene["quats"])
    proj = project(scene["centers"], cov3d, scene["opacity"], R, t, K, W, H)
    g_sorted, bounds, tw, th = bin_to_tiles(proj, W, H)
    u, v, conic, opacity = proj["u"], proj["v"], proj["conic"], scene["opacity"]
    rows, cols, vals = [], [], []
    for ty in range(th):
        for tx in range(tw):
            lo, hi = bounds[ty * tw + tx], bounds[ty * tw + tx + 1]
            x0, y0 = tx * TILE, ty * TILE
            x1, y1 = min(x0 + TILE, W), min(y0 + TILE, H)
            py, px = np.mgrid[y0:y1, x0:x1].astype(np.float32) + 0.5
            pix = (np.mgrid[y0:y1, x0:x1][0] * W + np.mgrid[y0:y1, x0:x1][1]).ravel()
            px, py = px.ravel(), py.ravel()
            T = np.ones(px.size, np.float32)
            for s in range(lo, hi, chunk):
                gi = g_sorted[s:min(s + chunk, hi)]
                dx = px[None, :] - u[gi, None]
                dy = py[None, :] - v[gi, None]
                cA, cB, cC = conic[gi, 0:1], conic[gi, 1:2], conic[gi, 2:3]
                power = -0.5 * (cA * dx * dx + cC * dy * dy) - cB * dx * dy
                alpha = np.minimum(ALPHA_MAX, opacity[gi, None] * np.exp(np.minimum(power, 0)))
                alpha[(power > 0) | (alpha < ALPHA_MIN)] = 0.0
                one_m = 1.0 - alpha
                Tex = np.cumprod(np.vstack([T[None, :], one_m[:-1]]), axis=0)
                w = alpha * Tex
                w[Tex < T_MIN] = 0.0
                k, p = np.nonzero(w > 1e-4)
                rows.append(pix[p])
                cols.append(gi[k])
                vals.append(w[k, p])
                T = Tex[-1] * one_m[-1]
                if T.max() < T_MIN:
                    break
    return sparse.csr_matrix(
        (np.concatenate(vals).astype(np.float64), (np.concatenate(rows), np.concatenate(cols))),
        shape=(W * H, len(scene["centers"])),
    )


def resolution_diagonal(Hm, eps):
    """Exact diag of R = (H + eps I)^-1 H for a dense symmetric H, with its eigenvalues."""
    lam, V = np.linalg.eigh(Hm)
    lam = np.clip(lam, 0, None)
    filt = lam / (lam + eps)
    return np.einsum("ij,j,ij->i", V, filt, V), lam, V, filt


def psf(V, filt, i):
    """Column i of R: where a unit change in primitive i lands in the estimate."""
    return V @ (filt * V[i])
