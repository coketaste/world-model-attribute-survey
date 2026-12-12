"""Waveform study: 2D acoustic full-waveform inversion on a floor plan cut from a Marble collider.

The background model is the collider sliced at one height, with solid cells at a
toy contrast. One unit of the export is taken as one meter, which is the tie
the scale study has to supply. The recording is simulated with the same solver (an
inverse crime, softened with noise), so this tests the machinery and the survey
design on real room geometry. It is not an inversion of data World Labs recorded.

Constant-density acoustics, m u_tt - lap u = f with s = 1/m = v^2:
    u[n+1] = D (2 u[n] - u[n-1] + dt^2 s (L u[n] + f[n]))
The gradient is the exact discrete adjoint of that recurrence.
"""
import numpy as np

AIR = 343.0
SOLID = 1000.0


def slice_segments(positions, faces, height):
    """Segments where the collider crosses the plane y = height (OpenCV y is down)."""
    tri = positions[faces]
    d = tri[:, :, 1] - height
    segs = []
    for (i, j) in ((0, 1), (1, 2), (2, 0)):
        cross = (d[:, i] * d[:, j]) < 0
        t = d[cross, i] / (d[cross, i] - d[cross, j])
        p = tri[cross, i] + t[:, None] * (tri[cross, j] - tri[cross, i])
        segs.append((np.nonzero(cross)[0], p[:, [0, 2]]))
    ids = np.concatenate([s[0] for s in segs])
    pts = np.concatenate([s[1] for s in segs])
    order = np.argsort(ids, kind="stable")
    ids, pts = ids[order], pts[order]
    keep = np.nonzero(np.diff(ids) == 0)[0]
    return np.stack([pts[keep], pts[keep + 1]], axis=1)


class Grid:
    def __init__(self, lo, hi, dx, pad):
        self.dx, self.pad = dx, pad
        self.x0 = lo - pad * dx
        self.shape = tuple(int(np.ceil((hi[k] - lo[k]) / dx)) + 2 * pad for k in range(2))

    def index(self, xz):
        ij = np.floor((np.asarray(xz) - self.x0) / self.dx).astype(int)
        return np.clip(ij, 0, np.array(self.shape) - 1)

    def centers(self):
        a = self.x0[0] + (np.arange(self.shape[0]) + 0.5) * self.dx
        b = self.x0[1] + (np.arange(self.shape[1]) + 0.5) * self.dx
        return np.meshgrid(a, b, indexing="ij")


def rasterize(grid, segments, scale=1.0, thick=1):
    solid = np.zeros(grid.shape, bool)
    for a, b in segments * scale:
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / (0.5 * grid.dx))) + 1)
        pts = a[None] + np.linspace(0, 1, n)[:, None] * (b - a)[None]
        ij = grid.index(pts)
        solid[ij[:, 0], ij[:, 1]] = True
    for _ in range(thick):
        grown = solid.copy()
        grown[1:] |= solid[:-1]
        grown[:-1] |= solid[1:]
        grown[:, 1:] |= solid[:, :-1]
        grown[:, :-1] |= solid[:, 1:]
        solid = grown
    return solid


def sponge(shape, pad, strength=0.015):
    prof = []
    for n in shape:
        r = np.arange(n, dtype=float)
        dist = np.maximum(pad - r, 0) + np.maximum(r - (n - 1 - pad), 0)
        prof.append(np.exp(-(strength * dist) ** 2))
    return prof[0][:, None] * prof[1][None, :]


def ricker(nt, dt, f0):
    t = np.arange(nt) * dt - 1.2 / f0
    a = (np.pi * f0 * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


def lap(u):
    out = -4.0 * u
    out[1:] += u[:-1]
    out[:-1] += u[1:]
    out[:, 1:] += u[:, :-1]
    out[:, :-1] += u[:, 1:]
    return out


class Survey:
    def __init__(self, grid, sources, receivers, nt, dt, f0, damp):
        self.grid, self.nt, self.dt, self.f0, self.damp = grid, nt, dt, f0, damp
        self.src = [tuple(grid.index(s)) for s in sources]
        rec = grid.index(receivers)
        self.rec = (rec[:, 0], rec[:, 1])
        self.wavelet = ricker(nt, dt, f0)


def forward(s, survey, shot, store=False):
    dx2, dt2 = survey.grid.dx ** 2, survey.dt ** 2
    D = survey.damp
    u_prev = np.zeros_like(s)
    u = np.zeros_like(s)
    hist = np.zeros((survey.nt + 1,) + s.shape, np.float32) if store else None
    traces = np.zeros((survey.nt, len(survey.rec[0])))
    si, sj = survey.src[shot]
    for n in range(survey.nt):
        q = lap(u) / dx2
        q[si, sj] += survey.wavelet[n] / dx2
        u_next = D * (2 * u - u_prev + dt2 * s * q)
        u_prev, u = u, u_next
        traces[n] = u[survey.rec]
        if store:
            hist[n + 1] = u
    return traces, hist


def misfit_and_gradient(s, survey, shot, observed):
    """J = 1/2 sum (R u[n+1] - d[n])^2 and dJ/ds, by the discrete adjoint."""
    traces, hist = forward(s, survey, shot, store=True)
    resid = traces - observed
    J = 0.5 * float(np.sum(resid ** 2))
    dx2, dt2, D, nt = survey.grid.dx ** 2, survey.dt ** 2, survey.damp, survey.nt
    si, sj = survey.src[shot]

    def direct(k):
        out = np.zeros_like(s)
        if 1 <= k <= nt:
            np.add.at(out, survey.rec, resid[k - 1])
        return out

    g = np.zeros_like(s)
    lam_np1, lam_n = direct(nt), direct(nt - 1)
    for n in range(nt - 1, -1, -1):
        z = D * lam_np1
        q = lap(hist[n].astype(s.dtype)) / dx2
        q[si, sj] += survey.wavelet[n] / dx2
        g += dt2 * z * q
        lam_n = lam_n + 2 * z + lap(dt2 * s * z) / dx2
        lam_np1, lam_n = lam_n, direct(n - 1) - z
    return J, g


def _shot(args):
    s, survey, shot, observed = args
    return misfit_and_gradient(s, survey, shot, observed)


def total_misfit(s, survey, observed, pool):
    out = pool.map(_shot, [(s, survey, k, observed[k]) for k in range(len(survey.src))])
    return sum(o[0] for o in out), sum(o[1] for o in out)


def gaussian_basis(grid, mask, spacing, width):
    """Gaussian primitives on a coarse lattice inside mask, as a dense (cells x basis) array."""
    X, Z = grid.centers()
    ax = np.arange(X.min(), X.max(), spacing)
    az = np.arange(Z.min(), Z.max(), spacing)
    cx, cz = [c.ravel() for c in np.meshgrid(ax, az, indexing="ij")]
    ij = grid.index(np.stack([cx, cz], 1))
    keep = mask[ij[:, 0], ij[:, 1]]
    cx, cz = cx[keep], cz[keep]
    G = np.exp(-((X.ravel()[:, None] - cx[None]) ** 2 + (Z.ravel()[:, None] - cz[None]) ** 2) / (2 * width ** 2))
    G[G < 1e-3] = 0.0
    G *= mask.ravel()[:, None]
    return G, np.stack([cx, cz], 1)
