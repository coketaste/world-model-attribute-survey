"""Push study: mass, friction and gravity angle of a box pushed on an exported floor.

The export supplies the floor plane and the free run ahead of the box. It does
not supply mass, friction, or the direction of gravity: its y axis is the
camera's down, so the floor's angle to that axis mixes a real slope with the
camera's tilt. With theta the floor's rise along the push,
    push forward     a = F/m - mu g cos(theta) - g sin(theta)
    release forward  d = mu g cos(theta) + g sin(theta)    (deceleration)
and the reverse push flips the sign of the sin(theta) terms. The rank of a
design's Jacobian in (m, mu, theta) says how many of them it can determine.
"""
import numpy as np

G = 9.81
PARAMS = ("m", "mu", "theta")


def floor_plane(positions, faces, x_range=(-1.0, 1.0), z_range=(0.2, 3.0)):
    """Least-squares plane y = a x + b z + c through upward-facing collider triangles."""
    tri = positions[faces.astype(np.int64)].astype(np.float64)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    c = tri.mean(1)
    flat = np.abs(n[:, 1]) > 0.97
    low = c[:, 1] > np.percentile(c[flat, 1], 80)
    box = (c[:, 0] > x_range[0]) & (c[:, 0] < x_range[1]) & (c[:, 2] > z_range[0]) & (c[:, 2] < z_range[1])
    sel = flat & low & box
    A = np.stack([c[sel, 0], c[sel, 2], np.ones(sel.sum())], 1)
    (a, b, c0), *_ = np.linalg.lstsq(A, c[sel, 1], rcond=None)
    resid = c[sel, 1] - A @ np.array([a, b, c0])
    return {"a": float(a), "b": float(b), "c": float(c0), "triangles": int(sel.sum()),
            "rms": float(np.sqrt(np.mean(resid ** 2))),
            "rise_along_z_deg": float(np.degrees(np.arctan(-b))),
            "tilt_deg": float(np.degrees(np.arctan(np.hypot(a, b))))}


def push(F, m, mu, theta, direction=1):
    return F / m - mu * G * np.cos(theta) - direction * G * np.sin(theta)


def release(mu, theta, direction=1):
    return mu * G * np.cos(theta) + direction * G * np.sin(theta)


def designs(sigma_a=0.05, sigma_w=0.5):
    """name -> list of (observation function of (m, mu, theta), noise std)."""
    fwd = lambda F: (lambda m, mu, th: push(F, m, mu, th), sigma_a)
    rel = lambda d: (lambda m, mu, th: release(mu, th, d), sigma_a)
    return {
        "one push": [fwd(10.0)],
        "two pushes": [fwd(10.0), fwd(20.0)],
        "push and weigh": [fwd(10.0), (lambda m, mu, th: m * G, sigma_w)],
        "push, then release": [fwd(10.0), rel(1)],
        "push and release, both ways": [fwd(10.0), rel(1), rel(-1)],
    }


def jacobian(obs, x, h=1e-6):
    rows = []
    for f, s in obs:
        row = []
        for k in range(len(x)):
            e = np.zeros(len(x))
            e[k] = h
            row.append((f(*(x + e)) - f(*(x - e))) / (2 * h) / s)
        rows.append(row)
    return np.array(rows)


def card(obs, x):
    """Singular values, rank, and either posterior std or the null space of a design."""
    J = jacobian(obs, np.asarray(x, float))
    _u, sv, vt = np.linalg.svd(J)
    sv = np.concatenate([sv, np.zeros(len(x) - len(sv))])
    rank = int(np.sum(sv > 1e-9 * sv[0]))
    out = {"singular_values": sv.tolist(), "rank": rank}
    if rank == len(x):
        cov = np.linalg.inv(J.T @ J)
        out["std"] = dict(zip(PARAMS, np.sqrt(np.diag(cov)).tolist()))
        d = np.sqrt(np.diag(cov))
        out["correlation"] = (cov / np.outer(d, d)).tolist()
    else:
        full = np.linalg.svd(J, full_matrices=True)[2]
        out["null_vectors"] = full[rank:].tolist()
    return out


def stop_distance(m, mu, theta, F=15.0, T=0.5, direction=1):
    """Push with F for T seconds, release, slide to rest. Inf when it never stops."""
    a = push(F, m, mu, theta, direction)
    if a <= 0:
        return 0.0
    v = a * T
    d = release(mu, theta, direction)
    return 0.5 * a * T * T + (v * v / (2 * d) if d > 0 else np.inf)


def one_push_family(m_true, mu_true, theta_true, theta_assumed, F=10.0, masses=None):
    """Bodies matching the true one-push acceleration, under an assumed gravity angle."""
    a = push(F, m_true, mu_true, theta_true)
    masses = np.linspace(1.0, 12.0, 111) if masses is None else np.asarray(masses, float)
    mu = (F / masses - G * np.sin(theta_assumed) - a) / (G * np.cos(theta_assumed))
    keep = mu >= 0
    return masses[keep], mu[keep]
