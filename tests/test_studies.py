import numpy as np
from scipy import sparse

from wmt.raster import intrinsics, render, yaw_camera
from wmt.study_crosstalk import card, designs, stop_distance
from wmt.study_fwi import AIR, SOLID, Grid, Survey, forward, misfit_and_gradient, sponge
from wmt.study_imaging import psf, resolution_diagonal, weight_matrix

def test_adjoint_gradient_matches_finite_differences():
    grid = Grid(np.array([0.0, 0.0]), np.array([1.0, 1.0]), 0.04, 10)
    s = np.full(grid.shape, AIR ** 2)
    s[20:24, 15:30] = SOLID ** 2
    dt = 0.8 * grid.dx / (SOLID * np.sqrt(2))
    receivers = np.array([[0.7, z] for z in np.linspace(0.1, 0.9, 8)])
    survey = Survey(grid, [(0.3, 0.3)], receivers, 300, dt, 600.0, sponge(grid.shape, 10))
    observed, _ = forward(s, survey, 0)
    trial = s * 1.02
    _J, g = misfit_and_gradient(trial, survey, 0, observed)
    d = np.random.default_rng(0).standard_normal(s.shape) * trial * 1e-3
    eps = 0.1
    jp = 0.5 * np.sum((forward(trial + eps * d, survey, 0)[0] - observed) ** 2)
    jm = 0.5 * np.sum((forward(trial - eps * d, survey, 0)[0] - observed) ** 2)
    fd = (jp - jm) / (2 * eps)
    assert abs(fd - np.sum(g * d)) < 1e-4 * abs(fd)


def test_weight_matrix_reproduces_the_render_and_resolution_is_a_filter():
    rng = np.random.default_rng(0)
    n = 600
    scene = {
        "centers": np.column_stack([rng.uniform(-1, 1, n), rng.uniform(-0.8, 0.8, n), rng.uniform(1.5, 3.0, n)]).astype(np.float32),
        "scales": rng.uniform(0.03, 0.12, (n, 3)).astype(np.float32),
        "quats": np.tile(np.array([0, 0, 0, 1], np.float32), (n, 1)),
        "opacity": rng.uniform(0.3, 0.9, n).astype(np.float32),
        "rgb": rng.uniform(0, 1, (n, 3)).astype(np.float32),
    }
    R, t = yaw_camera(0, eye=(0.0, 0.0, 0.0))
    k = intrinsics(32, 24, 60.0)
    Wm = weight_matrix(scene, R, t, k, 32, 24)
    image = render(scene, R, t, k, 32, 24)["image"]
    assert np.abs((Wm @ scene["rgb"]).reshape(24, 32, 3) - image).max() < 2e-3
    cols = np.nonzero(Wm.getnnz(0) > 0)[0][:300]
    sub = sparse.csc_matrix(Wm[:, cols])
    H = (sub.T @ sub).toarray()
    eps = 0.01 * float(np.median(np.diag(H)))
    diag_r, _lam, V, filt = resolution_diagonal(H, eps)
    direct = np.linalg.solve(H + eps * np.eye(len(H)), H)
    assert np.allclose(diag_r, np.diag(direct), atol=1e-8)
    assert np.allclose(psf(V, filt, 0), direct[:, 0], atol=1e-8)
    assert np.all(diag_r <= np.diag(H) / (np.diag(H) + eps) + 1e-9)


def test_reverse_push_resolves_gravity_and_forward_stop_ignores_the_null():
    truth = np.array([2.0, 0.4, 0.0])
    cards = {name: card(obs, truth) for name, obs in designs().items()}
    assert cards["one push"]["rank"] == 1
    assert cards["push, then release"]["rank"] == 2
    assert cards["push and release, both ways"]["rank"] == 3
    null = np.array(cards["push, then release"]["null_vectors"][0])
    h = 1e-3
    forward_change = stop_distance(*(truth + h * null)) - stop_distance(*(truth - h * null))
    backward_change = stop_distance(*(truth + h * null), direction=-1) - stop_distance(*(truth - h * null), direction=-1)
    assert abs(backward_change) > 1e-3
    assert abs(forward_change) < 1e-5 * abs(backward_change)
