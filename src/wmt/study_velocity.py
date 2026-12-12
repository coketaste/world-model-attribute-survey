"""Scale study: tie the scale of an export with a measured camera baseline.

The export is k units per meter, with k unknown. A camera that moves b meters
sideways sits at k*b export units. A scan over trial k compares the view
rendered at k*b with the recorded second view, as a velocity scan compares
moveout curves. With b = 0 every trial k gives the same picture, which is the
gauge. The recorded view here is rendered from the export itself at a hidden
k, so this measures how well a baseline determines k. It does not test a real
second photograph, which a generator will match only approximately.
"""
import numpy as np

from .raster import covariances, intrinsics, render, yaw_camera

WIDTH, HEIGHT, FOV = 160, 120, 65.0
NOISE = 0.02


def prepare(scene):
    return {**scene, "cov3d": covariances(scene["scales"], scene["quats"])}


def view(scene, eye_x):
    return render(scene, *yaw_camera(0, eye=(eye_x, 0.0, 0.0)), intrinsics(WIDTH, HEIGHT, FOV), WIDTH, HEIGHT)["image"]


def scan(scene, k_true, baseline, trials, rng):
    recorded = view(scene, k_true * baseline)
    recorded = recorded + NOISE * rng.standard_normal(recorded.shape).astype(np.float32)
    return [float(np.mean((view(scene, k * baseline) - recorded) ** 2)) for k in trials]


def jittered(scene, rng, position=0.02, color=0.05):
    """A stand-in for the real room: the export with independent position and color errors."""
    centers = scene["centers"] + position * rng.standard_normal(scene["centers"].shape).astype(np.float32)
    rgb = np.clip(scene["rgb"] + color * rng.standard_normal(scene["rgb"].shape).astype(np.float32), 0, 1)
    return {**scene, "centers": centers, "rgb": rgb}


def pick_with_mismatch(scene, real, k_true, baseline, trials):
    """Scan the export against a view of the perturbed room; refine the minimum with a parabola."""
    recorded = view(real, k_true * baseline)
    misfit = np.array([float(np.mean((view(scene, k * baseline) - recorded) ** 2)) for k in trials])
    i = int(np.clip(np.argmin(misfit), 1, len(trials) - 2))
    y0, y1, y2 = misfit[i - 1:i + 2]
    step = trials[1] - trials[0]
    shift = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if (y0 - 2 * y1 + y2) > 0 else 0.0
    return float(trials[i] + shift * step), misfit.tolist()


def scale_std(scene, k_true, baseline, h=0.01):
    """Laplace estimate of the std of k: NOISE / sqrt(sum (dI/dk)^2)."""
    if baseline == 0:
        return float("inf"), 0.0
    dI = (view(scene, (k_true + h) * baseline) - view(scene, (k_true - h) * baseline)) / (2 * h)
    info = float(np.sum(dI.astype(np.float64) ** 2))
    return NOISE / np.sqrt(info), info
