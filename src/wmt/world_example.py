"""Resolution spikes on public example worlds.

The splat files are downloaded by scripts/fetch_data.py and are not stored in
this repository. Only scalar image differences are returned. No render is saved.
"""
import pathlib

import numpy as np

from .raster import intrinsics, render, yaw_camera
from .spz_io import read_spz

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "marble_examples"

# Public Marble example exports. Labels are for the notes; the files stay local.
WORLDS = (
    ("rustic_kitchen_with_natural_light", "Rustic kitchen"),
    ("warm_traditional_kitchen_interior", "Warm kitchen"),
    ("elegant_library_with_fireplace", "Library"),
    ("modern_house_with_lush_landscaping", "Modern house"),
    ("narrow_european_cobblestone_lane", "Cobblestone lane"),
)

WIDTH, HEIGHT, FOV = 96, 72, 65.0
SCALE = 1.25
SHIFT_M = 0.4
OFFSET_M = 0.7
COLOR_BUMP = 0.5


def _path(name):
    return DATA / f"{name}_500k.spz"


def available():
    return any(_path(name).is_file() for name, _label in WORLDS)


def _subset(scene, n=8000, seed=0):
    rng = np.random.default_rng(seed)
    take = rng.choice(len(scene["centers"]), size=min(n, len(scene["centers"])), replace=False)
    return {
        key: (value[take] if isinstance(value, np.ndarray) and len(value) == len(scene["centers"]) else value)
        for key, value in scene.items()
    }


def _view(scene, eye=(0.0, 0.0, 0.0)):
    return render(scene, *yaw_camera(0, eye=eye), intrinsics(WIDTH, HEIGHT, FOV), WIDTH, HEIGHT)


def _change(base, other):
    return float(np.mean(np.abs(base - other)) / max(float(np.mean(np.abs(base))), 1e-6))


def _scaled(scene):
    factor = np.float32(SCALE)
    return {**scene, "centers": scene["centers"] * factor, "scales": scene["scales"] * factor}


def _near_surface(scene, coverage):
    """The closer half of the splats that actually paint the picture.

    Coverage is each splat's total blending weight. Most splats contribute
    nothing, so a percentile cut collapses to zero. The contributors are the
    highest weights, and the near surface is the closer half of those.
    """
    weights = np.asarray(coverage)
    order = np.argsort(weights)[::-1]
    contributors = [int(i) for i in order if weights[i] > 1e-3][:400]
    if len(contributors) < 40:
        return np.zeros(len(weights), dtype=bool)
    chosen = np.asarray(contributors)
    z = scene["centers"][chosen, 2]
    near_ids = chosen[z <= np.median(z)]
    mask = np.zeros(len(weights), dtype=bool)
    mask[near_ids] = True
    return mask


def _paint(scene, mask, bump=COLOR_BUMP):
    rgb = scene["rgb"].copy()
    rgb[mask] = np.clip(rgb[mask] + np.float32(bump), 0.0, 1.0)
    return {**scene, "rgb": rgb}


def _depth_and_size(scene, mask, factor=SCALE):
    centers = scene["centers"].copy()
    scales = scene["scales"].copy()
    centers[mask] *= np.float32(factor)
    scales[mask] *= np.float32(factor)
    return {**scene, "centers": centers, "scales": scales}


def _depth_only(scene, mask, factor=SCALE):
    centers = scene["centers"].copy()
    centers[mask, 2] *= np.float32(factor)
    return {**scene, "centers": centers}


def measure_world(name, label, n=8000):
    """Resolution card for one public example world.

    Global scale about the camera, and anything behind the camera, should leave
    the picture unchanged. A visible surface should answer to its color and to
    its depth taken alone, much more than to depth and size scaled together.
    A camera moved off the origin should see the global scale.
    """
    scene = _subset(read_spz(_path(name)), n=n)
    origin = _view(scene)
    base = origin["image"]
    behind = scene["centers"][:, 2] < 0.05
    near = _near_surface(scene, origin["coverage"])
    moved = scene["centers"].copy()
    moved[behind, 2] -= np.float32(1.0)
    shifted = scene["centers"].copy()
    shifted[:, 0] += np.float32(SHIFT_M)
    scaled = _scaled(scene)
    eye = (OFFSET_M, 0.0, 0.0)
    offset = _view(scene, eye=eye)
    return {
        "world": name,
        "label": label,
        "source": "public example export, not redistributed",
        "splats_used": int(len(scene["centers"])),
        "splats_behind_camera": int(behind.sum()),
        "splats_on_near_surface": int(near.sum()),
        "pixels_covered": float((origin["alpha"] > 0.2).mean()),
        "scale_about_camera": _change(base, _view(scaled)["image"]),
        "behind_camera": _change(base, _view({**scene, "centers": moved})["image"]),
        "behind_color": _change(base, _view(_paint(scene, behind))["image"]),
        "sideways_shift": _change(base, _view({**scene, "centers": shifted})["image"]),
        "near_depth_and_size": _change(base, _view(_depth_and_size(scene, near))["image"]),
        "near_depth": _change(base, _view(_depth_only(scene, near))["image"]),
        "near_color": _change(base, _view(_paint(scene, near))["image"]),
        "offset_scale": _change(offset["image"], _view(scaled, eye=eye)["image"]),
    }


def measure_all(n=8000):
    return [measure_world(name, label, n=n) for name, label in WORLDS if _path(name).is_file()]
