"""Waveform study proof of concept: acoustic FWI on the rustic kitchen floor plan.

    PYTHONPATH=src:experiments/attribute_poc python3 experiments/studies_poc/fwi_room.py

Writes results/studies_fwi.json and PNGs under site/assets/studies/.
"""
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from figures import write_png
from wmt.export_surface import collider_path, read_collider
from wmt.study_fwi import (AIR, SOLID, Grid, Survey, forward, gaussian_basis, rasterize,
                           slice_segments, sponge, total_misfit)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "site" / "assets" / "studies"
WORLD = "rustic_kitchen_with_natural_light"
HEIGHT = 0.3
LO, HI = np.array([-0.8, -2.8]), np.array([1.7, 3.8])
DX, PAD = 0.04, 20
REGION = (np.array([-0.4, -1.7]), np.array([1.15, 3.1]))
TARGET = (np.array([0.5, -0.8]), 0.30, 600.0)
SOURCES = [(0.2, z) for z in (-1.2, 0.0, 1.2, 2.4)]
RECEIVERS = np.array([(0.0, z) for z in np.arange(-1.4, 3.01, 0.2)])
BANDS = (150.0, 300.0)
DURATION = 0.035
NOISE = 0.01
ITERS = 30
WRONG_SCALE = 1.25
SWEEP = (0.98, 1.02, 1.05, 1.1)


def build(scale=1.0):
    positions, faces, _m, _f = read_collider(collider_path(WORLD))
    seg = slice_segments(positions, faces, HEIGHT)
    keep = np.all((seg.min(1) > LO - 0.3) & (seg.max(1) < HI + 0.3), axis=1)
    grid = Grid(LO, HI, DX, PAD)
    return grid, rasterize(grid, seg[keep], scale=scale)


def velocity(solid):
    return np.where(solid, SOLID, AIR).astype(np.float64)


def target_mask(grid):
    X, Z = grid.centers()
    (cx, cz), size, _v = TARGET
    return (np.abs(X - cx) < size / 2) & (np.abs(Z - cz) < size / 2)


def region_mask(grid, solid):
    X, Z = grid.centers()
    lo, hi = REGION
    return (X > lo[0]) & (X < hi[0]) & (Z > lo[1]) & (Z < hi[1]) & ~solid


def survey(grid, f0):
    dt = 0.8 * grid.dx / (SOLID * np.sqrt(2))
    return Survey(grid, SOURCES, RECEIVERS, int(DURATION / dt), dt, f0, sponge(grid.shape, PAD))


def record(v, sv, pool, rng):
    shots = pool.starmap(forward, [(v ** 2, sv, k) for k in range(len(sv.src))])
    data = np.stack([t for t, _h in shots])
    return data + NOISE * data.std() * rng.standard_normal(data.shape)


def invert(v_bg, G, sv_bands, obs_bands, pool):
    a = np.zeros(G.shape[1])
    history = []
    for sv, obs in zip(sv_bands, obs_bands):
        scale = {}

        def fun(x):
            v = v_bg + (G @ x).reshape(v_bg.shape)
            J, g_s = total_misfit(v ** 2, sv, obs, pool)
            scale.setdefault("J0", J)
            return J / scale["J0"], G.T @ (2 * v * g_s).ravel() / scale["J0"]

        res = minimize(fun, a, jac=True, method="L-BFGS-B", bounds=[(-200, 800)] * len(a),
                       options={"maxiter": ITERS})
        a = res.x
        energy = 0.5 * float(np.sum(obs ** 2))
        history.append({
            "f0_hz": sv.f0, "iterations": int(res.nit),
            "start_misfit_over_data_energy": scale["J0"] / energy,
            "final_misfit_over_data_energy": float(res.fun) * scale["J0"] / energy,
        })
        print(f"  band {sv.f0:.0f} Hz: misfit/energy {scale['J0'] / energy:.3f} -> {res.fun * scale['J0'] / energy:.4f}", flush=True)
    return a, history


def gradient_check(v_bg, G, sv, obs, pool, rng):
    """Adjoint gradient against central differences, at zero amplitude."""
    _J, g_s = total_misfit(v_bg ** 2, sv, obs, pool)
    g_a = G.T @ (2 * v_bg * g_s).ravel()
    rows = []
    for _ in range(3):
        d = rng.standard_normal(G.shape[1])
        eps = 0.2
        Jp = total_misfit((v_bg + eps * (G @ d).reshape(v_bg.shape)) ** 2, sv, obs, pool)[0]
        Jm = total_misfit((v_bg - eps * (G @ d).reshape(v_bg.shape)) ** 2, sv, obs, pool)[0]
        fd, ad = (Jp - Jm) / (2 * eps), float(g_a @ d)
        rows.append({"finite_difference": fd, "adjoint": ad, "relative_error": abs(fd - ad) / abs(fd)})
    return rows, g_a


def summarize(grid, dv, tmask, rmask):
    X, Z = grid.centers()
    peak = np.unravel_index(np.argmax(np.where(rmask, dv, -np.inf)), dv.shape)
    (cx, cz), _size, vt = TARGET
    return {
        "peak_at": [float(X[peak]), float(Z[peak])],
        "peak_distance_to_target": float(np.hypot(X[peak] - cx, Z[peak] - cz)),
        "mean_dv_in_target": float(dv[tmask & rmask].mean()) if (tmask & rmask).any() else None,
        "true_dv_in_target": float(vt - AIR),
        "mean_abs_dv_outside_target": float(np.abs(dv[rmask & ~tmask]).mean()),
    }


def image(field, lo, hi, solid, upsample=3):
    tone = np.clip((field - lo) / max(hi - lo, 1e-9), 0, 1)
    rgb = np.stack([0.15 + 0.85 * tone, 0.25 + 0.55 * tone, 0.85 - 0.70 * tone], -1)
    rgb[solid] = 0.12
    return np.kron((rgb * 255).astype(np.uint8), np.ones((upsample, upsample, 1), np.uint8))


def diverging(field, solid, scale, upsample=3):
    t = np.clip(field / max(scale, 1e-12), -1, 1)
    pos, neg = np.clip(t, 0, 1), np.clip(-t, 0, 1)
    rgb = np.stack([1 - 0.2 * pos - 0.85 * neg, 1 - 0.6 * pos - 0.6 * neg, 1 - 0.85 * pos - 0.2 * neg], -1)
    rgb[solid] = 0.12
    return np.kron((rgb * 255).astype(np.uint8), np.ones((upsample, upsample, 1), np.uint8))


def mark(rgb, grid, upsample=3):
    for points, color in ((RECEIVERS, (255, 255, 255)), (np.array(SOURCES), (220, 40, 40))):
        for i, j in grid.index(points):
            rgb[i * upsample:(i + 1) * upsample + 1, j * upsample:(j + 1) * upsample + 1] = color
    return rgb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    rng = np.random.default_rng(0)
    grid, solid = build()
    _g, solid_wrong = build(scale=WRONG_SCALE)
    tmask = target_mask(grid)
    v_bg = velocity(solid)
    v_true = v_bg.copy()
    v_true[tmask & ~solid] = TARGET[2]
    rmask = region_mask(grid, solid)
    G, _c = gaussian_basis(grid, rmask, spacing=0.12, width=0.08)
    v_wrong = velocity(solid_wrong)
    rmask_w = region_mask(grid, solid_wrong)
    Gw, _cw = gaussian_basis(grid, rmask_w, spacing=0.12, width=0.08)
    print("grid", grid.shape, "basis", G.shape[1], flush=True)
    with mp.get_context("fork").Pool(len(SOURCES)) as pool:
        sv_bands = [survey(grid, f0) for f0 in BANDS]
        obs_bands = [record(v_true, sv, pool, rng) for sv in sv_bands]
        check, g0 = gradient_check(v_bg, G, sv_bands[0], obs_bands[0], pool, rng)
        print("gradient check", check, flush=True)
        print("tied mesh", flush=True)
        a, hist = invert(v_bg, G, sv_bands, obs_bands, pool)
        print("mesh under the scale gauge", flush=True)
        aw, hist_w = invert(v_wrong, Gw, sv_bands, obs_bands, pool)
        sweep = []
        for sc in SWEEP:
            _gs, solid_s = build(scale=sc)
            rmask_s = region_mask(grid, solid_s)
            Gs, _cs = gaussian_basis(grid, rmask_s, spacing=0.12, width=0.08)
            print(f"mesh scaled by {sc}", flush=True)
            a_s, hist_s = invert(velocity(solid_s), Gs, sv_bands, obs_bands, pool)
            sweep.append({"scale": sc, "history": hist_s,
                          **summarize(grid, (Gs @ a_s).reshape(grid.shape), tmask, rmask_s)})
    dv = (G @ a).reshape(grid.shape)
    dvw = (Gw @ aw).reshape(grid.shape)
    first = (G @ -g0).reshape(grid.shape)
    result = {
        "world": WORLD,
        "source": "World Labs public Marble example collider, sliced; the recording is simulated",
        "assumptions": {
            "units": "one export unit taken as one meter (the scale study tie)",
            "physics": "2D constant-density acoustics, air 343 m/s, solid cells 1000 m/s",
            "inverse_crime": "the same solver makes and inverts the data; 1% Gaussian noise added",
        },
        "slice_height": HEIGHT,
        "grid": list(grid.shape),
        "dx": DX,
        "sources": len(SOURCES),
        "receivers": int(len(RECEIVERS)),
        "bands_hz": list(BANDS),
        "basis": int(G.shape[1]),
        "target": {"center": TARGET[0].tolist(), "size": TARGET[1], "velocity": TARGET[2]},
        "gradient_check": check,
        "tied": {"history": hist, **summarize(grid, dv, tmask, rmask)},
        "wrong_scale": {"scale": WRONG_SCALE, "history": hist_w, **summarize(grid, dvw, tmask, rmask_w)},
        "scale_sweep": sweep,
        "seconds": time.time() - start,
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "studies_fwi.json").write_text(json.dumps(result, indent=2))
    write_png(OUT / "fwi-true.png", mark(image(v_true, AIR, TARGET[2], solid), grid))
    write_png(OUT / "fwi-start.png", mark(image(v_bg, AIR, TARGET[2], solid), grid))
    write_png(OUT / "fwi-first-gradient.png", mark(diverging(first, solid, np.abs(first[rmask]).max()), grid))
    write_png(OUT / "fwi-recovered.png", mark(image(v_bg + dv, AIR, TARGET[2], solid), grid))
    write_png(OUT / "fwi-wrong-scale.png", mark(image(v_wrong + dvw, AIR, TARGET[2], solid_wrong), grid))
    print(json.dumps({k: result[k] for k in ("tied", "wrong_scale", "seconds")}, indent=1))


if __name__ == "__main__":
    main()
