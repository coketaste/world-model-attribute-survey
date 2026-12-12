"""Push study proof of concept: identifiability of mass, friction and gravity angle on a Marble floor.

    PYTHONPATH=src:experiments/attribute_poc python3 experiments/studies_poc/crosstalk_room.py
"""
import json
from pathlib import Path

import numpy as np

from wmt.export_surface import collider_path, read_collider
from wmt.study_crosstalk import (G, card, designs, jacobian, one_push_family, push, release,
                                 stop_distance, floor_plane)
from wmt.study_fwi import Grid, rasterize, slice_segments
from wmt.world_example import WORLDS

ROOT = Path(__file__).resolve().parents[2]
WORLD = "rustic_kitchen_with_natural_light"
TRUTH = np.array([2.0, 0.4, 0.0])
START_Z, BOX_HALF = 0.6, 0.15
TASK = {"F": 15.0, "T": 0.5}


def free_run(positions, faces, plane, z0=START_Z, clearance=0.1):
    """Distance along +z from the box to the first collider crossing just above the floor."""
    height = plane["c"] + plane["b"] * z0 - clearance
    seg = slice_segments(positions, faces, height)
    grid = Grid(np.array([-1.0, z0]), np.array([1.0, z0 + 6.0]), 0.02, 0)
    keep = np.all((seg[:, :, 0] > -1.0) & (seg[:, :, 0] < 1.0) & (seg[:, :, 1] > z0) & (seg[:, :, 1] < z0 + 6.0), axis=1)
    solid = rasterize(grid, seg[keep], thick=0)
    col = solid[grid.index([[0.0, z0]])[0][0]]
    hit = np.nonzero(col)[0]
    return float(hit[0] * grid.dx) if len(hit) else float("inf"), float(height)


def wrong_gravity_fit(theta_assumed, F=10.0):
    """Fit (m, mu) from a noiseless push and release while holding the gravity angle wrong."""
    a1 = push(F, *TRUTH)
    d = release(TRUTH[1], TRUTH[2])
    mu = (d - G * np.sin(theta_assumed)) / (G * np.cos(theta_assumed))
    m = F / (a1 + mu * G * np.cos(theta_assumed) + G * np.sin(theta_assumed))
    return float(m), float(mu)


def gradient(direction):
    h = 1e-6
    return np.array([(stop_distance(*(TRUTH + e), **TASK, direction=direction)
                      - stop_distance(*(TRUTH - e), **TASK, direction=direction)) / (2 * h) for e in np.eye(3) * h])


def predictive(obs):
    c = card(obs, TRUTH)
    for key, direction in (("forward", 1), ("backward", -1)):
        g = gradient(direction)
        if c["rank"] == len(TRUTH):
            cov = np.linalg.inv(jacobian(obs, TRUTH).T @ jacobian(obs, TRUTH))
            c[f"stop_std_{key}"] = float(np.sqrt(g @ cov @ g))
        else:
            c[f"stop_moves_along_null_{key}"] = [float(g @ np.array(v)) for v in c["null_vectors"]]
    return c


def main():
    floors = []
    for name, label in WORLDS:
        p, f, has_mass, has_friction = read_collider(collider_path(name))
        floors.append({"world": name, "label": label, "has_mass": has_mass, "has_friction": has_friction, **floor_plane(p, f)})
    positions, faces, _m, _f = read_collider(collider_path(WORLD))
    plane = next(r for r in floors if r["world"] == WORLD)
    run, height = free_run(positions, faces, plane)
    cards = {name: predictive(obs) for name, obs in designs().items()}
    masses, mus = one_push_family(*TRUTH, theta_assumed=0.0)
    stops = [stop_distance(m, mu, 0.0, **TASK) for m, mu in zip(masses, mus)]
    limit = run - BOX_HALF
    theta_export = np.radians(plane["rise_along_z_deg"])
    m_w, mu_w = wrong_gravity_fit(theta_export)
    result = {
        "source": "World Labs public Marble example colliders; the pushes are simulated",
        "assumptions": {"units": "one export unit taken as one meter (the scale study tie)",
                        "gravity": "truth is normal to the fitted floor; the export y axis is the camera's down",
                        "noise": "acceleration 0.05 m/s^2, weight 0.5 N"},
        "floors": floors,
        "world": WORLD,
        "truth": dict(zip(("m", "mu", "theta"), TRUTH.tolist())),
        "task": {**TASK, "start_z": START_Z, "free_run": run, "slice_height": height, "allowed_stop": limit,
                 "true_stop": stop_distance(*TRUTH, **TASK)},
        "designs": cards,
        "one_push_family": {"mass": masses[::10].tolist(), "mu": mus[::10].tolist(),
                            "stop": [s for s in stops[::10]],
                            "fraction_that_hit": float(np.mean(np.array(stops) > limit)),
                            "stop_range": [float(min(stops)), float(max(stops))]},
        "export_axis_as_gravity": {
            "theta_deg": plane["rise_along_z_deg"],
            "extra_acceleration": float(G * np.sin(theta_export)),
            "fit_m": m_w, "fit_mu": mu_w,
            "predicted_stop": stop_distance(m_w, mu_w, theta_export, **TASK),
            "stop_if_simulated_with_true_gravity": stop_distance(m_w, mu_w, 0.0, **TASK),
            "predicted_backward_stop": stop_distance(m_w, mu_w, theta_export, **TASK, direction=-1),
            "true_backward_stop": stop_distance(*TRUTH, **TASK, direction=-1),
        },
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "studies_crosstalk.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("task", "one_push_family", "export_axis_as_gravity")}, indent=1))
    for name, c in cards.items():
        print(name, c["rank"], [round(s, 2) for s in c["singular_values"]], c.get("std"),
              {k: v for k, v in c.items() if k.startswith("stop_")})
    for r in floors:
        print(r["label"], round(r["tilt_deg"], 2), round(r["rise_along_z_deg"], 2), r["triangles"], r["has_mass"], r["has_friction"])


if __name__ == "__main__":
    main()
