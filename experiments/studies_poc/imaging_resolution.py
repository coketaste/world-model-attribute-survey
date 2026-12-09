"""Study 2 proof of concept: color resolution versus color weight on a Marble export.

    PYTHONPATH=src:experiments/attribute_poc python3 experiments/studies_poc/imaging_resolution.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from figures import write_png
from wmt.raster import covariances, intrinsics, look_at, render
from wmt.spz_io import read_spz
from wmt.study_imaging import psf, resolution_diagonal, weight_matrix
from wmt.world_example import DATA, WORLDS

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "site" / "assets" / "studies"
WORLD = "rustic_kitchen_with_natural_light"
TARGET = (0.0, 0.0, 2.5)
W, H, FOV = 64, 48, 20.0
EPS_FRACTION = 0.01
EPS_SWEEP = (0.001, 0.01, 0.1)
SURVEYS = {
    "one camera": [(0.0, 0.0, 0.0)],
    "three cameras": [(0.0, 0.0, 0.0), (-0.3, 0.0, 0.0), (0.3, 0.0, 0.0)],
    "seven cameras": [(0.0, 0.0, 0.0), (-0.3, 0.0, 0.0), (0.3, 0.0, 0.0), (-0.6, 0.0, 0.2),
                      (0.6, 0.0, 0.2), (0.0, -0.25, 0.0), (0.0, 0.25, 0.0)],
}


def ramp(t):
    t = np.clip(t, 0, 1)
    return np.stack([0.15 + 0.85 * t, 0.25 + 0.55 * t, 0.85 - 0.70 * t], -1).astype(np.float32)


def analyse(scene, eyes, k, eps_fraction=EPS_FRACTION):
    Ws = [weight_matrix(scene, *look_at(e, TARGET), k, W, H) for e in eyes]
    Wall = Ws[0]
    for extra in Ws[1:]:
        from scipy import sparse
        Wall = sparse.vstack([Wall, extra])
    touched = np.nonzero(Wall.getnnz(0) > 0)[0]
    Ws_t = Wall[:, touched].tocsc()
    Hm = (Ws_t.T @ Ws_t).toarray()
    diag_h = np.diag(Hm).copy()
    eps = eps_fraction * float(np.median(diag_h))
    diag_r, _lam, V, filt = resolution_diagonal(Hm, eps)
    return touched, diag_h, diag_r, V, filt, eps


def psf_stats(V, filt, i, centers):
    col = psf(V, filt, i)
    weight = np.abs(col)
    spread = float(weight.sum() ** 2 / (weight ** 2).sum())
    dist = np.linalg.norm(centers - centers[i], axis=1)
    return {"r_ii": float(col[i]), "effective_primitives": spread,
            "weighted_distance": float((weight * dist).sum() / weight.sum()),
            "share_outside_itself": float(1 - weight[i] / weight.sum())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scene = read_spz(DATA / f"{WORLD}_500k.spz")
    scene["cov3d"] = covariances(scene["scales"], scene["quats"])
    k = intrinsics(W, H, FOV)
    k_fig = intrinsics(192, 144, FOV)
    cam = look_at((0.0, 0.0, 0.0), TARGET)
    write_png(OUT / "imaging-window.png", (np.clip(render(scene, *cam, k_fig, 192, 144)["image"], 0, 1) * 255).astype(np.uint8))
    rows = {}
    for label, eyes in SURVEYS.items():
        touched, dh, dr, V, filt, eps = analyse(scene, eyes, k)
        top = dh >= np.quantile(dh, 0.75)
        isolated = dh / (dh + eps)
        loss = isolated - dr
        upper = dh >= np.median(dh)
        examples_idx = [int(np.argmax(np.where(upper, loss, -1)))] + np.nonzero(top & (dr > 0.9))[0][:1].tolist()
        rows[label] = {
            "cameras": len(eyes), "primitives_touched": int(len(touched)), "eps": eps,
            "resolved_over_0.5": float((dr > 0.5).mean()),
            "resolved_over_0.9": float((dr > 0.9).mean()),
            "spearman_weight_vs_resolution": float(spearmanr(dh, dr).statistic),
            "top_quartile_weight_but_unresolved": float((top & (dr < 0.5)).sum() / top.sum()),
            "mean_resolution_top_quartile_weight": float(dr[top].mean()),
            "mean_crosstalk_loss": float(loss.mean()),
            "upper_half_weight_loss_over_0.2": float((loss[upper] > 0.2).mean()),
            "upper_half_weight_loss_over_0.5": float((loss[upper] > 0.5).mean()),
            "psf_examples": [psf_stats(V, filt, i, scene["centers"][touched]) for i in examples_idx],
            "scatter": {"weight": dh[::max(1, len(dh) // 600)].tolist(), "resolution": dr[::max(1, len(dr) // 600)].tolist()},
        }
        colors_r = np.full((len(scene["centers"]), 3), 0.9, np.float32)
        colors_h = colors_r.copy()
        colors_l = colors_r.copy()
        colors_r[touched] = ramp(dr)
        colors_l[touched] = ramp(loss / 0.5)
        write_png(OUT / f"imaging-crosstalk-{label.replace(' ', '-')}.png", (np.clip(render(scene, *cam, k_fig, 192, 144, colors=colors_l, bg=0.9)["image"], 0, 1) * 255).astype(np.uint8))
        colors_h[touched] = ramp(dh / np.quantile(dh, 0.98))
        slug = label.replace(" ", "-")
        write_png(OUT / f"imaging-resolution-{slug}.png", (np.clip(render(scene, *cam, k_fig, 192, 144, colors=colors_r, bg=0.9)["image"], 0, 1) * 255).astype(np.uint8))
        write_png(OUT / f"imaging-weight-{slug}.png", (np.clip(render(scene, *cam, k_fig, 192, 144, colors=colors_h, bg=0.9)["image"], 0, 1) * 255).astype(np.uint8))
        print(label, {key: val for key, val in rows[label].items() if key not in ("scatter", "psf_examples")}, flush=True)
        print("  psf", rows[label]["psf_examples"], flush=True)
    worlds = []
    for name, label in WORLDS:
        sc = read_spz(DATA / f"{name}_500k.spz")
        sc["cov3d"] = covariances(sc["scales"], sc["quats"])
        for survey in ("one camera", "seven cameras"):
            for frac in EPS_SWEEP:
                _t, dh, dr, _V, _f, eps = analyse(sc, SURVEYS[survey], k, frac)
                loss = dh / (dh + eps) - dr
                upper = dh >= np.median(dh)
                worlds.append({"world": name, "label": label, "survey": survey, "eps_fraction": frac,
                               "primitives_touched": int(len(dh)),
                               "resolved_over_0.5": float((dr > 0.5).mean()),
                               "spearman_weight_vs_resolution": float(spearmanr(dh, dr).statistic),
                               "upper_half_weight_loss_over_0.2": float((loss[upper] > 0.2).mean())})
                print(label, survey, frac, {k2: round(v, 3) for k2, v in worlds[-1].items() if isinstance(v, float)}, flush=True)
    result = {"world": WORLD, "source": "World Labs public Marble example export",
              "window": {"target": TARGET, "fov_deg": FOV, "pixels": [W, H]},
              "eps_rule": f"{EPS_FRACTION} x median color weight", "surveys": rows,
              "eps_sweep": list(EPS_SWEEP), "worlds": worlds}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "studies_imaging.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
