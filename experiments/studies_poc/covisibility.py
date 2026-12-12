"""Covisibility is coverage, not resolution: splats seen by several cameras can still be unresolved.

Atlas places a task between reconstruction and generation by how many target
pixels at least one input sees (covisibility). Seismic tomography uses the same
kind of count, ray coverage, and Fichtner and Trampert (2011) show it is not the
resolution. This runs the exact color resolution R of the resolution study on
the seven-camera survey and compares it with the number of cameras that see
each splat.

    PYTHONPATH=src:experiments/attribute_poc python3 experiments/studies_poc/covisibility.py
"""
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import spearmanr

from imaging_resolution import EPS_FRACTION, FOV, H, SURVEYS, TARGET, W
from wmt.raster import covariances, intrinsics, look_at
from wmt.spz_io import read_spz
from wmt.study_imaging import resolution_diagonal, weight_matrix
from wmt.world_example import DATA, WORLDS

ROOT = Path(__file__).resolve().parents[2]
SURVEY = "seven cameras"


def analyse(scene, eyes, k):
    Ws = [weight_matrix(scene, *look_at(e, TARGET), k, W, H) for e in eyes]
    Wall = sparse.vstack(Ws).tocsc()
    touched = np.nonzero(Wall.getnnz(0) > 0)[0]
    cameras_seeing = sum((Wc.tocsc()[:, touched].getnnz(0) > 0).astype(int) for Wc in Ws)
    pixels_painted = Wall[:, touched].getnnz(0)
    Wt = Wall[:, touched]
    Hm = (Wt.T @ Wt).toarray()
    dh = np.diag(Hm).copy()
    eps = EPS_FRACTION * float(np.median(dh))
    dr, *_ = resolution_diagonal(Hm, eps)
    return cameras_seeing, pixels_painted, dh, dr, dh / (dh + eps) - dr


def main():
    k = intrinsics(W, H, FOV)
    eyes = SURVEYS[SURVEY]
    worlds = []
    for name, label in WORLDS:
        scene = read_spz(DATA / f"{name}_500k.spz")
        scene["cov3d"] = covariances(scene["scales"], scene["quats"])
        seen, painted, dh, dr, loss = analyse(scene, eyes, k)
        by_count = []
        for n in range(1, len(eyes) + 1):
            m = seen == n
            if m.sum():
                by_count.append({"cameras": n, "splats": int(m.sum()),
                                 "unresolved_r_below_0.5": float((dr[m] < 0.5).mean()),
                                 "loss_over_0.2": float((loss[m] > 0.2).mean()),
                                 "median_r": float(np.median(dr[m]))})
        multi = seen >= 3
        row = {"world": name, "label": label, "splats": int(len(dr)),
               "seen_by_3_or_more": int(multi.sum()),
               "seen_by_3_or_more_but_unresolved": float((dr[multi] < 0.5).mean()),
               "seen_by_3_or_more_loss_over_0.2": float((loss[multi] > 0.2).mean()),
               "spearman_cameras_vs_r": float(spearmanr(seen, dr).statistic),
               "spearman_pixels_vs_r": float(spearmanr(painted, dr).statistic),
               "spearman_weight_vs_r": float(spearmanr(dh, dr).statistic),
               "by_cameras": by_count}
        worlds.append(row)
        print(label, {key: (round(v, 3) if isinstance(v, float) else v) for key, v in row.items() if key != "by_cameras"}, flush=True)
        for b in by_count:
            print("   ", b, flush=True)
    result = {"survey": SURVEY, "cameras": eyes, "window": {"target": TARGET, "fov_deg": FOV, "pixels": [W, H]},
              "eps_rule": f"{EPS_FRACTION} x median color weight", "unresolved_rule": "R_ii < 0.5", "worlds": worlds}
    (ROOT / "results" / "studies_covisibility.json").write_text(json.dumps(result, indent=2))
    print("COVIS_DONE")


if __name__ == "__main__":
    main()
