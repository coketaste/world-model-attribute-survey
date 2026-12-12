"""Scale study proof of concept: a scale scan on five public Marble exports.

    PYTHONPATH=src:experiments/attribute_poc python3 experiments/studies_poc/scale_scan.py
"""
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from figures import write_png
from wmt.spz_io import read_spz
from wmt.study_velocity import NOISE, jittered, pick_with_mismatch, prepare, scale_std, scan, view
from wmt.world_example import DATA, WORLDS

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "site" / "assets" / "studies"
K_TRUE = 0.8
BASELINES = (0.0, 0.05, 0.1, 0.2, 0.4)
SCANS = (0.0, 0.1, 0.4)
TRIALS = np.round(np.arange(0.4, 1.61, 0.04), 2)
FINE = np.round(np.arange(0.6, 1.001, 0.02), 2)
MISMATCH_SEEDS = (2, 3, 4, 5, 6)
MISMATCH = {"position": 0.02, "color": 0.05}
PARALLAX_FIGURES = ("rustic_kitchen_with_natural_light", "elegant_library_with_fireplace", "narrow_european_cobblestone_lane")


def one(world):
    name, label = world
    scene = prepare(read_spz(DATA / f"{name}_500k.spz"))
    rng = np.random.default_rng(1)
    std = {str(b): scale_std(scene, K_TRUE, b)[0] for b in BASELINES}
    curves = {str(b): scan(scene, K_TRUE, b, TRIALS, rng) for b in SCANS}
    picks = {b: float(TRIALS[int(np.argmin(c))]) for b, c in curves.items()}
    errors = {str(b): [] for b in BASELINES[1:]}
    for seed in MISMATCH_SEEDS:
        real = jittered(scene, np.random.default_rng(seed), **MISMATCH)
        for b in BASELINES[1:]:
            k_hat, _curve = pick_with_mismatch(scene, real, K_TRUE, b, FINE)
            errors[str(b)].append(abs(k_hat - K_TRUE) / K_TRUE)
    mismatch = {b: {"relative_error": float(np.median(e)), "min": float(min(e)), "max": float(max(e)), "all": e}
                for b, e in errors.items()}
    local_minima = {b: int(np.sum((np.diff(np.sign(np.diff(c))) > 0))) for b, c in curves.items()}
    if name in PARALLAX_FIGURES:
        near, far = view(scene, 0.0), view(scene, K_TRUE * 0.2)
        diff = np.clip(np.abs(far - near).mean(-1) * 4, 0, 1)
        write_png(OUT / f"scale-parallax-{name.replace('_', '-')}.png", (np.stack([1 - 0.2 * diff, 1 - 0.6 * diff, 1 - 0.85 * diff], -1) * 255).astype(np.uint8))
    return {"world": name, "label": label, "k_std": std, "curves": curves, "picks": picks, "mismatch": mismatch,
            "local_minima": local_minima, "flat_at_zero_baseline": float(np.ptp(curves["0.0"]))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    worlds = [w for w in WORLDS if (DATA / f"{w[0]}_500k.spz").is_file()]
    with mp.get_context("fork").Pool(len(worlds)) as pool:
        rows = pool.map(one, worlds)
    result = {
        "source": "World Labs public Marble example exports; the second view is rendered from the export",
        "k_true": K_TRUE, "noise": NOISE, "baselines_m": list(BASELINES), "mismatch_model": MISMATCH, "mismatch_seeds": list(MISMATCH_SEEDS),
        "trials": TRIALS.tolist(), "worlds": rows,
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "studies_scale.json").write_text(json.dumps(result, indent=2))
    for r in rows:
        print(r["label"], {b: f"{s:.4f}" for b, s in r["k_std"].items()}, r["picks"], r["local_minima"], r["flat_at_zero_baseline"],
              {b: round(m["relative_error"], 4) for b, m in r["mismatch"].items()})


if __name__ == "__main__":
    main()
