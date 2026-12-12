"""Proof of concept for the attribute examples (resolution, survey, discrepancy, splats). Writes results/attribute_poc.json."""
import json
from pathlib import Path

from wmt.attribute_survey import G, push, push_family, survey, wrong_friction_model
from wmt.resolution import spike_test
from wmt.export_surface import exports_available, measure_exports
from wmt.splat_attribute import measure_primitives
from wmt.world_example import available, measure_all

ROOT = Path(__file__).resolve().parents[2]


def main():
    modes = spike_test()
    picture = {
        name: {"sensitivity": float(value), "moves_the_picture": bool(float(value) > 1e-8)}
        for name, value in modes.items()
    }
    design = survey()
    clean = {}
    for name, row in design.items():
        clean[name] = {key: (float(val) if isinstance(val, float) else int(val)) for key, val in row.items()}
    fit = wrong_friction_model()
    forces = [10.0, 15.0, 20.0, 30.0]
    truth = [push(2.0, 0.4, force) for force in forces]
    guessed = [force / fit["mass_hat"] for force in forces]
    payload = {
        "picture": picture,
        "survey": clean,
        "fit": {key: float(val) for key, val in fit.items()},
        "curves": {"force": forces, "truth": truth, "frictionless": guessed},
        "constants": {"mass": 2.0, "friction": 0.4, "g": G},
        "family": push_family(),
    }
    payload["worlds"] = measure_all() if available() else []
    payload["exports"] = measure_exports() if exports_available() else []
    payload["primitives"] = measure_primitives() if exports_available() else []
    out = ROOT / "results" / "attribute_poc.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(out)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
