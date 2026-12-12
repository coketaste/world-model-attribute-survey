"""Write site/assets/studies/data.js from the results/studies_*.json files.

    python3 experiments/studies_poc/build_data.py
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def clean(x):
    if isinstance(x, float):
        return None if math.isinf(x) or math.isnan(x) else round(x, 6)
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return x


def load(name):
    return json.loads((ROOT / "results" / name).read_text())


def main():
    scale = load("studies_scale.json")
    imaging = load("studies_imaging.json")
    crosstalk = load("studies_crosstalk.json")
    fwi = load("studies_fwi.json")
    for survey in imaging["surveys"].values():
        survey.pop("scatter", None)
    data = {"scale": scale, "imaging": imaging, "crosstalk": crosstalk, "fwi": fwi,
            "covisibility": load("studies_covisibility.json"), "anchor": load("studies_anchor.json")}
    out = ROOT / "site" / "assets" / "studies" / "data.js"
    out.write_text("window.STUDIES = " + json.dumps(clean(data), separators=(",", ":")) + ";\n")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
