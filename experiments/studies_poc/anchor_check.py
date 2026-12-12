"""Scale anchors as well ties, and one extra photograph as the check shot.

Atlas locks the scale of a single view with scale anchors: depths of selected
pixels, taken from a monocular metric-depth estimate. The output scale is then
exactly the anchors' scale, so an anchor bias b becomes a scale error b, and
no single view can reveal it (the projective gauge). In seismic practice a well
tie is checked against an independent measurement. Here the check is one
photograph a known baseline away, scanned as in the scale study.

The check photograph's own error on stand-in room s is e_s, with e_max the
largest over the five stand-ins. It disagrees with the anchors by |b - e_s|,
at least b - e_max, so any bias b > 2 e_max is flagged on every stand-in.
No new renders: this reads results/studies_scale.json.

    python3 experiments/studies_poc/anchor_check.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIASES = (0.01, 0.02, 0.05, 0.1, 0.2)
OBJECT_LOST_AT = 0.05


def main():
    scale = json.loads((ROOT / "results" / "studies_scale.json").read_text())
    rows = []
    for w in scale["worlds"]:
        per_baseline = {}
        for b, m in w["mismatch"].items():
            e_max = max(m["all"])
            per_baseline[b] = {"check_error_max": e_max, "flagged_above": 2 * e_max,
                               "flags": {str(x): x > 2 * e_max for x in BIASES}}
        rows.append({"world": w["world"], "label": w["label"], "baselines": per_baseline})
        print(w["label"], {b: round(v["flagged_above"], 4) for b, v in per_baseline.items()})
    out = {"source": "results/studies_scale.json", "rule": "bias b flagged on every stand-in when b > 2 * max_s e_s",
           "biases": list(BIASES), "object_lost_at_scale_error": OBJECT_LOST_AT, "worlds": rows}
    (ROOT / "results" / "studies_anchor.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
