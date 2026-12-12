"""Build site/assets/data.js from results/*.json so the web pages always match the recorded results.

Usage: python scripts/build_site_data.py
"""
import json
import math
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = (pathlib.Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else ROOT / "site" / "assets") / "data.js"


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def num(x, nd=5):
    """JSON-safe number: inf/nan -> None."""
    if x is None or (isinstance(x, float) and (math.isinf(x) or math.isnan(x))):
        return None
    return round(float(x), nd)


def wp2():
    d = load("wp2_analysis.json")
    if d is None:
        return None
    levels = ["0.1", "0.2", "0.35", "0.5", "0.75", "1.0", "1.5", "2.0"]
    out = {}
    for var in ("A", "B", "C"):
        v = d[var]
        methods = [m for m in v["methods"] if m != "fpfh"]
        curves = {tol: {m: [num(v["curves"][f"succ_{tol}/{m}"][lv]["rate"], 4) for lv in levels] for m in methods} for tol in ("strict", "coarse")}
        basins = {tol: {m: num(v["basins"][f"succ_{tol}/{m}"]["mean"], 4) for m in methods} for tol in ("strict", "coarse")}
        comps = {}
        for tol in ("strict", "coarse"):
            for other in ("icp", "p2plane"):
                key = f"succ_{tol}: ot vs icp" if other == "icp" else f"succ_{tol}: p2plane vs icp"
                b = v["comparisons"][key]["basin"]
                comps[f"{tol}:{'ot' if other == 'icp' else 'p2plane'}_vs_icp"] = {k: num(b[k], 4) for k in ("ratio", "ratio_lo", "ratio_hi", "diff", "diff_lo", "diff_hi")}
        out[var] = dict(curves=curves, basins=basins, comparisons=comps, passed=bool(v["criterion"]["passed"]),
                        accuracy_ratio=num(v["criterion"]["accuracy_ratio"], 3), accuracy_n=v["criterion"]["accuracy_n"])
    sens = load("wp2_sensitivity_analysis.json")
    if sens is not None:
        keys = ("diff", "diff_lo", "diff_hi", "ratio", "ratio_lo", "ratio_hi")
        out["sensitivity"] = {tol: dict(
            basins={m: num(sens["C"][tol]["basin_mean"][m], 4) for m in ("icp", "p2plane", "ot10", "ot30", "ot100", "ot100+icp")},
            vs_icp={m: {k: num(sens["C"][tol]["comparisons"][f"{m} vs icp"]["basin"][k], 4) for k in keys} for m in ("ot10", "ot30", "ot100", "ot100+icp", "p2plane")})
            for tol in ("strict", "coarse")}
    out["levels"] = [float(x) for x in levels]
    fp = d["A"]["curves"]["succ_strict/fpfh"]
    out["fpfh_total_runs"] = int(sum(fp[lv]["n"] for lv in levels))
    out["fpfh_success_runs"] = int(round(sum(fp[lv]["rate"] * fp[lv]["n"] for lv in levels)))
    return out


def lit():
    """Last fenced json block of each literature map in docs/literature/ (empty list if the file is missing)."""
    out = {}
    for key, name in (("imaging", "LITERATURE-IMAGING.md"), ("physical", "LITERATURE-PHYSICAL-AI.md")):
        p = ROOT / "docs" / "literature" / name
        blocks = re.findall(r"```json\n(.*?)```", p.read_text(), re.S) if p.exists() else []
        out[key] = json.loads(blocks[-1]) if blocks else []
    return out


LIT = lit()
(OUT.parent / "lit.js").write_text("window.WMT_LIT = " + json.dumps(LIT, separators=(",", ":")) + ";\n")
print(f"wrote lit.js: imaging rows {len(LIT['imaging'])}, physical rows {len(LIT['physical'])}")

data = dict(wp2=wp2())
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("window.WMT = " + json.dumps(data, separators=(",", ":"), default=str) + ";\n")
print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB); wp2 {'present' if data['wp2'] else 'pending'}")
