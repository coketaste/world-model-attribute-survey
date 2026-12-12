# world-model-attribute-survey

world-model-attribute-survey asks which observation determines which physical attribute of a generated 3D world.

A camera constrains visible surfaces. A contact experiment constrains shape, mass, and friction. A recorded wave constrains wave speed and reflectivity. Those are three surveys. They are not one equation, and a photograph is not a shot record. The site states that split, tries the ideas that survive it where the right answer is known, and checks each idea against verified prior work.

The readable site is published at <https://coketaste.github.io/world-model-attribute-survey/> (source in [`site/`](site/)). Start with the overview ([`index.html`](site/index.html)), then the studies ([`studies.html`](site/studies.html)) and the examples ([`experiments.html`](site/experiments.html)). The installable Python package is `wmt`; that import name is the library, not a second project name.

This project starts from open problems that World Labs describes on its own public pages (for example, as its taxonomy post puts it, that "AI-generated geometry can look correct while containing self-intersections or wrong scale that produce nonsensical physics", or that "object shape, weight, and friction may be uncertain") and asks whether geophysical practice could complement that work. It uses public information and small stand-in experiments only; it does not evaluate or compare any company's products. Much of the relevant prior work comes from the vision and robotics communities, which the literature page credits. The ideas are hypotheses to examine, and comments or corrections from World Labs or anyone else are welcome.

The author works at AMD, which World Labs joined in 2026; this is personal research, not an official World Labs or AMD publication (see [`NOTICE.md`](NOTICE.md)). The studies measure World Labs' public Marble example exports; they do not evaluate Marble, Atlas or any other product. Marble's public API is on a published shutdown schedule.

## What was found

The studies take three problems World Labs has stated publicly and measure them the way geophysics does. The recordings are simulated from five public Marble exports, so the numbers show that the methods work on real generated geometry. They are not results about real rooms.

| Problem | Geophysics habit | Result |
|---|---|---|
| How tightly the inputs constrain the world | Resolution analysis | Of the splats that three or more of seven cameras see, 17–22% are still unresolved; the camera count ranks resolution poorly (rank correlation 0.41–0.64). |
| Whether the scale is good enough for physics | Velocity scan and well tie | A 40 cm baseline fixes the scale to 0.8–2.6%. A waveform inversion finds a hidden object at a 2% scale error and loses it at 5%. One check photograph flags a scale-anchor bias above 2.4–5.3%. |
| Which data reveal physical properties | Survey design | Of five push designs, only pushing and releasing in both directions determines mass, friction and the direction of gravity. |

The four examples (resolution, survey, discrepancy, splats) are checks with known answers on the same exports. Almost every idea has verified prior work in vision, graphics or robotics ([`docs/literature/`](docs/literature/)); the studies page says what each part adds.

### Earlier experiments

Four earlier experiments (illumination, robots, alignment, shadows) ran on a stand-in generator with written specifications ([`prereg/`](prereg/)) and are kept in [`results/`](results/) as a record. They were withdrawn from the site because they did not show the geophysics idea they were named for. "Trust map" in those write-ups is the name of an earlier score, not of this project.

## Repository layout

```
site/          static notes. Read index.html, then studies.html, then experiments.html. The other pages are background.
               assets/ holds the shared JS/CSS, SVG figure toolkit and rendered figures (assets/figs/)
src/wmt/       library for world-model-attribute-survey: SPZ reader, tile rasterizer (illumination, Fisher), ICP, stand-in generator, benchmark, per-experiment code
experiments/   runners: studies_poc/ (studies), attribute_poc/ (examples), wp*/ (earlier experiments)
data/          the five public Marble example exports, committed at the owner's request (see NOTICE.md)
prereg/        hypotheses and success criteria written before each run, with dated amendments
results/       write-ups (WP*.md), raw JSON, plots, recorded hashes; see results/README.md
docs/literature/  verified literature maps (also rendered on the site's Literature page)
scripts/       data fetch, site-data build, figure generation (make_figures.py), smoke tests
tests/         pytest suite
```

## Quick start

```
python3 -m venv venv && venv/bin/pip install -e ".[dev,depth]"   # depth = torch + transformers (CPU)
venv/bin/python -m pytest -q
```

No GPU is needed. The Marble exports are already in `data/marble_examples/`; `scripts/fetch_data.py` downloads them again and checks their SHA-256. Intermediate outputs (`out/`) are git-ignored.

## Interactive SEG/EAGE salt demonstration

[`site/salt.html`](site/salt.html), linked from the geophysics primer, displays an actual SEG/EAGE salt-model interior with orbit controls, movable X/Y/depth velocity sections, surface opacity, and schematic survey layouts. Browser assets are included; serve `site/` over HTTP for the interactive viewer. Static previews also work without JavaScript or WebGL.

The original archive was unavailable, so this preview recovers only the unchanged interior of a published EMsig derivative: 0.30–3.66 km depth. It does not invent the overwritten water or basement. The crop and transformation are visible on the page. See [`site/assets/salt/README.md`](site/assets/salt/README.md) for the source, CC BY 4.0 attribution, checksums, and rebuild instructions. `scripts/build_salt_assets.py` also supports the original `SALTF.ZIP` or `Saltf@@` when available. Preparing assets requires the `salt` extra; viewing requires no Python dependencies.

Validation: `node scripts/test_salt.mjs`, `venv/bin/python -m pytest tests/test_salt_assets.py -q`, and browser interaction tests in `scripts/test_salt_browser.cjs` (Playwright; instructions in that file). The viewer presents model geometry and schematic measurement positions, not a seismic simulation or uncertainty result.

## Reproducing the studies and examples

```
export PYTHONPATH=src:experiments/attribute_poc
python3 experiments/attribute_poc/run.py                # examples; writes results/attribute_poc.json
python3 experiments/studies_poc/scale_scan.py           # scale study, about 15 minutes
python3 experiments/studies_poc/imaging_resolution.py   # resolution study
PYTHONPATH=$PYTHONPATH:experiments/studies_poc python3 experiments/studies_poc/covisibility.py  # covisibility check
python3 experiments/studies_poc/anchor_check.py         # anchor check (reads the scale study's results)
python3 experiments/studies_poc/crosstalk_room.py       # push study
python3 experiments/studies_poc/fwi_room.py             # waveform study
python3 experiments/studies_poc/build_data.py           # site/assets/studies/data.js
```

## Reproducing the earlier experiments

```
venv/bin/python experiments/wp0_baseline/reproduce.py                  # ~5 min; also caches the 12 cases in out/cases/ that the others use
OMP_NUM_THREADS=4 venv/bin/python experiments/wp1_robot_benchmark/run.py            # as specified; add --amended for the exploratory run
venv/bin/python experiments/wp2_ot_alignment/run.py tune                            # then: run.py eval --variants A C B, then analyze.py (~45 min)
PYTHONPATH=src OMP_NUM_THREADS=4 venv/bin/python experiments/wp3_shadows/run_wp3.py # then analyze_wp3.py and stress_wp3.py
```

The post-hoc sensitivity runs are `experiments/wp1_robot_benchmark/run_sensitivity.py` and `experiments/wp2_ot_alignment/run_sensitivity.py`. WP2 needs the `wp2` extra (`pip install -e ".[wp2]"`) and a `libusb` shim for open3d; see `results/WP2.md` section 8. Per-job run caches are not committed; rerunning regenerates them.

## Web pages

```
python3 scripts/build_site_data.py       # refresh site/assets/data.js and lit.js from results/ and docs/literature/
python3 scripts/make_figures.py         # regenerate the synthetic-room figures in site/assets/figs/ (about a minute, CPU)
python3 -m http.server -d site 8000      # then open http://localhost:8000 (opening site/index.html directly also works)
```

`scripts/smoke_site.js` loads every page in jsdom (`npm install jsdom`), exercises the controls and exits unsuccessfully on errors; `scripts/test_primer.js` tests the geophysics illustrations' compute code (`node scripts/test_primer.js`). Neither can judge visual appearance.

`scripts/test_site_browser.cjs` uses Playwright/Chromium against a running local server (default `http://127.0.0.1:8765`, override with `SITE_BASE_URL`). It checks every page at desktop and mobile widths, exercises controls and chart/table switches, checks images, anchors and overflow, and verifies that primer rays are visible and section jumps clear the sticky navigation. It saves primer screenshots under `/tmp/wmt-site-review` for visual inspection. Install Playwright separately and run `node scripts/test_site_browser.cjs`; the focused salt-browser suite additionally checks WebGL failure and recovery.

### Publish with GitHub Pages

GitHub Pages' **Deploy from a branch** source only supports `/` and `/docs`.
Use **GitHub Actions** to publish the existing `site/` directory with
[the Pages workflow](.github/workflows/pages.yml); no build step is required.

1. In the repository's **Settings → Pages → Build and deployment**, set
   **Source** to **GitHub Actions**.
2. Commit and push the workflow and all site files to `main`, including
   `site/assets/salt/` and `site/assets/vendor/`. The generated assets must be
   included; the workflow does not download or regenerate them.
3. Open **Actions → Deploy site to GitHub Pages** and check that the run succeeds.
   If the files were already pushed before enabling Pages, select **Run workflow**
   on `main` to deploy manually.

The published home page is
<https://coketaste.github.io/world-model-attribute-survey/> and the salt demo is
<https://coketaste.github.io/world-model-attribute-survey/salt.html>. Do not add `/site/`
to these URLs. Relative links and assets support the repository URL prefix.
Subsequent pushes that change `site/` or the workflow deploy automatically.

### Figures

Figures are generated by this project, including salt visualisations derived from the credited SEG/EAGE model.

- **Diagrams and icons** are inline SVG drawn in JavaScript: `site/assets/viz.js` (`V.diagram`, `V.figure`), `icons.js` (themed icons), `analogy.js` (geophysics-to-vision maps, literature status matrix) and per-page code. Colours come from theme tokens in `style.css`/`figures.css`, so they follow light and dark mode.
- **Rendered figures** in `site/assets/figs/`: `synthetic-room_*.png` come from `scripts/make_figures.py`, which builds a procedural room (no third-party assets) and renders it with `src/wmt/raster.py`; the other PNGs are plots and schematics from this project's experiments. The synthetic room is an illustration, not a World Labs or Marble output.
- **Salt visualisations** in `site/assets/salt/` derive from the SEG/EAGE model interior recovered from the EMsig derivative; see [the asset provenance and licence](site/assets/salt/README.md).
- Text alternatives or captions accompany each figure; when adding one, check it in light and dark mode and with the keyboard.

## Limits and provenance

- The studies and examples use five public Marble example exports, one export and one camera position each. The numbers describe these files, not generated worlds in general. Their second views, pushes and room impulse responses are simulated from the exports; no real measurement was taken. No paid API was used.
- The five exports are committed unmodified in `data/marble_examples/`, and `site/assets/marble-demo/` and `site/assets/studies/` hold figures derived from them. They are World Labs content with no stated licence and are not covered by this project's licences; check World Labs' terms before reuse. See [`NOTICE.md`](NOTICE.md) for attributions and third-party licences.
- The earlier experiments used a stand-in generator (a public depth network plus a room-box rule) on 12 cases from 3 worlds. Their specifications were written before each run but not committed beforehand, so that record is self-attested; post-hoc changes are labelled exploratory.

## Licences

- Code: MIT License ([`LICENSE`](LICENSE)).
- Text, documentation, results write-ups, site content and original figures: Creative Commons Attribution 4.0 International ([`LICENSE-CC-BY-4.0.txt`](LICENSE-CC-BY-4.0.txt)).
- Third-party material (short quotations from public pages, and the components listed in [`NOTICE.md`](NOTICE.md)) is not covered by either licence and remains under its owners' terms.

To request a change or removal of anything referenced here, open an issue.
