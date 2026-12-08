# docs/literature/

Verified literature maps for world-model-attribute-survey. They record what already exists so a seismic habit is not presented as a new method for world models.

| File | What it is |
|---|---|
| `LITERATURE-IMAGING.md` | Seismic-imaging concepts paired with their existing counterparts in vision, graphics and imaging, with verified references and a machine-readable JSON block. |
| `LITERATURE-PHYSICAL-AI.md` | Short attributed excerpts of what World Labs' public pages describe, with URLs, and the physical-AI literature around a geophysicist's skills, also with a JSON block. |
| `WORLD-MODELS-AND-FWI.md` | A 7 December 2026 survey of recent world-model publications against full-waveform inversion. Not loaded into the Literature page. |

`scripts/build_site_data.py` reads the last fenced `json` block of each file to build `site/assets/lit.js` for the Literature page; keep that block valid if you edit them.

Verification limits: no general web search was available, so references were checked through the arXiv, Crossref and Semantic Scholar interfaces; "not found in this search" never means "does not exist". World Labs excerpts came through a summarising fetch tool, so re-check any quotation against the primary page before reusing it.
