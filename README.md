# Emotional signatures of psychoactive drugs

A computational affect analysis of first-person trip reports from the
[Erowid Experience Vault](https://erowid.org/experiences/). For each of 34
substances, reports are pooled into a per-drug corpus and scored with several
complementary sentiment methods to surface each drug's latent emotional
signature.

**[View the interactive report →](https://mdmornin.github.io/erowid-sentiment-analysis/)**
(served by GitHub Pages from `report.html`; `index.html` redirects to it). You can
also download [`report.html`](report.html) and open it locally. It is a
self-contained page (no network needed) with interactive charts, table views and
light/dark themes.

## What the analysis does

| Layer | Method | Output |
|---|---|---|
| Basic emotions | [NRC Emotion Lexicon](https://saifmohammad.com/WebPages/NRC-Emotion-Lexicon.htm) (Plutchik's 8 emotions + valence), via `nrclex` | hits per 1,000 words |
| Altered-state affect | Custom 13-dimension stem lexicon (awe, dissociation, delirium, craving, somatic distress, …) in `analyze.py` | hits per 1,000 words |
| Valence & arcs | [VADER](https://github.com/cjhutto/vaderSentiment) per sentence: mean, volatility, 10-segment narrative arc | scores with bootstrap 95% CIs |
| Latent states | NMF (k = 8) on TF-IDF over affective vocabulary only | per-report mixture of 8 emotional states |
| Distinctive words | Weighted log-odds with informative Dirichlet prior (Monroe et al., 2008) | top words per drug, z > 1.96 |
| Map of experiences | all-mpnet-base-v2 embeddings with drug names masked, then UMAP | animated map of every report, plus nearest-neighbour statistics |
| Validation | Measures vs. Erowid editors' categories (Bad Trips, Mystical Experiences, …) | sanity check the scores track human labels |

Drugs are compared on z-scored signatures and clustered by cosine distance.

## Repository layout

```
scrape.py             collect report IDs per drug, sample, fetch, keep single-substance reports
analyze.py            all scoring, latent factors and validation -> data/analysis.json
mapdata.py            embeddings, UMAP layouts and outlines for the map -> data/map.json
map.js                the animated map (canvas), inlined into the report
build_report.py       inject data/analysis.json, data/map.json and map.js into report_template.html -> report.html
report_template.html  the report page (vanilla JS + SVG, no dependencies)
factor_labels.json    human-readable names for the 8 latent factors (assigned after reading top words)
data/analysis.json    aggregate results (scores, IDs, titles; no report text)
data/map.json         map coordinates and outlines (no report text)
report.html           the built report
```

## Reproducing

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Windows; use .venv/bin/python elsewhere
.venv/Scripts/python scrape.py 250      # max reports per drug; slow by design (4 s between requests)
.venv/Scripts/python analyze.py
.venv/Scripts/python build_report.py
```

The map needs a CUDA GPU and `requirements-map.txt`. `data/map.json` is committed, so this is only needed
when the reports change (about 5 minutes; `umap10` and `loose` can run side by side):

```bash
.venv/Scripts/python mapdata.py embed
.venv/Scripts/python mapdata.py umap10
.venv/Scripts/python mapdata.py loose
.venv/Scripts/python mapdata.py build
```

`scrape.py` caches every page under `data/cache/`, so re-runs only fetch what is
missing. It stops immediately if Erowid returns HTTP 403 rather than retrying
through it. Wait a while and re-run to resume. After re-running `analyze.py`,
check the printed top words per latent factor and update `factor_labels.json`,
because NMF factor order and content can shift with new data.

## Data & permissions

Erowid's robots.txt states that crawling, and publishing analysis of their data,
require written permission from Erowid Center. This project was run with that
permission. Raw report text (`data/cache/`, `data/reports*.jsonl`) is © Erowid
Center and the report authors and is **git-ignored and not redistributed**. The
committed outputs contain only aggregate scores, report IDs and titles, and the
report links back to the originals on erowid.org.

## Limitations

Erowid reports are self-selected, retrospective and editor-accepted, so they
are not a random sample of experiences. Lexicon methods count words, not
meaning, and handle negation, sarcasm and reported speech only partly. Treat
contrasts between drug classes as more reliable than exact rankings between
neighbouring drugs. This is a descriptive text analysis, not evidence about
drug safety or effects.

## Companion project

[`neuro-history`](https://github.com/mdmornin/neuro-history) (private repo, checked out locally in `neuro_history/`) applies the same corpus text-mining approach to a
different question: the history of the philosophical and theoretical frameworks behind
neuroscience from 1900 to 2024, using the open OpenAlex catalogue.
