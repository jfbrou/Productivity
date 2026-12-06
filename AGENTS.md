# AGENTS.md

This file provides guidance to Codex (Codex.ai/code) when working with code in this repository.

## Project Overview

Academic research project analyzing Canada's post-2000 productivity growth slowdown. Decomposes aggregate TFP (total-factor productivity) growth into within-industry productivity, structural change (Baumol effects), and factor reallocation using an industry-level accounting framework (1961–2019). Includes U.S. comparison. Based on Hulten's theorem and the Baqaee-Farhi framework.

**Author:** Jean-Félix Brouillette (HEC Montréal)

## Repository Structure

- **`code/`** — Python analysis scripts. `productivity.py` runs the main analysis, `io_can.py` processes input-output tables, and `fake.py` generates simulated panel data.
- **`paper/`** — LaTeX source and PDFs. `main.tex` assembles the research paper from section files. `note.tex` is the French-language CPP note. Both use the root `references.bib`.
- **`data/`** — Ignored Dropbox-backed inputs and outputs, including the Statistics Canada HDF5 cache.
- **`figures/`** — Generated PNG charts referenced by LaTeX as `../figures/`.
- **`tables/`** — Generated LaTeX table fragments and the CPP note’s computed values.
- **`notes/`** — Project notes and reviews.
- **`literature/`** — Ignored reference PDFs.

## Key Conventions

### Python
- Python 3.12 with `.venv` and dependencies in `requirements.txt`.
- Scripts resolve data and exhibit paths relative to the checkout.
- NAICS code mappings maintained as dictionaries; industry names standardized with NAICS codes in brackets.
- Time series computed as log differences; data rescaled to base year (1961=100); rolling averages use 2-year windows.
- Matplotlib figures use Palatino serif font.

### LaTeX
- Custom HEC Montréal blue (`#002855`) color palette with a 7-color scheme for figures.
- Custom macros: `\partialof`, `\deltaof`, `\innerprod`, `\resizeeq`.
- Bibliography: `natbib` with AER style.
- `note.tex` is written in French (babel package).
- `make paper` and `make note` build the two documents with `paper/latexmkrc`.
- Compiled PDFs are tracked in git (unlike most LaTeX projects).

### Git
- Overleaf integration exists (historical merge from `overleaf-2025-12-06-1821`).
- `.gitignore` excludes `data/`, `Graveyard/`, `literature/`, local notebooks, and LaTeX auxiliaries. The paper, note, bibliography, and published exhibits are tracked.
