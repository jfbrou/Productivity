# Canadian productivity growth

This project studies Canada’s post-2000 productivity slowdown using industry-level growth accounting for 1961–2019. It decomposes total factor productivity growth into within-industry growth, structural change, and factor reallocation. The French-language CPP note also compares Canadian labour productivity with other OECD countries.

| Path | Contents |
| --- | --- |
| `paper/main.tex` | Research paper, with one source file per section and appendix |
| `paper/note.tex` | French-language CPP note |
| `references.bib` | Bibliography shared by both documents |
| `code/` | Python analysis and data preparation scripts |
| `data/` | Local links to Dropbox-backed data and the Statistics Canada HDF5 cache |
| `figures/`, `tables/` | Versioned exhibits used by the paper and note |
| `notes/` | Project notes |
| `literature/` | Local reference PDFs |

## Build the paper and note

From the repository root, run `make paper` or `make note`. The builds use `latexmk`, pdfLaTeX, BibTeX, and the checked-in figures and tables. They produce `paper/main.pdf` and `paper/note.pdf`.

## Run the analysis

Use Python 3.12. For a new checkout, create the environment with `python3.12 -m venv .venv` and install the packages with `.venv/bin/python -m pip install -r requirements.txt`. The plotting scripts also use the LaTeX installation.

The scripts resolve paths from the checkout. Set up `data/` with links to the existing Dropbox datasets. The main analysis needs `data/lambda.csv` and the Statistics Canada table 36-10-0217-01 in `data/stats_can.h5`. The CPP note uses the same Statistics Canada table and `data/pwt110.dta`.

`code/io_can.py` builds the input-output weights from the historical workbooks in `data/`. With the current cached Statistics Canada inputs it hits a matrix dimension mismatch. The main analysis runs with the existing `data/lambda.csv`.

From the repository root, run the pipeline you need.

```sh
.venv/bin/python code/io_can.py                  # Rebuild the input-output weights
.venv/bin/python code/productivity.py            # Regenerate the research exhibits
.venv/bin/python code/note.py                    # Regenerate the CPP exhibits
.venv/bin/python code/check_industry_identity.py # Check the production identity
.venv/bin/python code/fake.py                    # Write data/synthetic.csv
```
