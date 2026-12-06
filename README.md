# Canadian productivity growth

This project studies Canada’s post-2000 productivity slowdown using industry-level growth accounting for 1961–2019. It decomposes total factor productivity growth into within-industry growth at fixed industry shares, changes in those shares, and adjustments for weighting capital and labour inputs. Aggregate shares of capital and labour costs are the baseline. The paper reports domestic input-output factor weights as a robustness check and a conventional gross-output Domar benchmark. The French-language CPP note also compares Canadian labour productivity with other OECD countries.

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

The scripts resolve paths from the checkout. Set up `data/` with links to the existing Dropbox datasets. The main analysis needs `data/lambda.csv` and the Statistics Canada table 36-10-0217-01 in `data/stats_can.h5`. The CPP note uses the same table, the network weights for its sensitivity check, and `data/pwt110.dta`.

Rebuild the input-output weights with the historical workbooks and Statistics Canada tables 36-10-0001-01 and 36-10-0407-01 in the HDF5 cache. The rebuild reads the public commodity import archive `data/36100404-eng.zip` when present and downloads it to a temporary directory otherwise. Use `code/io_can.py --output /path/to/lambda.csv` to test a rebuild without changing the working dataset. The CSV contains the full and restricted network factor weights. The paper specifies the historical treatment of NAICS 115 and the domestic-sourcing assumptions.

From the repository root, run the pipeline you need.

```sh
.venv/bin/python code/io_can.py                  # Rebuild the input-output weights
.venv/bin/python code/productivity.py            # Regenerate the research exhibits
.venv/bin/python code/productivity.py --domar-only  # Compare and reconcile gross-output and value-added TFP
.venv/bin/python code/note.py                    # Regenerate the CPP exhibits
.venv/bin/python code/check_industry_identity.py # Check the production identity
.venv/bin/python code/fake.py                    # Write data/synthetic.csv
```
