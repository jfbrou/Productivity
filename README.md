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
.venv/bin/python code/us_comparison.py           # Rebuild the matched U.S.–Canada comparison
.venv/bin/python code/us_industry_gap.py         # Attribute the bilateral slowdown gap and compare break years
.venv/bin/python code/note.py                    # Regenerate the CPP exhibits
.venv/bin/python code/check_industry_identity.py # Check the production identity
.venv/bin/python code/fake.py                    # Write data/synthetic.csv
```

## U.S.–Canada replication

The bilateral pipeline uses 35 matched industry groups for 1961–2019. It builds the common Canadian network in a temporary directory and solves the U.S. network from annual BEA make and use tables for 1980–2019. The output includes the value-added decomposition, the gross-output Domar and network checks, sector exclusions, the 2004 break, and a figure of trailing five-year TFP growth. The industry IDs for both production accounts and both U.S. input-output vintages are in `code/bilateral_industries.py`.

The industry-gap script uses the two production accounts. It rebuilds the 35-industry attribution and growth-window tables and the break-year sensitivity figure. It also reports the results of a single-break search, with moving-block bootstrap tests, for each country's annual TFP growth and the bilateral growth difference.

Alongside the Canadian inputs, expose the following public releases under `data/`. The hashes identify the exact files used in the paper.

| Local name | Source | SHA-256 |
| --- | --- | --- |
| `us_production_accounts.xlsx` | [Elbadri–Vizcaino, 44-industry panel, pinned workbook](https://raw.githubusercontent.com/selbadri/Measuring-US-Industry-Level-Productivity-1947-to-2023/0f3b72fb33906dacd88e6db2dddbd87df0b7d5c8/Output/EV_production_accounts_1947to2023.xlsx) | `65027d8a53223f2034bf81b7f3a676c56232a7fff10e01b3a4011567bf4d7195` |
| `us_bea_io_1997_2023.zip` | [BEA annual I-O summary make/use archive](https://apps.bea.gov/industry/iTables%20Static%20Files/AllTablesIO.zip), 1997–2023 vintage | `ab316fa88157f8a96270334b1a6afa664fcf39a6c94f9c8e4ad061d930e81918` |
| `us_bea_imports_1997_2023.xlsx` | [BEA import-use matrices, 1997–2023](https://apps.bea.gov/industry/xls/io-annual/ImportMatrices_Before_Redefinitions_SUM_1997-2023.xlsx) | `ee0f6920ba66989b41a9cf2f3c2eb579a799c6cfd36c7f82d45d6040163e7aaa` |

The earlier U.S. network uses the project's historical BEA workbooks `IOMake_Before_Redefinitions_1963-1996_Summary.xlsx` and `IOUse_Before_Redefinitions_PRO_1963-1996_Summary.xlsx`. The bilateral script compares reconstructed productivity with published source indices before grouping. All weights and growth rates are calculated separately within each country's retained industries.
