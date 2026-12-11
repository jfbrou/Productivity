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
.venv/bin/python code/us_productivity_patterns.py # Trace the cumulative gap and check output per hour in matched industries
.venv/bin/python code/note.py                    # Regenerate the CPP exhibits
.venv/bin/python code/check_industry_identity.py # Check the production identity
.venv/bin/python code/fake.py                    # Write data/synthetic.csv
```

## U.S.–Canada replication

The bilateral pipeline uses 35 matched industry groups for 1961–2019. It builds the common Canadian network in a temporary directory and solves the U.S. network from annual BEA make and use tables for 1980–2019. The output includes the value-added decomposition, the gross-output Domar and network checks, sector exclusions, the 2004 break, and a figure of trailing five-year TFP growth. The industry IDs for both production accounts and both U.S. input-output vintages are in `code/bilateral_industries.py`.

The industry-gap script uses the two production accounts. It rebuilds the 35-industry attribution and growth-window tables and the break-year sensitivity figure. For 2001–2004 it also separates the U.S. growth lead into industry TFP, GDP-share differences, and factor weighting. The table uses average bilateral weights and reports each country's weights as a sensitivity check. The script also reports the results of a single-break search, with moving-block bootstrap tests, for each country's annual TFP growth and the bilateral growth difference.

Alongside the Canadian inputs, expose the following public releases under `data/`. The hashes identify the exact files used in the paper.

| Local name | Source | SHA-256 |
| --- | --- | --- |
| `us_production_accounts.xlsx` | [Elbadri–Vizcaino, 44-industry panel, pinned workbook](https://raw.githubusercontent.com/selbadri/Measuring-US-Industry-Level-Productivity-1947-to-2023/0f3b72fb33906dacd88e6db2dddbd87df0b7d5c8/Output/EV_production_accounts_1947to2023.xlsx) | `65027d8a53223f2034bf81b7f3a676c56232a7fff10e01b3a4011567bf4d7195` |
| `us_bea_io_1997_2023.zip` | [BEA annual I-O summary make/use archive](https://apps.bea.gov/industry/iTables%20Static%20Files/AllTablesIO.zip), 1997–2023 vintage | `ab316fa88157f8a96270334b1a6afa664fcf39a6c94f9c8e4ad061d930e81918` |
| `us_bea_imports_1997_2023.xlsx` | [BEA import-use matrices, 1997–2023](https://apps.bea.gov/industry/xls/io-annual/ImportMatrices_Before_Redefinitions_SUM_1997-2023.xlsx) | `ee0f6920ba66989b41a9cf2f3c2eb579a799c6cfd36c7f82d45d6040163e7aaa` |

The earlier U.S. network uses the project's historical BEA workbooks `IOMake_Before_Redefinitions_1963-1996_Summary.xlsx` and `IOUse_Before_Redefinitions_PRO_1963-1996_Summary.xlsx`. The bilateral script compares reconstructed productivity with published source indices before grouping. All weights and growth rates are calculated separately within each country's retained industries.

## OECD network comparison, 1995–2019

Run `.venv/bin/python code/oecd_network_comparison.py` to rebuild the national and OECD network estimates, the aggregate factor-cost baseline, and the two tables `tables/oecd_factor_weights.tex` and `tables/oecd_slowdowns.tex`. The comparison treats 1995 as the opening observation and reports breaks in 2000 and 2004.

The 12 groups in `code/europe_industries.py` retain all 35 matched North American industries. They correspond to NACE Rev. 2 sections A, B, C, D–E, F, G, H, I, J+M, K+L, N and R–S. Finance and real estate are pooled in the Canadian production accounts. Combining information and professional services keeps computer programming in the same group across classifications. For example, Germany’s basic growth accounts report the value-added and factor series needed to form all 12 groups over 1995–2019. The concordance is approximate for waste management, rental and leasing, activities of head offices, and housing and nonmarket production. A within-group contribution includes changes in the mix of the finer industries inside that group. [EU KLEMS basic growth accounts](https://euklems-intanprod-llee.luiss.it/download/)

The OECD calculation uses the Canadian and U.S. domestic blocks of the **2025 extended Inter-Country Input-Output tables**, distributed by the authors of `icio`. Gross output includes sales to all domestic and foreign buyers. Internal intermediate flows include only domestic suppliers and purchasers in the retained groups. Both networks use factor expenditures from the same national production accounts. Canadian expenditures are converted from CAD to current USD with annual average exchange rates. Industry flows, outputs and expenditures are summed before each network solve. [OECD ICIO](https://www.oecd.org/en/data/datasets/inter-country-input-output-tables.html), [icio distribution](https://www.tradeconomics.com/icio/), [World Bank exchange rates](https://data.worldbank.org/indicator/PA.NUS.FCRF)

The compact input is `data/oecd_icio_2025/blocks.zip` in the linked project data directory. To rebuild it, run `.venv/bin/python code/extract_oecd_icio.py data/oecd_icio_2025/blocks.zip` with that directory in place. The extractor reads the official OECD industry ordering, checks each of the 2,500 country-industry-year gross outputs against the same edition of the OECD’s published production series, and records SHA-256 hashes of the 25 source archives. [OECD industry ordering](https://webfs-sti.oecd.org/files/STI-PIE/ICIO/2025/ReadMe_ICIO_extended.xlsx), [OECD TiVA 2025 production series](https://sdmx.oecd.org/sti-public/rest/data/OECD.STI.PIE,DSD_TIVA_MAINLV@DF_MAINLV,1.1/PROD.CAN+USA....A?startPeriod=1995&endPeriod=2019&format=csvfile)

## International industry comparisons

With the project data linked, run the following from the checkout root.

```sh
.venv/bin/python code/international_comparison.py
.venv/bin/python code/additional_countries.py
```

The first command rebuilds the EU KLEMS and North American benchmark in `data/euklems_intanprod/results/`. The second compares 14 countries across 11 matched market-industry groups from 1995 to 2019. A second panel adds Denmark and the United Kingdom by dropping agriculture and accommodation and food services from every country. For India, South Korea and Russia, the script recomputes Canada’s decomposition over each country’s available years and industries. The country tables and both weighting methods are in `data/additional_growth_accounts/results/`. The 14-country figure is `figures/international_productivity_expanded.pdf`.

`peer_growth_periods.csv` compares Canada's annual TFP growth with the equally weighted mean of its 13 peers across subperiods. A positive gap means the peers grew faster. Each annual country pair uses its average industry GDP shares to value differences in industry TFP growth and its average industry growth rates to value differences in GDP shares. The remaining contribution comes from factor weighting. The two alternative industry-mix columns use Canada's or the peer's growth rates throughout. `peer_industries_annual.csv` gives the underlying country, year and industry observations. Industry shares are fractions of value added in the matched sample.

Use the following public source files under `data/additional_growth_accounts/`. The hashes identify the release used in the calculations.

| Local file | Source | SHA-256 |
|---|---|---|
| `aus_gva.xlsx` | [ABS national accounts 2023–24, Table 5](https://www.abs.gov.au/statistics/economy/national-accounts/australian-system-national-accounts/2023-24/5204005_GVA_by_Industry.xlsx) | `51c3b085334950a529b3cc86506b7c9a4e63492f0b19bea4959957f68c84ca6e` |
| `aus_income.xlsx` | [ABS national accounts 2023–24, Table 46](https://www.abs.gov.au/statistics/economy/national-accounts/australian-system-national-accounts/2023-24/5204046_Factor_Income_By_Industry.xlsx) | `b968ccf4c8956030377741154383de977bfc46f5148902b1572088590c65856a` |
| `aus_mfp.xlsx` | [ABS industry multifactor productivity 2023–24](https://www.abs.gov.au/statistics/industry/industry-overview/estimates-industry-multifactor-productivity/2023-24/52600550021_2024.xlsx) | `86dd208b3c2dd376bb47d08e542a11c88857295750cec384da0068e578c0d83e` |
| `mex_ptf.zip` | [INEGI PTF, 2018 base, revised 1990–2023 release](https://www.inegi.org.mx/contenidos/programas/ptf/2018/datosabiertos/ptf_csv.zip) | `35db5d6ef05a34a123edfc0266d91c427bcef7b941c42dc1c2c7f1ab204663e3` |
| `korea.xlsx` | [Asia KLEMS, Korea basic file 2015, revised February 2016](https://www.asiaklems.net/data/archive.asp) | `988d5691a8e26c3d650db686d767a95522158e69ba7460fa37ffac5357cfcd09` |
| `india.xlsx` | [Asia KLEMS, India release 1](https://www.asiaklems.net/data/archive.asp) | `4e7503687588db77261d30d4dcdadc6719b5b554df9620831bf73cf8d6aa4025` |
| `russia.xlsx` | [Russia KLEMS, December 2019](https://www.hse.ru/mirror/pubs/share/322620037.xlsx) | `efb585a168743bf8acfa9a2d918763bfa34f2f9cacbc15df0043061e3a730cc6` |
| `taiwan.xlsx` | [Asia KLEMS, Taiwan basic file 2013, used for diagnostics](https://www.asiaklems.net/data/archive.asp) | `80edfe32173602af1f040114c4f6fde0567ad49b429d107d102ef5c76c47d57b` |

The exchange-rate inputs are [wdi.json (annual local currency per USD)](https://api.worldbank.org/v2/country/AUS;CAN;MEX;KOR;IND/indicator/PA.NUS.FCRF?date=1995:2019&format=json&per_page=500), [rub.csv (OECD annual average)](https://fred.stlouisfed.org/graph/fredgraph.csv?id=CCUSMA02RUA618N) and [twd.csv (Federal Reserve annual average)](https://fred.stlouisfed.org/graph/fredgraph.csv?id=AEXTAUS). Rebuild the domestic network archive with the following command. It verifies the source hashes against the bilateral extract and stores gross-output differences from the revised TiVA publication in `tiva_crosscheck.csv` inside the archive.

```sh
.venv/bin/python code/extract_oecd_icio.py data/additional_growth_accounts/network.zip --countries AUS MEX KOR TWN IND RUS --reference data/oecd_icio_2025/blocks.zip
```
