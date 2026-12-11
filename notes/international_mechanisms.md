# Why did the same industries slow at different times?

Canada’s manufacturing slowdown started unusually early. By 2005–07 every one of the ten matched Canadian branches had slowed more, relative to its own history, than the same branch in the other ten economies on average. By 2012–19 the gap had largely narrowed. Earlier capital accumulation helps predict part of the international variation in manufacturing. The depth of the financial crisis and the trade exposures we can measure have little predictive power for persistent manufacturing TFP differences.

[Figure](../figures/international_mechanisms.pdf) · [Canada and its peers by branch](../data/additional_growth_accounts/results/industry_mechanisms/canada_manufacturing.csv) · [All estimates and uncertainty intervals](../data/additional_growth_accounts/results/industry_mechanisms/models.csv)

## Canada’s distinguishing feature was the timing

A positive slowdown is the drop in average annual productivity growth relative to 1996–2004. Each figure below applies **Canada’s 1995 value-added shares** to the ten manufacturing branches, excluding petroleum. The foreign comparison gives each of the ten peer economies equal weight in each branch. These fixed-share figures isolate branch productivity.

| Manufacturing TFP slowdown, percentage points per year | Canada | Same branches abroad | Canadian excess |
|---|---:|---:|---:|
| 2005–07 | 1.71 | −1.44 | 3.15 |
| 2008–09 | 6.18 | 6.39 | −0.22 |
| 2012–19 | 1.28 | 0.95 | 0.33 |

Giving every branch equal weight yields the same timing. Canada slowed by 2.32 points in 2005–07 while the peer branches accelerated by 1.50. In 2012–19 the corresponding slowdowns were 1.05 and 1.11. Convergence of growth rates can leave a permanent gap in productivity levels.

Six of the ten Canadian branches grew at least half a point more slowly than in 1996–2004 in **both** 2005–07 and 2012–19. Only 18 of the 100 foreign country–branch observations meet the same criterion. Canadian wood, paper and printing had a 2.44-point larger late slowdown than its peers. The Canadian textile, clothing and leather slowdown was 6.12 points larger early and 0.88 points smaller late. This contrast distinguishes lasting weakness from an early decline that later reached peers. Canada’s early slowing was present across branches with very different exposure to China. [Timing counts at three thresholds](../data/additional_growth_accounts/results/industry_mechanisms/timing.csv)

## What the financial crisis and trade can explain

The tests compare a country’s industry with the same industry abroad after removing the country-wide average and the international industry average. Each country–industry observation receives equal weight. The benchmark panels cover 154 observations (11 market industries in 14 countries) and 110 observations (ten manufacturing branches in 11 countries). A separate panel covers output per worker in ten industries across 88 economies through 2018. OECD-based trade measures are available for up to 65 of these economies.

| Test in the manufacturing TFP sample | Estimated change in TFP slowdown per point of exposure | 95% interval | Share of remaining variation fitted |
|---|---:|---:|---:|
| Output-growth decline in the crisis, 2008–09 TFP slowdown | 0.63 | 0.55 to 0.70 | 59.1% |
| Same crisis decline, 2012–19 TFP slowdown | 0.04 | −0.06 to 0.14 | 0.7% |
| Foreign destination spending slowdown, 2012–19 | 1.33 | −6.13 to 8.79 | 0.2% |
| Growth in China’s domestic market share, 2000–07, versus 2012–19 TFP slowdown | −0.01 | −0.35 to 0.32 | <0.1% |

**Cyclical utilization.** The crisis hit is the decline in real value-added growth between 2005–07 and 2008–09. Across broad industries, one additional point of crisis output loss is associated with 0.59 points more measured TFP slowdown during the crisis, a 0.24-point smaller slowdown during the 2010–11 rebound, and a 0.03-point smaller slowdown in 2012–19. Actual output enters the TFP residual in the crisis comparison. Idle capital, labour hoarding and actual efficiency changes can all contribute. The late-period test uses separate years and provides little evidence that the hardest-hit industries had persistently weaker TFP. In the 88-country output-per-worker panel, the late association is positive (0.11 points, 95% interval 0.02 to 0.19) and fits 2% of the remaining differences.

**Foreign and domestic customers.** The foreign-spending measure fixes the destination of every industry’s 1995 sales and applies subsequent changes in real domestic absorption in those destinations. A second test uses the 1995 input–output links to actual buyer industries and their subsequent real value-added growth. It separates domestic from foreign buyers and excludes the supplier’s own domestic industry. The domestic and foreign buyer measures individually fit 0.6% and 1.0% of the residual late manufacturing differences. The coefficients cover a wide range, including zero, after allowing for sampling uncertainty. Adding the original exposure share to distinguish the mix of destinations from the degree of openness yields no precise relationship. When each manufacturing country is withheld in turn, the combination of domestic buyers, foreign buyers and crisis severity raises squared prediction error by 3.4% relative to the industry-only benchmark. Individual episodes of foreign demand weakness remain plausible.

**Chinese import competition.** The exposure is the 2000–07 percentage-point rise in China’s share of all domestic purchases of the industry’s products, including intermediate and final purchases. For manufacturing TFP, the early coefficient is 0.16 (interval −0.19 to 0.50) and the late coefficient is −0.01. Across the broader output-per-worker sample the sign varies with the exposure dates. Import penetration responds to domestic supply and demand as well as Chinese supply. These regressions test whether realized exposure tracks the slowdown. They do not isolate an exogenous trade shock or capture competition in third-country markets. [Held-out-country tests](../data/additional_growth_accounts/results/industry_mechanisms/heldout.csv)

## Capital deepening and a possible ICT boom

The EU KLEMS accounts split growth in real value added per hour into measured TFP, labour composition, and contributions from three types of capital per hour. Restricting the calculation to series with complete, reconciling annual accounts gives 153 broad country–industry observations across 12 economies and 103 manufacturing observations across 11. These are equal-weight means across the observed country–industry pairs. This manufacturing sample includes the United States and lacks comparable Canadian asset contributions.

| Contribution to the slowdown from 1996–2004 to 2012–19, points per year | Broad industries | Manufacturing branches |
|---|---:|---:|
| Measured TFP | 0.48 | 1.18 |
| Tangible capital other than ICT | 0.17 | 0.57 |
| ICT equipment | 0.13 | 0.09 |
| Capitalized intangibles | 0.04 | 0.12 |
| Labour composition | 0.10 | 0.18 |
| **Total output per hour** | **0.92** | **2.13** |

Slower capital deepening matters for average labour productivity, particularly equipment and structures outside ICT. Measured TFP accounts for 87% of the variation in manufacturing labour-productivity slowdowns remaining after country and industry averages are removed. This is an accounting covariance share, computed as each component’s covariance with the total divided by the variance of the total. Measured TFP includes utilization, measurement error and changes in which firms produce within the industry. [Component estimates](../data/additional_growth_accounts/results/industry_mechanisms/growth_accounting.csv)

A separate test asks whether **earlier** capital accumulation predicts the **later** TFP slowdown. The predictors are the 1996–2000 growth contributions of ICT equipment, other tangible capital and intangibles, plus TFP growth in those years. The outcome is the fall in TFP growth between 2001–04 and 2012–19. No year is used on both sides of that regression.

- In manufacturing, an additional 0.10 percentage points of annual ICT-equipment deepening in 1996–2000 predicts a 0.36-point larger subsequent TFP slowdown (interval 0.01 to 0.71, rounded). Of the 0.36 points, 0.26 reflects faster growth in 2001–04 and 0.10 reflects weaker growth in 2012–19. The latter association is imprecise. The slope on ICT stays positive when dropping any single country or any single branch.
- The same increment in early intangible-capital deepening predicts a 0.23-point smaller subsequent slowdown in manufacturing. Almost all of this association reflects slower 2001–04 TFP growth, so it provides little evidence of protection in 2012–19. Its interval includes zero when the most extreme 2.5% at each end are capped.
- With each country held out in turn, the full four-predictor model lowers squared error by 11.7% for manufacturing, versus 2.5% for early TFP growth alone. The full model raises error by 1.9% in the broad-industry sample. These results make a temporary ICT-related growth advantage worth testing within manufacturing. They leave the causal effect of investment and its relevance to Canada open.

## Earlier catch-up and measurement

Rapid earlier growth can appear to predict a slowdown mechanically when the same early growth enters both variables. Using disjoint dates, faster manufacturing TFP growth in 1996–2000 predicts faster growth in 2001–04. Its association with the subsequent 2001–04 to 2012–19 slowdown is 0.18 points per point of earlier growth (interval −0.14 to 0.51). In the 88-country panel, 1995 national output per worker at purchasing-power parity accounts for 0.2% of the later industry slowdown variation after accounting for industry averages. Industry-level PPP benchmarks would be required to test distance from an international industry productivity frontier directly.

Revisions also limit what can be inferred about individual branches. Two KLEMS releases cover the same 100 manufacturing country–industry pairs in 2001–15. For the difference between 2001–04 and 2005–15 growth, their estimates agree on the sign in 85 cases and have a correlation of 0.64. The median absolute revision is 0.70 points per year. Thirty-five revisions exceed a full point. This check captures changes in the underlying accounts and methods together. It cannot attribute them specifically to prices or physical quantities. [Matched vintage comparisons](../data/additional_growth_accounts/results/industry_mechanisms/vintage_comparison.csv)

## What remains unidentified

The industry accounts can locate early weakness, separate capital deepening from measured TFP, and test exposure to observably weaker customers. Distinguishing a frontier technology slowdown from weak adoption requires evidence on adoption or comparable physical output and prices. Distinguishing slower growth among incumbents from changes in entry, exit or market shares requires firm-level longitudinal records. Credit constraints require financing data, and utilization requires independent evidence on capacity or hours of capital use. The Canadian BRM pilot can examine entry, exit and redistribution of activity among firms. Asset-specific capital measures or linked investment records would be needed to test the Canadian ICT channel directly.

## Data and replication

Annual growth is a log change in percentage points. Period means use year-ending growth observations. In the 88-country panel the late window ends in 2018. The crisis regressions use common country and industry fixed effects across the cross section of slowdown observations. Intervals use country-clustered standard errors and a finite-cluster t critical value. Eleven manufacturing country clusters, common international shocks and multiple exploratory tests limit precision. The held-out comparison predicts **relative differences among industries** in a country by subtracting that country’s mean from actual and predicted growth. It does not estimate the overall country-wide slowdown.

The OECD extract combines both Mexican and both Chinese producer types, verifies the six annual source archives against the project’s hashes, and reconciles 1995 Canadian and U.S. gross sales with the previously published project extracts. Foreign spending uses Penn World Table 11.0 real domestic absorption at constant national prices. For exporters, at least 75% of 1995 foreign sales must go to destinations with absorption data throughout the window. Remaining destinations receive the mean change of covered partners. The buyer-industry measures count only covered intermediate customers and divide by the supplier’s total gross output. The source-reconciliation screen excludes 20 Japanese KLEMS branch or broad-sector series whose published components do not sum to output-per-hour growth within 0.002 points in at least one year. All retained component discrepancies are below 0.000004 points. [OECD ICIO](https://www.oecd.org/en/data/datasets/inter-country-input-output-tables.html), [Penn World Table 11.0](https://www.rug.nl/ggdc/productivity/pwt/?lang=en), [EU KLEMS methodology](https://euklems-intanprod-llee.luiss.it/wp-content/uploads/2023/02/EUKLEMS_INTANProd_D2.3.1.pdf), [source diagnostics](../data/additional_growth_accounts/results/industry_mechanisms/source_checks.csv)

The partner extracts and analytical outputs are in the project’s [industry mechanisms results directory](../data/additional_growth_accounts/results/industry_mechanisms/). To rebuild the three trade extracts, set ICIO_ARCHIVE_DIR to the directory of the original OECD archives and ICIO_LABELS to the extended industry-label workbook. The cached extracts suffice for the subsequent commands.

```sh
.venv/bin/python code/international_trade_exposures.py "$ICIO_ARCHIVE_DIR" "$ICIO_LABELS"
.venv/bin/python code/international_mechanisms.py
.venv/bin/python code/international_mechanisms_figure.py
```
