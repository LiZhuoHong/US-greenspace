# Sensitivity analyses: buffer, imagery dates, and vegetation types

Scripts behind Supplementary Notes 2-5, Supplementary Figs. 20-23, 25 and 26, and Supplementary Tables 7, 9 and 10. They read the 30-m aggregates of `../nlcd_comparison` and the tables of `../vegetation_products`.

| Script | What it does |
|---|---|
| `01_exposure_sensitivity.py <city>` | Exposure of every census block with circular buffers of 250 m, 500 m, 1 km and 2 km and with two distance-decay kernels; share of each buffer that lies inside the mapped area; a second rule for the HOLC grade of a block (`out/exposure/<city>.csv`). |
| `02_exposure_analysis.py` | Differences between HOLC grades under each buffer and edge treatment (Supplementary Table 7). |
| `03a_tcc_years.py <year>` | USFS/NLCD tree canopy cover of one year on the 30-m grid. |
| `03_dates_table.py` | Acquisition dates of the imagery by city (Supplementary Table 9), change of tree canopy cover between the year of the imagery and other years, and the results for subsets of cities by date. |
| `04_type_checks.py` | Cross-tabulation with EnviroAtlas by HOLC grade (Supplementary Table 10), comparison of the subclasses with GLC_FCS10, area of the eight classes, and the effect of confusion between types on the gradient across grades. |
| `04a_street_trees.py`, `04b_street_summary.py` | Leaf phenology and leaf type of the mapped tree class at the locations of inventoried street trees. |
| `05_figures.py`, `05b_fig14.py` | Supplementary Figs. 20-23 and 25, and Supplementary Fig. 26. |

Panel e of Supplementary Fig. 20 reads `out/tables/exposure_tau_paper_rule_summary.csv`, which holds, for each buffer, the number of cities with a negative Kendall's tau between grade and exposure (the statistic of Fig. 2c, `step2_exposure_by_grade`).

Data read besides those of `../nlcd_comparison`: municipal street-tree inventories of McCoy et al. (2022).
