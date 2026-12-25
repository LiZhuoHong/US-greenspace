# Exposure computed household by household

Scripts behind Supplementary Note 9, Supplementary Fig. 31 and Supplementary Table 25.

| Script | What it does |
|---|---|
| `16_household_exposure.py <city>` | Cover of trees, shrubs and grass within 1 km of every residential structure of USA Structures (`OCC_CLS == "Residential"`), on the 30-m grid of `../nlcd_comparison`. For each census block: the mean over its structures (equal weights, and weighted by footprint area), the cover in the union of their circles, and the block value of the main analysis (`out/household/<city>.csv`). The table also holds the vegetation cover, building counts and footprint area of each block, which `../urban_form` reads. |
| `18_household_analysis.py` | Agreement between the three quantities and the grade means under each (Supplementary Table 25). |
| `23_fig_12_v2.py` | Supplementary Fig. 31. |

Panel c of Supplementary Fig. 31 reads `out/tables/c12_paper_stat.csv`, the statistic of Fig. 2c (`step2_exposure_by_grade`) for each city with the block values and with the household values.
