# HOLC grade, urban form, income and education

Scripts behind Supplementary Note 6, Supplementary Figs. 27, 28 and 32 and Supplementary Tables 11 and 12.

| Script | What it does |
|---|---|
| `27a_park_block.py <city>` | Share of park land (ParkServe) within 1 km of each census block and distance to the nearest park (`out/parks/<city>.csv`). |
| `27b_urban_form.py` | Block level: differences in vegetation between grades with city fixed effects, then with population density and built form, then with income and education; the same comparison within cells of similar density and building coverage; associations with income and education within each grade. Tract level: the disparity vector of Fig. 4 and its relation to density, building coverage and parks in each city. |
| `27e_vector_adjusted.py` | The disparity vector after the part of tract exposure associated with building coverage and population density is removed. |
| `27c_fig_22.py`, `27d_fig_35.py` | Supplementary Figs. 27 and 28. |
| `17_boundary.py` | Vegetation cover of 30-m cells on the two sides of the boundaries between HOLC grades, by distance from the boundary, in each city (`out/tables/c13_boundary_bins.csv`), and the mean cover of each grade (`c13_grade_means.csv`). |
| `17b_boundary_summary.py` | Difference between the two sides within 90 m and within 300 m of the boundary, averaged over the cities with at least 100 cells on each side, next to the difference between the two grades as a whole (`c13_boundary_summary.csv`). |
| `28b_boundary_si.py` | Supplementary Fig. 32. |

`27b_urban_form.py` reads the block tables of `../household_exposure/16_household_exposure.py` and the table of the disparity vectors of Fig. 4 (`VECTOR_TABLE` in `config.py`). `17_boundary.py` reads the 30-m grids written by `../nlcd_comparison/01_aggregate_to_nlcd_grid.py` and `02_ancillary_layers.py`.
