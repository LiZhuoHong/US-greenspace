# HOLC grade, urban form, income and education

Scripts behind Supplementary Note 6, Supplementary Figs. 27 and 28 and Supplementary Tables 11 and 12.

| Script | What it does |
|---|---|
| `27a_park_block.py <city>` | Share of park land (ParkServe) within 1 km of each census block and distance to the nearest park (`out/parks/<city>.csv`). |
| `27b_urban_form.py` | Block level: differences in vegetation between grades with city fixed effects, then with population density and built form, then with income and education; the same comparison within cells of similar density and building coverage; associations with income and education within each grade. Tract level: the disparity vector of Fig. 4 and its relation to density, building coverage and parks in each city. |
| `27e_vector_adjusted.py` | The disparity vector after the part of tract exposure associated with building coverage and population density is removed. |
| `27c_fig_22.py`, `27d_fig_35.py` | Supplementary Figs. 27 and 28. |

`27b_urban_form.py` reads the block tables of `../household_exposure/16_household_exposure.py` and the table of the disparity vectors of Fig. 4 (`VECTOR_TABLE` in `config.py`).
