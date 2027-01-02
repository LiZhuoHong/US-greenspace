# Analyses added in the revision

Each folder holds the scripts of one group of analyses that were added during revision. The scripts are numbered in the order in which they are run; paths are set in the `config.py` of each folder, through environment variables or by editing the defaults.

| Folder | Analysis | Where it is reported |
|---|---|---|
| `nlcd_comparison` | The 0.6-m map on the 30-m NLCD grid: where the mapped vegetation sits in the NLCD legend, agreement with NLCD tree canopy cover, and effect of spatial resolution | Supplementary Note 1; Supplementary Figs. 1 and 16-18; Supplementary Tables 4 and 5; Extended Data Figs. 1 and 2 |
| `vegetation_products` | Comparison with products that describe urban vegetation: canopy height, GLC_FCS10, the enhanced urban tree canopy cover, and Sentinel-2 NDVI | Supplementary Fig. 24 (with `sensitivity/05_figures.py`) |
| `sensitivity` | Buffer size and form, edge of the mapped area, acquisition dates of the imagery, confusion between vegetation types, and the phenological and leaf-type subclasses (street-tree inventories) | Supplementary Notes 2-5; Supplementary Figs. 19-22, 24 and 25; Supplementary Tables 6 and 8 |
| `household_exposure` | Exposure computed for every residential structure of USA Structures and compared with the block values | Supplementary Note 9; Supplementary Fig. 30; Supplementary Table 23 |
| `urban_form` | HOLC grade, urban form, income and education at the block level, and the cities of the Inc-/Edu- pattern | Supplementary Note 6; Supplementary Figs. 26, 27 and 31; Supplementary Tables 9 and 10 |
| `air_temperature` | Predicted and measured evening air temperature by HOLC grade in 21 cities | Supplementary Note 7; Supplementary Figs. 10 and 28; Supplementary Tables 11-13 |
| `pm25` | Greenspace types and PM2.5: covariates, model comparison, and ground measurements | Supplementary Note 8; Supplementary Tables 14-22; Supplementary Fig. 29; Extended Data Figs. 4 and 5 |

`nlcd_comparison` comes first: its 30-m aggregates of the map (`out/agg`, `out/anc`) are read by the other folders. City names are those of `cities.txt`. Scripts that take a city as argument were run city by city on a cluster.
