# The map on the NLCD grid, and comparison with NLCD and EnviroAtlas

Scripts behind Supplementary Note 1, Supplementary Figs. 1 and 16-19, Supplementary Tables 4-6 and Extended Data Figs. 1 and 2.

The 0.6-m map of each city core is resampled by nearest neighbour to a 0.5-m grid nested in the 30-m NLCD grid (Albers equal area), so that each NLCD pixel holds 3,600 sub-pixels and all areas are computed on an equal-area grid.

| Script | What it does |
|---|---|
| `01_aggregate_to_nlcd_grid.py <city>` | Number of sub-pixels of each of the eight classes in every 30-m pixel of the city core; the same counts after the map is degraded to 1, 2, 5, 10 and 30 m (`out/agg/<city>.npz`). |
| `02_ancillary_layers.py [city ...]` | Layers on the same grid: city-core mask, HOLC grade, Annual NLCD land cover (year of the imagery, 2021 and 2024), NLCD impervious surface, USFS/NLCD tree canopy cover, ESA WorldCover (`out/anc/<city>.npz`). |
| `03_analysis.py` | Tables by city and pooled over the 212 cities. |
| `04_enviroatlas_reference.py <city>` | Cross-tabulation with the 1-m EPA EnviroAtlas land cover in the cities covered by both maps (`mulc_cities.txt`). |
| `05_tables_figures.py` | Tables and figures. |
| `10_enviroatlas_vs_nlcd.py` | Where the vegetation of EnviroAtlas sits in the NLCD legend, on the same pixels. |
| `13_supp_fig1.py` | Supplementary Fig. 1. |

Data read besides the map and the HOLC maps: Annual NLCD land cover and fractional impervious surface (Collection 1), USFS/NLCD tree canopy cover (v2023-5), ESA WorldCover 2021, EPA EnviroAtlas Meter-scale Urban Land Cover.
