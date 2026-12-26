# Greenspace types and PM2.5: analyses added in the revision

Scripts behind Supplementary Note 8, Supplementary Tables 16-24, Supplementary Fig. 30 and Extended Data Figs. 4 and 5. They start from the outputs of `step4_pm25_association` (the per-city tables of 1-km cells and the coefficients of Eq. 10) and add covariates, alternative models, and a comparison with PM2.5 measured on the ground.

Paths are set in `config.py`, through environment variables or by editing the defaults. All PM2.5 values are in µg m⁻³ (the scale factor of 0.1 of the product is applied in `01_cells.py`).

## Order of the scripts

| Script | What it does |
|---|---|
| `01_cells.py` | Table of the 1-km cells of the 212 cities (PM2.5, cover of the eight types, coordinates). |
| `02_purpleair_sensors.py`, `02b_purpleair_history.py`, `02c_purpleair_daily.py` | Outdoor PurpleAir sensors in the cells and their records of August 2022. |
| `03_covariates.py <city>` | Covariates of the cells of one city: roads, railways and industrial land (OpenStreetMap), buildings (USA Structures, lidar heights), impervious surface (NLCD), night-time light, points of interest, population and housing, income and education. |
| `04_met_ghap.py`, `04b_elevation.py`, `04c_tri.py` | Weather of August 2022 (gridMET), other periods and version 2 of the PM2.5 product, elevation, and facilities of the EPA Toxics Release Inventory. |
| `05_aqs.py` | Daily PM2.5 of the EPA Air Quality System monitors, averaged by site. |
| `06_replicate.py` | Check of the sampler in `pm_model.py` against the coefficients written by `step4_pm25_association/s4_02_fit_city_bayes.R`. |
| `07_models.py <city> [...]` | Model fits of one city: spatial term only, greenspace only, Eq. 10, Eq. 10 with the covariates (all, and one group at a time), and the variant with the spatial trend removed from the greenspace predictors. `PM_ALT=1` fits the other periods and version 2 of the product. |
| `08_points_veg.py` | Cover of trees, shrubs and grass within 100 m, 250 m, 500 m and 1 km of each monitor and sensor. |
| `09_ground.py` | The PM2.5 product against monitors and sensors (Supplementary Table 23a). |
| `09b_ground_specs.py` | Measured PM2.5 against tree cover (Supplementary Table 23b,c). |
| `10_pooled.py` | Pooled model of all cells with city fixed effects (Supplementary Table 21). |
| `11_index.py`, `11b_index_summary.py` | The index of Eq. 11 by HOLC grade with the coefficients of each model. |
| `12_collect.py`, `15_numbers.py`, `17_tables.py` | Summary tables and the numbers quoted in the text. |
| `13_fig_ground.py`, `14_fig_models.py`, `16_fig_maps.py` | Extended Data Fig. 4, Extended Data Fig. 5, Supplementary Fig. 30. |

`pm_model.py` holds the model of Eq. 10 (the same likelihood, priors and Gaussian-process approximation as the `brms` script of step 4, with a Gibbs sampler so that it can be fitted several thousand times), and `nature_style.py` the figure style. `03_covariates.py` and `07_models.py` take city names as in `cities.txt` and were run city by city on a cluster.

## Data

Besides the data of the main analysis, the scripts read:

* PM2.5 product (GHAP, 1 km), versions 1 and 2, monthly files
* EPA AQS daily PM2.5 (parameters 88101 and 88502), 2021-2023, from the AQS pre-generated files
* PurpleAir sensor records, through the PurpleAir API. An API key is needed; the scripts read it from the environment variable `PA_KEY` and do not store it
* OpenStreetMap extracts by state (Geofabrik)
* FEMA USA Structures
* NLCD land cover
* gridMET daily meteorology
* Terrain Tiles (elevation)
* EPA Toxics Release Inventory 2022
* lidar building heights, SDGSAT-1 night-time light and OpenStreetMap points of interest, aligned to the image quads
* 2020 census blocks and the block tables of step 1

`08_points_veg.py` reads the 0.6-m greenspace map aggregated to the 30-m NLCD grid (`agg/<city>.npz`, `anc/<city>.npz`), the aggregation used for Supplementary Note 2.

Python packages beyond `requirements.txt`: `statsmodels`, `pyogrio`, `pyproj`, `netCDF4`, `pyarrow`, `Pillow`.
