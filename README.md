# Unequal Greenspace Composition along Historical and Social Gradients in US Cities
<!-- **Author: Zhuohong Li, Tate Commission, Xiaoguo Geng, Shaoyu Feng, Rongfei Su, Hanshi Chen, Zach Calhoun, David Carlson, and Tong Qiu** -->
<!-- **Affiliation: Nicholas School of the Environment, Duke University** -->

In this study, we present a 0.6-m map of **eight greenspace functional types** across **212 U.S. city cores** covered by 1930s Home Owners' Loan Corporation (HOLC) residential security maps. Of the **18,458 km²** of vegetation in the map, **71%** lies in areas that the 30-m National Land Cover Database (NLCD) classifies as developed land, and we use the map to quantify **population-weighted Residential Greenspace Exposure (RGE)**. Linking RGE to historical redlining grades, contemporary income and education, and ambient **PM2.5** and **air temperature**, we show that greenspace disparity extends beyond amount to functional composition, with the largest and most persistent deficits in **trees**.

<img src="F1-workflow.png" width="100%">

* If you have any questions or requests, contact us at zhuohong.li@duke.edu (Zhuohong Li, PhD.) or tong.qiu@duke.edu (Tong Qiu, PhD.).

Our previous works:
* [**SinoBF-1**](https://www.nature.com/articles/s41467-026-69589-5): accepted by Nature Communications 2026, satellite mapping of every building's function in urban China. [**Code**](https://github.com/LiZhuoHong/SinoBF-1/)
* [**Paraformer**](https://openaccess.thecvf.com/content/CVPR2024/papers/Li_Learning_without_Exact_Guidance_Updating_Large-scale_High-resolution_Land_Cover_Maps_CVPR_2024_paper.pdf): accepted by CVPR 2024 (highlight), weakly supervised framework for high-resolution mapping. [**Code**](https://github.com/LiZhuoHong/Paraformer/)
* [**SinoLC-1**](https://essd.copernicus.org/articles/15/4749/2023/): accepted by ESSD 2023, the first 1-m resolution national-scale land-cover map of China. [**Data**](https://zenodo.org/record/7821068)

This repository contains the complete protocol for reproducing the analysis pipeline behind the figures: (1) Residential Greenspace Exposure, (2) redlining-grade disparity, (3) income and education gradients, (4) greenspace types and PM2.5, and (5) air temperature.

## The sub-meter greenspace functional map
### The complete map product and user guide are deposited in **Figshare** (the DOI will be added upon publication)
<img src="Mapping-result.jpg" width="90%">

The product covers **212 U.S. city cores** and distinguishes eight greenspace functional types following the International Geosphere-Biosphere Programme (IGBP) classification system:

| Pixel value | Code | Functional type |
|:-----------:|:----:|:----------------|
| 2  | EBF | Evergreen broad-leaved canopy |
| 4  | DBF | Deciduous broad-leaved canopy |
| 6  | ENF | Evergreen needle-leaved canopy |
| 8  | DNF | Deciduous needle-leaved canopy |
| 10 | MF  | Mixed canopy |
| 12 | ES  | Evergreen shrub |
| 13 | DS  | Deciduous shrub |
| 14 | Grass | Grass |

For growth-form analyses these are grouped into **tree** (2, 4, 6, 8, 10), **shrub** (12, 13), and **grass** (14).

The map was produced with our weakly-supervised deep-learning model **Paraformer** ([**code**](https://github.com/LiZhuoHong/Paraformer)), which learns sub-meter functional types from coarse, mismatched labels by fusing a resolution-preserving CNN branch with a Vision Transformer branch. The analysis scripts in this repository take the resulting 0.6-m greenspace maps as input.

The original data sources required to reproduce the analysis are:
[**NAIP 0.6-m imagery**](https://naip-usdaonline.hub.arcgis.com),
[**1-m canopy height (Meta / WRI)**](https://registry.opendata.aws/dataforgood-fb-forests),
[**GLC_FCS10 training labels**](https://doi.org/10.5281/zenodo.14729665),
[**GlobalHighPM2.5 (Wei et al.)**](https://doi.org/10.5281/zenodo.10800980),
[**street-tree inventory (McCoy et al.)**](https://doi.org/10.5061/dryad.2jm63xsrf),
[**ParkServe park boundaries**](https://www.tpl.org/park-data-downloads),
[**GBIF species occurrences**](https://www.gbif.org/occurrence/download),
[**USA Structures footprints**](https://gis-fema.hub.arcgis.com/pages/usa-structures),
[**U.S. Census / ACS**](https://data.census.gov),
[**HOLC redlining (Mapping Inequality)**](https://dsl.richmond.edu/panorama/redlining), and
[**urban temperature (heat.gov)**](https://heat.gov/urban-heat-islands-mapping-campaign-program/).

## Analysis pipeline overview

| Assessment dimension | Indicators | Explanation |
|:---|:---|:---|
| Residential greenspace exposure | RGE to eight functional types; tree / shrub / grass | Population-weighted greenspace within a 1-km residential buffer, aggregated from block to tract. Scripts in `./step1_greenspace_exposure`. Corresponds to **Figure 1**. |
| Historical redlining disparity | Kendall's tau-b; Cliff's delta (A vs D) | Rank association between HOLC grade (A->D) and RGE per city and growth form, with Benjamini-Hochberg FDR. Scripts in `./step2_exposure_by_grade`. Corresponds to **Figure 2**. |
| Socioeconomic gradients | RGE by income bracket and education interval, stratified by grade | Distribution of RGE across contemporary income and education within each HOLC grade. Scripts in `./step3_income_education_disparity`. Corresponds to **Figure 3** (and joint income-education patterns, **Figure 4**). |
| Greenspace types and PM2.5 | Greenspace-associated PM2.5 difference (GPD) | Per-city regression coefficients of PM2.5 on the area of each greenspace type, applied to the greenspace composition around residents and population-weighted. Scripts in `./step4_pm25_association`. Corresponds to **Figure 5**. |
| Air temperature | Predicted evening air temperature and temperature effect of greenspace by grade | Per-city rasters of predicted air temperature and of the temperature effect of greenspace, stratified by HOLC grade. Scripts in `./step5_cooling`. Corresponds to **Supplementary Note 7** and **Supplementary Fig. 10**. |

* Please run `pip install -r requirements.txt` to install the Python dependencies before executing any Python file. Step 2 additionally requires **R** with the `data.table` package, and step 4 requires **R** with `brms`, `cmdstanr`, `dplyr` and `posterior`.
* Before running, edit the `CONFIG` paths at the top of each Python file (or the path lines / environment variables in the R script) to point to your data.
* Vegetation-class and growth-form definitions are shared across all steps (see the table above).

### 01 Residential Greenspace Exposure (Figure 1)
The code for extracting greenspace metrics from the 0.6-m map and computing population-weighted RGE with historical grade, income, and education.
* **To conduct the analysis, follow these steps:**

1. Count vegetation pixels per census block from the classified raster
    ```bash
    python step1_greenspace_exposure/s1_01_extract_block_greenspace_from_raster.py
    ```
2. Join Census income and education tables (ACS B19001 / B15003)
    ```bash
    python step1_greenspace_exposure/s1_02_match_income_education.py
    ```
3. Convert income / education category ratios into continuous scores
    ```bash
    python step1_greenspace_exposure/s1_03_compute_income_education_score.py
    ```
4. Compute population-weighted Residential Greenspace Exposure at the block and tract level (Methods, Eq. 4)
    ```bash
    python step1_greenspace_exposure/s1_04_compute_resident_greenspace_exposure.py
    ```
5. Assign the HOLC redlining grade (A-D) to each block
    ```bash
    python step1_greenspace_exposure/s1_05_match_redlining_grade.py
    ```
6. Merge the graded block tables of all cities into one CSV (input of step 02)
    ```bash
    python step1_greenspace_exposure/s1_06_merge_block_tables.py
    ```
* **Result**
```
step1_greenspace_exposure/
└── (per city, under Census2020/)
    ├── <city>_census_stat.shp                     – block pixel counts per vegetation class
    ├── <city>_pop-race-inc-edu-score.shp          – blocks with income/education scores
    ├── <city>_BLOCK-level-GE.shp / .csv           – block RGE (GE_all_tot, GE_all_Tr/Sh/Gr, per-race GE)
    ├── <city>_TRACT-level-GE-redline2.shp / .csv  – tract RGE (Eq. 4) with HOLC grade
    ├── <city>_BLOCK-level-GE-redline.shp          – block RGE with HOLC grade
    └── ALL_cities_BLOCK-level-GE-redline.csv      – graded blocks of all cities (in the root folder)
```
> `GE_all_*` of a block is its term in Eq. 4, `P_b * G_b / P_t`, with the population of the tract `P_t` in the denominator; the sum over the blocks of a tract is the tract exposure.

### 02 Greenspace disparity across redlining grades (Figure 2)
The code for the inter-grade disparity statistics that drive Figure 2c.
* **To conduct the analysis, follow these steps:**

1. Compute Kendall's tau-b and Cliff's delta per city and growth form (requires R)
    ```bash
    Rscript step2_exposure_by_grade/s2_01_inter_grade_disparity.R
    ```
2. Build a shareable Excel workbook from the disparity results
    ```bash
    python step2_exposure_by_grade/s2_02_build_disparity_table.py
    ```
3. (Optional) Aggregate block-level RGE to tracts carrying redlining attributes
    ```bash
    python step2_exposure_by_grade/s2_03_aggregate_block_to_tract.py
    ```
* **Result**
```
step2_exposure_by_grade/
└── result/
    ├── ALL_cities_inter-grade-disparity-block.csv  – tau_b & Cliff's delta per city x veg type (+ BH-FDR q)
    └── ALL_cities_inter-grade-disparity_TABLE.xlsx – "Read me" / "By city" / "Full results" sheets
```
> Cities with >=5 blocks in every grade are analysed (187 of 212). `kendall_tau_b < 0` marks a grade-associated decline (the redlining penalty); significance uses Benjamini-Hochberg FDR (`q < 0.05`).

### 03 Income and education gradients (Figure 3, Figure 4)
The code for stratifying RGE by contemporary income and education within each HOLC grade.
* **To conduct the analysis, follow these steps:**

1. Violin plots of RGE by income bracket and grade
    ```bash
    python step3_income_education_disparity/s3_01_violin_income_bins_by_grade.py
    ```
2. Ridgeline plots of RGE by education interval and grade
    ```bash
    python step3_income_education_disparity/s3_02_ridgeplot_education_intervals_by_grade.py
    ```
3. Joint education-income greenspace distribution (hexbin with marginals)
    ```bash
    python step3_income_education_disparity/s3_03_hexbin_income_education_greenspace.py
    ```
* **Result**
```
step3_income_education_disparity/
└── result/
    ├── <city>_GE_violin.svg      – RGE by income bracket x grade (tree / shrub / grass)
    ├── <city>_GE_ridgeplot.svg   – RGE by education interval x grade
    └── output_all_cover_with_fit.png – greenspace cover across the education-income plane
```
> Education intervals approximate years of schooling: `[0,12]`, `(12,14]`, `(14,16]`, `(16,21]`.

### 04 Greenspace types and PM2.5 (Figure 5)
The code for the coefficients of the greenspace types and for the greenspace-associated PM2.5 difference (GPD). Fig. 5 of the revised manuscript uses coefficients estimated together with 23 covariates; they are written by `revision_analyses/pm25/07_models.py` and listed in `figure_tables/fig5_pm25_coefficients_with_covariates.csv`. The steps below give the coefficients of Eq. 10 without the covariates.
* **To conduct the analysis, follow these steps:**

1. Clip the national 1-km PM2.5 product to each city bounding box
    ```bash
    python step4_pm25_association/s4_01_preprocess_pm25_raster.py
    ```
2. Fit the Bayesian spatial regression of PM2.5 on the area of the eight greenspace types, city by city (requires R with `brms` and `cmdstanr`)
    ```bash
    Rscript step4_pm25_association/s4_02_fit_city_bayes.R
    ```
3. Compute the block-level index from pixel composition and the per-city coefficients
    ```bash
    python step4_pm25_association/s4_03_compute_block_gpd.py
    ```
4. Compute the tract-level, population-weighted index
    ```bash
    python step4_pm25_association/s4_04_compute_tract_capacity.py
    ```
5. Correlate greenspace exposure with the index per city
    ```bash
    python step4_pm25_association/s4_05_correlate_ge_capacity.py
    ```
* **Result**
```
step4_pm25_association/
└── result/
    ├── <city>_pm25.tif                  – PM2.5 (monthly mean of August 2022) clipped to the city
    ├── betas_<city>.csv                 – posterior median, 95% credible interval, P(beta < 0) and Rhat per greenspace type
    ├── <city>_RPM_Block.shp             – block-level index
    ├── Tract_Level_Ecos_Capa_Results.csv – tract-level index
    └── City_Pearson_Correlation.csv     – per-city correlation of RGE with the index
```
> The per-city PM2.5 coefficients (beta) are estimated by `s4_02` with a Bayesian spatial regression (`brms`/Stan: four chains of 8,000 iterations with 4,000 warm-up, a reduced-rank Gaussian process on the grid coordinates); `s4_03` applies them.
> The PM2.5 file stores the concentration with a scale factor of 0.1. `s4_01` to `s4_03` work on the stored values; the coefficients and the index reported in the paper are these values multiplied by 0.1 (µg m⁻³).
> The index is called GPD in the paper. Output files and columns keep the abbreviations of the first submission (`RPM`, `Ecos_capa`).

### 05 Near-surface air temperature (Supplementary Note 7, Supplementary Fig. 10)
The code for stratifying predicted air temperature and the temperature effect of greenspace by HOLC grade.
* **To conduct the analysis, follow these steps:**

1. Extract the rasters of predicted temperature and of the temperature effect of greenspace per grade and plot
    ```bash
    python step5_cooling/s5_01_cooling_temperature_by_grade.py --output ./step5_cooling/result
    ```
* **Result**
```
step5_cooling/
└── result/
    ├── <city>_violin_temperature.png    – predicted temperature by HOLC grade
    ├── <city>_violin_cooling.png        – temperature effect of greenspace by HOLC grade
    └── ALL_CITIES_violin_*.png          – cross-city summaries
```
> This step consumes the outputs of the near-surface air-temperature model (following Calhoun et al. 2024). The model itself is implemented upstream and is not part of this package; its code is available at [**zcalhoun/causal-uhi**](https://github.com/zcalhoun/causal-uhi).

## Supplementary analysis
`./supplementary_population` contains scripts that tally the resident population within each HOLC grade (the ~55 million figure), supporting Supplementary Fig. 11 rather than a main figure.

## Notes
* Shapefile column names are truncated to 10 characters by the ESRI driver (e.g. `ASQOE002_ratio` -> `ASQOE002_r`, `row_pop_total` -> `row_pop_to`).
* The block buffer file is named `*_15minbuffer.shp` but is generated with a 1-km radius (`buffer(1000)`), matching the paper's 1-km exposure window.

## Changes in the revision
* `step1_greenspace_exposure/s1_04_compute_resident_greenspace_exposure.py` replaces the script uploaded first as `s1_05`. The earlier upload was a development version that divided the population-weighted sum by the population of the whole city. The script now in the repository is the one used for the paper: the sum over the blocks of a tract is divided by the population of that tract (Methods, Eq. 4). It also writes the tract table.
* `step1_greenspace_exposure/s1_06_merge_block_tables.py` was added; it writes the table read by `step2_exposure_by_grade/s2_01_inter_grade_disparity.R`.
* `step4_pm25_association/s4_02_fit_city_bayes.R`, the Bayesian spatial regression behind the city-specific PM2.5 coefficients, was added. The later scripts of step 4 were renumbered.
* The folder of step 4 was renamed from `step4_pm25_mitigation` to `step4_pm25_association`, and `s4_03_compute_block_rpm.py` to `s4_03_compute_block_gpd.py`, in line with the revised text, which describes the coefficients as associations. The computations are unchanged.
* `revision_analyses` was added. It holds the scripts of the analyses that are new in the revision, one folder per analysis, each with a README of its own: comparison with NLCD and other vegetation products (`nlcd_comparison`, `vegetation_products`; Supplementary Note 1), sensitivity to the buffer, the imagery dates and the vegetation types (`sensitivity`; Supplementary Notes 2-5), urban form (`urban_form`; Supplementary Note 6), air temperature (`air_temperature`; Supplementary Note 7), PM2.5 (`pm25`; Supplementary Note 8) and household-level exposure (`household_exposure`; Supplementary Note 9).
* `figure_tables` was added. It holds the city-level tables behind Figs. 2c, 4 and 5. For Fig. 5 it has the coefficients estimated with the covariates, which the revised figure uses, and those of Eq. 10 without them.
