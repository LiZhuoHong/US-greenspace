"""
Step 1 (Figure 1) - 4/6
Compute Residential Greenspace Exposure (RGE / GE): the population-weighted
greenspace that residents are exposed to, by greenspace type, at the block and
the tract level (Methods, Eq. 4).

Block share of a greenspace type (from s1_01):

    G_b = veg_pixels / total_pixels

Tract exposure (Eq. 4):

    GE_t = sum_b( P_b * G_b ) / sum_b( P_b )        b = blocks of tract t

The block table stores the term of each block in this sum,

    GE_all_<form> = P_b * G_b / P_t                 (P_t = population of the tract)

so that summing GE_all_<form> over the blocks of a tract gives GE_t. The same is
done per race group, with the block and tract population of that group:

    GE_<race>_<veg> = G_b * P_b,race / P_t,race

Columns written:
    GE_<race>_<veg>            eight greenspace types
    GE_<race>_tot / _Tr / _Sh  all types, trees (EBL, DBL, ENL, DNL, Mix), shrubs (ES, DS)
    GE_all_Tr / _Sh / _Gr      trees, shrubs, grass, total population
    GE_all_tot                 GE_all_Tr + GE_all_Sh + GE_all_Gr

Each tract also receives the HOLC grade that holds most of its graded residents.

Input per city : Census2020/<city>_pop-race-inc-edu.shp   (blocks with pixel counts, population, scores)
                 redlining/<...>_clipped.shp               (HOLC polygons with 'grade')
Output per city: Census2020/<city>_BLOCK-level-GE.shp / .csv           (read by s1_05)
                 Census2020/<city>_BLOCK-level-GE-redline2.shp / .csv  (same table, name read by step 4)
                 Census2020/<city>_TRACT-level-GE-redline2.shp / .csv  (tract exposure with grade)

NOTE: Edit the CONFIG path below before running.
"""

import os

import geopandas as gpd
import numpy as np
import pandas as pd

# ----------------------------- CONFIG (edit these) ---------------------------
ROOT_DIR = "/path/to/Redlining_city_tile"      # one sub-folder per city
# -----------------------------------------------------------------------------

# census race field -> short label
U_FIELDS = ["U7L003", "U7L004", "U7L005", "U7L006", "U7L007", "U7L008", "U7L009", "U7L010"]
RACE_MAP = {
    "U7L003": "Wh", "U7L004": "Bl", "U7L005": "AI",
    "U7L006": "As", "U7L007": "NH", "U7L008": "oth",
    "U7L009": "mul", "U7L010": "Hi",
}

# vegetation pixel column -> short label
PIX_FIELDS = ["pix_2", "pix_4", "pix_6", "pix_8", "pix_10", "pix_12", "pix_13", "pix_14"]
VEG_MAP = {
    "pix_2": "EBL", "pix_4": "DBL", "pix_6": "ENL", "pix_8": "DNL",
    "pix_10": "Mix", "pix_12": "ES", "pix_13": "DS", "pix_14": "Grass",
}

TR_TYPES = ["EBL", "DBL", "ENL", "DNL", "Mix"]   # tree canopy classes
SH_TYPES = ["ES", "DS"]                          # shrub classes
MEAN_FIELDS = ["edu_score", "income_s_1"]

for city in os.listdir(ROOT_DIR):
    city_path = os.path.join(ROOT_DIR, city)
    census_path = os.path.join(city_path, "Census2020")
    if not os.path.isdir(census_path):
        continue

    shp_files = [f for f in os.listdir(census_path) if f.endswith("_pop-race-inc-edu.shp")]
    if len(shp_files) == 0:
        continue

    shp_path = os.path.join(census_path, shp_files[0])
    print(f"\n=== Processing {city}: {shp_path} ===")

    # read the block table and drop GE columns of earlier runs
    new_gdf = gpd.read_file(shp_path)
    ge_old_cols = [c for c in new_gdf.columns if c.startswith("GE")]
    if ge_old_cols:
        new_gdf = new_gdf.drop(columns=ge_old_cols)

    # ----------------------- Step 1: block total population ------------------
    new_gdf["row_pop_total"] = new_gdf[U_FIELDS].sum(axis=1)

    # ----------------------- Step 1.1: race population per tract -------------
    tract_race_pop = (
        new_gdf.groupby("TRACTCE20")[U_FIELDS]
        .sum()
        .reset_index()
        .set_index("TRACTCE20")
    )

    # ----------------------- Step 2: per-block GE by race and type -----------
    for idx, row in new_gdf.iterrows():
        tract_id = row["TRACTCE20"]

        for U in U_FIELDS:
            race_short = RACE_MAP[U]
            total_race_pop = tract_race_pop.loc[tract_id, U]

            # no residents of this group in the tract -> GE = 0
            if total_race_pop == 0 or pd.isna(total_race_pop):
                for pix in PIX_FIELDS:
                    new_gdf.loc[idx, f"GE_{race_short}_{VEG_MAP[pix]}"] = 0
                continue

            for pix in PIX_FIELDS:
                new_gdf.loc[idx, f"GE_{race_short}_{VEG_MAP[pix]}"] = (
                    (row[pix] / row["pix_total"]) * row[U] / total_race_pop
                )

    # clean invalid values
    ge_cols = [c for c in new_gdf.columns if c.startswith("GE_")]
    new_gdf[ge_cols] = new_gdf[ge_cols].replace([np.inf, -np.inf], np.nan).fillna(0)

    # ----------------------- Step 3: GE_<race>_tot / _Tr / _Sh ---------------
    for U in U_FIELDS:
        race_short = RACE_MAP[U]
        new_gdf[f"GE_{race_short}_tot"] = new_gdf[[f"GE_{race_short}_{VEG_MAP[p]}" for p in PIX_FIELDS]].sum(axis=1)
        new_gdf[f"GE_{race_short}_Tr"] = new_gdf[[f"GE_{race_short}_{t}" for t in TR_TYPES]].sum(axis=1)
        new_gdf[f"GE_{race_short}_Sh"] = new_gdf[[f"GE_{race_short}_{s}" for s in SH_TYPES]].sum(axis=1)

    # ----------------------- Step 4: GE_all_* (Eq. 4, tract population) ------
    tract_pop_total = new_gdf.groupby("TRACTCE20")["row_pop_total"].transform("sum")

    new_gdf["GE_all_Tr"] = new_gdf["row_pop_total"] * (
        new_gdf[["pix_2", "pix_4", "pix_6", "pix_8", "pix_10"]].sum(axis=1) / new_gdf["pix_total"]
    ) / tract_pop_total

    new_gdf["GE_all_Sh"] = new_gdf["row_pop_total"] * (
        new_gdf[["pix_12", "pix_13"]].sum(axis=1) / new_gdf["pix_total"]
    ) / tract_pop_total

    new_gdf["GE_all_Gr"] = new_gdf["row_pop_total"] * (new_gdf["pix_14"] / new_gdf["pix_total"]) / tract_pop_total

    new_gdf["GE_all_tot"] = new_gdf["GE_all_Tr"] + new_gdf["GE_all_Sh"] + new_gdf["GE_all_Gr"]

    # ----------------------- Step 5: save the block table --------------------
    for suffix in ("_BLOCK-level-GE", "_BLOCK-level-GE-redline2"):
        block_out = os.path.join(census_path, shp_files[0].replace("_pop-race-inc-edu", suffix))
        new_gdf.to_file(block_out)
        new_gdf.drop(columns="geometry").to_csv(block_out.replace(".shp", ".csv"), index=False)
        print(f"Saved block-level GE -> {block_out}")

    # ----------------------- Step 6: aggregate to tracts ---------------------
    ge_all_cols = [c for c in new_gdf.columns if c.startswith("GE_all")]
    sum_fields = U_FIELDS + PIX_FIELDS + ["row_pop_total"] + ge_cols + ge_all_cols
    agg_dict = {c: "sum" for c in sum_fields}
    agg_dict.update({c: "mean" for c in MEAN_FIELDS})
    agg_dict["geometry"] = "first"

    gdf_tract = new_gdf.groupby("TRACTCE20").agg(agg_dict).reset_index()

    for col in ["STATEFP20", "COUNTYFP20"]:
        tmp = new_gdf.groupby("TRACTCE20")[col].first().reset_index()
        gdf_tract = gdf_tract.merge(tmp, on="TRACTCE20", how="left")

    gdf_tract = gpd.GeoDataFrame(gdf_tract, geometry="geometry", crs=new_gdf.crs)

    # ----------------------- Step 7: HOLC grade of blocks and tracts ---------
    redline_folder = os.path.join(city_path, "redlining")

    if os.path.exists(redline_folder):
        red_files = [f for f in os.listdir(redline_folder) if f.endswith("_clipped.shp")]
        if red_files:
            gdf_red = gpd.read_file(os.path.join(redline_folder, red_files[0]))
            if gdf_red.crs != new_gdf.crs:
                gdf_red = gdf_red.to_crs(new_gdf.crs)

            new_gdf["grade"] = None
            for idx, block in new_gdf.iterrows():
                overlaps = gdf_red[gdf_red.intersects(block.geometry)]
                if len(overlaps) > 0:
                    new_gdf.at[idx, "grade"] = overlaps.iloc[0]["grade"]

    # a tract takes the grade that holds most of its graded residents
    gdf_tract["grade"] = None
    for tract_id, tract_blocks in new_gdf.groupby("TRACTCE20"):
        block_grades = tract_blocks["grade"].dropna()
        if len(block_grades) == 0:
            gdf_tract.loc[gdf_tract["TRACTCE20"] == tract_id, "grade"] = None
        else:
            pop_per_grade = tract_blocks.groupby("grade")["row_pop_total"].sum()
            gdf_tract.loc[gdf_tract["TRACTCE20"] == tract_id, "grade"] = pop_per_grade.idxmax()

    # ----------------------- Step 8: save the tract table --------------------
    tract_out = os.path.join(
        census_path,
        shp_files[0].replace("_pop-race-inc-edu", "_TRACT-level-GE-redline2")
    )
    gdf_tract.to_file(tract_out)
    gdf_tract.drop(columns="geometry").to_csv(tract_out.replace(".shp", ".csv"), index=False)
    print(f"Saved tract-level GE -> {tract_out}")
