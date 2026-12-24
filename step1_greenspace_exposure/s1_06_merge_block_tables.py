"""
Step 1 (Figure 1) - 6/6
Merge the block tables of all cities (blocks with a HOLC grade) into one CSV,
the input of the inter-grade statistics in step 2.

Input per city : Census2020/<city>_BLOCK-level-GE-redline.shp   (from s1_05)
Output         : <ROOT_DIR>/ALL_cities_BLOCK-level-GE-redline.csv

NOTE: Edit the CONFIG path below before running.
"""

import glob
import os

import geopandas as gpd
import pandas as pd
from tqdm import tqdm

# ----------------------------- CONFIG (edit these) ---------------------------
ROOT_DIR = "/path/to/Redlining_city_tile"      # one sub-folder per city
# -----------------------------------------------------------------------------

output_csv = os.path.join(ROOT_DIR, "ALL_cities_BLOCK-level-GE-redline.csv")
first_write = True

cities = [c for c in os.listdir(ROOT_DIR) if os.path.isdir(os.path.join(ROOT_DIR, c))]
for city in tqdm(cities, desc="Processing cities"):
    census_path = os.path.join(ROOT_DIR, city, "Census2020")
    if not os.path.isdir(census_path):
        continue

    for shp_file in glob.glob(os.path.join(census_path, "*_BLOCK-level-GE-redline.shp")):
        gdf = gpd.read_file(shp_file)
        df = pd.DataFrame(gdf)
        df["city"] = city

        if "geometry" in df.columns:
            df = df.drop(columns=["geometry"])

        # keep blocks with a HOLC grade
        if "grade" in df.columns:
            df = df.dropna(subset=["grade"])

        df.to_csv(output_csv, mode="w" if first_write else "a", header=first_write, index=False)
        first_write = False

print(f"Saved -> {output_csv}")
