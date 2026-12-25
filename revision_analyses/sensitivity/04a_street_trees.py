"""Leaf phenology and leaf type of the final 0.6-m map at the locations of inventoried street trees (Supplementary Note 5).

Reference: municipal street-tree inventories (species recorded in the field; 62 city files).  For every tree with
coordinates that falls inside the mapped extent of one of the 212 cities, the script reads the mapped class at the tree
location and the most frequent tree class within 3 m (11 x 11 pixels), which allows for the positional error of the
inventories.  Leaf phenology of the species comes from the inventory table (column PhenoType); leaf type is derived here
from the genus (conifers = needleleaf).  Output: out/street/<inventory>__<city>.npz with a count table
[phenology, leaf type, DBH bin, class at the point, majority tree class within 3 m].
"""
import os, sys; _HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE); import config
import sys, os, glob, warnings
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.windows import Window
from multiprocessing import Pool
warnings.filterwarnings("ignore")
DATA = config.DATA
EXP = config.WORK
CONIFER = {"pinus", "picea", "abies", "pseudotsuga", "tsuga", "thuja", "juniperus", "cupressus", "chamaecyparis", "cedrus", "sequoia", "sequoiadendron", "metasequoia", "taxodium", "larix", "taxus",
           "calocedrus", "cryptomeria", "araucaria", "podocarpus", "cupressocyparis", "cuprocyparis", "hesperocyparis", "platycladus", "cunninghamia", "sciadopitys", "callitris", "agathis",
           "afrocarpus", "torreya", "thujopsis", "pseudolarix", "glyptostrobus", "xanthocyparis", "callitropsis", "cephalotaxus", "nageia", "wollemia", "tetraclinis", "widdringtonia"}
PALM = {"washingtonia", "phoenix", "syagrus", "sabal", "archontophoenix", "roystonea", "cocos", "chamaerops", "trachycarpus", "butia", "brahea", "livistona", "arecastrum", "howea", "dypsis",
        "wodyetia", "ravenea", "bismarckia", "caryota", "rhapis", "chamaedorea", "veitchia", "adonidia", "ptychosperma", "serenoa", "acoelorrhaphe", "thrinax", "coccothrinax", "jubaea", "pritchardia"}
VAL = np.array([0, 2, 4, 6, 8, 10, 12, 13, 14]); LUT = np.zeros(256, np.uint8); LUT[VAL] = np.arange(9)       # class index 0..8
R = 5


def map_path(city):
    return config.map_path(city)


def load_inventory(f):
    d = pd.read_csv(f, usecols=["scientific_name", "genus", "PhenoType", "longitude_coordinate", "latitude_coordinate", "diameter_breast_height_CM", "condition"], low_memory=False)
    d = d.rename(columns={"longitude_coordinate": "lon", "latitude_coordinate": "lat", "diameter_breast_height_CM": "dbh"})
    d["lon"] = pd.to_numeric(d.lon, errors="coerce"); d["lat"] = pd.to_numeric(d.lat, errors="coerce"); d["dbh"] = pd.to_numeric(d.dbh, errors="coerce")
    d = d[d.lon.between(-180, -60) & d.lat.between(15, 72)]
    g = d.genus.astype(str).str.strip().str.lower(); p = d.PhenoType.astype(str).str.lower()
    d["phen"] = np.select([p.str.startswith("deciduous"), p.str.startswith("evergreen")], [0, 1], 2)           # 0 deciduous, 1 evergreen, 2 unknown
    d["leaf"] = np.select([g.isin(CONIFER), g.isin(PALM), g.isin(["nan", "", "none"])], [1, 2, 3], 0)        # 0 broadleaf, 1 needleleaf, 2 palm, 3 unknown
    d["dbin"] = np.select([d.dbh.isna(), d.dbh < 15, d.dbh < 30, d.dbh < 60], [4, 0, 1, 2], 3)               # <15, 15-30, 30-60, >=60 cm, unknown
    d["poor"] = d.condition.astype(str).str.lower().str.contains("dead|poor|stump|vacant|removed").astype(int)
    return d


def run(f):
    inv = os.path.basename(f).split("_Final")[0]; d = load_inventory(f)
    if len(d) == 0:
        return f"{inv}: no coordinates"
    d["done"] = False; msg = []
    for city, (l, b, r, t) in BOUNDS.items():
        m = (~d.done.values) & d.lon.between(l, r).values & d.lat.between(b, t).values
        if m.sum() < 200: continue
        bb = gpd.read_file(DATA + f"Redlining_city_tile/{city}/{city}_bbox.shp").to_crs(4326).unary_union
        x = d[m]; pts = gpd.GeoSeries(gpd.points_from_xy(x.lon, x.lat), crs=4326); ins = pts.within(bb).values
        x = x[ins]
        if len(x) < 200: continue
        d.loc[x.index, "done"] = True
        tab = np.zeros((3, 4, 5, 9, 6, 2), np.int64)        # phen, leaf, dbh bin, class at point, majority tree class within 3 m (0 none, 1..5), poor condition
        with rasterio.open(map_path(city)) as s:
            inv_t = ~s.transform; col, row = inv_t * (x.lon.values, x.lat.values); col = np.floor(col).astype(int); row = np.floor(row).astype(int)
            ok = (row >= R) & (row < s.height - R) & (col >= R) & (col < s.width - R)
            x, row, col = x[ok], row[ok], col[ok]; order = np.argsort(row); x, row, col = x.iloc[order], row[order], col[order]
            step = 2048
            for r0 in range(int(row.min()) // step * step, int(row.max()) + 1, step):
                k = (row >= r0) & (row < r0 + step)
                if not k.any(): continue
                top = max(r0 - R, 0); bot = min(r0 + step + R, s.height); c0 = max(int(col[k].min()) - R, 0); c1 = min(int(col[k].max()) + R + 1, s.width)
                a = LUT[s.read(1, window=Window(c0, top, c1 - c0, bot - top))]; rr = row[k] - top; cc = col[k] - c0
                cnt = np.zeros((k.sum(), 6), np.int32)
                for dy in range(-R, R + 1):
                    for dx in range(-R, R + 1):
                        v = a[rr + dy, cc + dx]; tr = (v >= 1) & (v <= 5); np.add.at(cnt, (np.nonzero(tr)[0], v[tr]), 1)
                maj = np.where(cnt[:, 1:].sum(1) > 0, cnt[:, 1:].argmax(1) + 1, 0); ctr = a[rr, cc]; xx = x[k]
                np.add.at(tab, (xx.phen.values, xx.leaf.values, xx.dbin.values, ctr, maj, xx.poor.values), 1)
        np.savez_compressed(EXP + f"out/street/{inv}__{city}.npz", tab=tab); msg.append(f"{city} {int(tab.sum())}")
    return f"{inv}: {len(d)} with coordinates -> " + (", ".join(msg) if msg else "no study city")


if __name__ == "__main__":
    cities = [l.strip() for l in open(os.path.join(_HERE, "cities.txt")) if l.strip()]
    BOUNDS = {}
    for c in cities:
        with rasterio.open(map_path(c)) as s: BOUNDS[c] = tuple(s.bounds)
    files = sorted(glob.glob(DATA + "StreetTree_validation/*_Final_2022-06-18.csv"))
    if len(sys.argv) > 1:                      # one inventory per array task
        print(run(files[int(sys.argv[1]) - 1]), flush=True)
    else:
        with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p:
            for m in p.imap_unordered(run, files): print(m, flush=True)
