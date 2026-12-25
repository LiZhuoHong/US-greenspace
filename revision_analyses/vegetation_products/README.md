# Comparison with products that describe urban vegetation

The map is compared, on the 30-m grid of `../nlcd_comparison`, with the Meta/WRI 1-m canopy height, the 10-m GLC_FCS10 classes, the enhanced urban tree canopy cover of Corro et al. (2025), and Sentinel-2 NDVI. The tables written here are also read by `../sensitivity` (Supplementary Notes 3-5; Supplementary Fig. 25).

| Script | What it does |
|---|---|
| `01_meta_glc_tiles.py <city>` | Canopy height and GLC_FCS10 class of the tiles of a city on the 30-m grid, and their cross-tabulation with the classes of the map (`out/tiles/<city>.npz`). |
| `02_s2_ndvi.py <city>` | Median NDVI of the Sentinel-2 scenes of June to August of the year of the imagery (15 May to 30 September where fewer than three scenes are found), averaged to 30 m (`out/s2/<city>.npz`). Scenes are read from the Planetary Computer. |
| `03_analysis.py` | Agreement of the map with each product, composition of the map along each product, and the gradient across HOLC grades according to each product. |
| `04_figures.py` | Figures. |
