# Air temperature across HOLC grades in 21 cities

Scripts behind Supplementary Note 7, Supplementary Figs. 10 and 28 and Supplementary Tables 11-13. The predicted evening air temperature and the temperature effect of each greenspace type come from the air temperature model described in Supplementary Note 7; the rasters of the 21 cities are in the folder `TEMP` of `config.py`.

| Script | What it does |
|---|---|
| `29_cooling_by_grade.py` | Mean predicted temperature, its posterior standard deviation and the temperature effect of vegetation by HOLC grade. |
| `29c_cooling_blocks.py` | The same by census block, with intervals from 2,000 bootstrap resamples of blocks within grade (Supplementary Table 11). |
| `29f_campaign_dates.py` | Dates of the temperature campaigns and of the imagery (Supplementary Table 12). |
| `29g_observed_by_grade.py <folder>` | The evening traverse measurements themselves by HOLC grade (Supplementary Table 13). The argument is the folder with the unpacked Heat Watch traverse files (OSF). |
| `29e_reply_table.py`, `29i_observed_table.py` | Rows of Supplementary Tables 11 and 13. |
| `29d_fig_34.py`, `29h_fig_traverse_vs_map.py` | Supplementary Figs. 10 and 28. |

The seed of the bootstrap is fixed; the draws depend on the set and order of the cities processed.
