"""Paths used by the scripts of this folder. Set the environment variables below or edit the defaults."""
import os

def _d(var, default):
    return os.environ.get(var, default).rstrip('/')

WORK = _d('PM25_WORK_DIR', '/path/to/pm25_work') + '/'           # downloads (ext/) and outputs (out/, fig/) of these scripts
DATA = _d('GREENSPACE_DATA_DIR', '/path/to/greenspace_data')     # data of the main analysis: per-city folders (Redlining_city_tile), PM25/City_stats_csv,
                                                                 # beta_PM25/betas_ALL_cities.csv, NLCD
BASE = _d('BASE_DATA_DIR', '/path/to/base_data')                 # OpenStreetMap extracts by state, USA Structures, census blocks
BUILT = _d('BUILT_DATA_DIR', '/path/to/built_environment_data')  # lidar building heights, SDGSAT-1 night-time light, points of interest, gridMET
AGG30 = _d('GREENSPACE_30M_DIR', '/path/to/greenspace_30m') + '/'  # 30-m aggregates of the 0.6-m greenspace map (agg/<city>.npz, anc/<city>.npz)
