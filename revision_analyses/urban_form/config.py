"""Paths. Set the environment variables below, or edit the defaults."""
import os


def _d(name, default):
    return os.environ.get(name, default)


# work folders (inputs prepared by the scripts, and their outputs, under <folder>/out and <folder>/fig)
W15 = _d('NLCD_WORK_DIR', '/path/to/work_nlcd_comparison') + '/'            # ../nlcd_comparison
W24 = _d('PRODUCTS_WORK_DIR', '/path/to/work_vegetation_products') + '/'    # ../vegetation_products
WORK = _d('REVISION_WORK_DIR', '/path/to/work_revision') + '/'              # sensitivity, household_exposure, urban_form, air_temperature
# data
DATA = _d('GREENSPACE_DATA_DIR', '/path/to/greenspace_data') + '/'          # city folders of the main analysis (block tables, HOLC maps, structures, NLCD)
MAPS = _d('GREENSPACE_MAP_DIR', '/path/to/greenspace_maps')                 # 0.6-m greenspace maps, one GeoTIFF per city
TEMP = _d('TEMPERATURE_DIR', '/path/to/temperature_rasters')                # predicted air temperature and temperature effects of the 21 cities
VECTOR_TABLE = _d('VECTOR_TABLE', '/path/to/city_vector_stats.csv')         # disparity vector of each city (Fig. 4)


def map_path(city):
    """0.6-m greenspace map of one city."""
    return os.path.join(MAPS, city + '.tif')
