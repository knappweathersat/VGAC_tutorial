# VGAC Tutorials

Jupyter notebook tutorials for working with **VIIRS Global Area Coverage (VGAC)** satellite data.

VGAC reduces the native VIIRS resolution (~750m) to a climate-monitoring grid (~3.9 km) while preserving sub-pixel statistics (min, max, standard deviation) that simple averaging discards. Each orbit file contains 22 spectral channels, geolocation, and viewing geometry in a single NetCDF-4 file.

## Tutorials

| # | Notebook | Topic |
|---|----------|-------|
| 1 | [VGAC_Tutorial_1_Data.ipynb](VGAC_Tutorial_1_Data.ipynb) | **Data basics** — open a VGAC file, explore channels, visualize IR/visible/RGB imagery, extract regional data with coastline overlays |
| 2 | [VGAC_Tutorial_2_Analysis.ipynb](VGAC_Tutorial_2_Analysis.ipynb) | **Analysis** — zonal statistics, deep convective clouds, NDVI vegetation index, IMG sub-pixel statistics, Day/Night Band |
| 3 | [VGAC_Tutorial_3_Mapping.ipynb](VGAC_Tutorial_3_Mapping.ipynb) | **Mapping** — orbital projection parameters, true-pixel rendering, inverse coordinate transforms |

Start with Tutorial 1. Tutorials 2 and 3 can be done in either order after that.

## Quick Start

```bash
pip install -r requirements.txt
jupyter notebook VGAC_Tutorial_1_Data.ipynb
```

### Requirements

- Python 3.8+
- netCDF4, NumPy, Matplotlib, Cartopy, Folium

All dependencies are listed in [requirements.txt](requirements.txt).

### Sample Data

Each notebook downloads its sample VGAC orbit file automatically on first run (~460 MB per file). No manual data setup is needed.

## What's in a VGAC File?

A single orbit file (~460 MB) contains one full revolution of the satellite:

- **Moderate-resolution (MOD) channels**: M01–M16 (visible through thermal IR)
- **Imaging (IMG) channels**: I01–I05 with sub-pixel min/max/stdev/count
- **Day/Night Band (DNB)**: Nighttime visible radiance
- **Geolocation**: Latitude, longitude arrays and orbital projection parameters
- **Viewing geometry**: Solar and satellite zenith/azimuth angles

## Supporting Files

- **[vgac_projection.py](vgac_projection.py)** — Projection library used by the Mapping tutorial: `earth_to_vgac()` (geographic coordinates → VGAC indices), `vgac_to_earth()` (VGAC indices → cell-centre coordinates) and `align_latlon_to_data()` (register the stored `lat`/`lon` arrays with the data arrays). Spherical Earth (R = 6378 km), matching the production VGAC code.

```python
from vgac_projection import earth_to_vgac, vgac_to_earth, align_latlon_to_data
import netCDF4

ds = netCDF4.Dataset('VGAC_sample_orbit.nc')
proj_lat0 = float(ds['proj_lat0'][:])
proj_lon0 = float(ds['proj_lon0'][:])
proj_rot  = float(ds['proj_rot'][:])
scantime  = ds['time'][:]

# Find the VGAC cell covering Charlotte, NC
i, j = earth_to_vgac(proj_lat0, proj_lon0, proj_rot, scantime,
                      lat=35.23, lon=-80.84)
# i = cross-track index (0-800), j = along-track scan index (0-10312)
bt = ds['M15'][j, i]   # all 2-D arrays are dimensioned [scan, pixel]

# Centre of that cell, computed from the projection parameters
lat_c, lon_c = vgac_to_earth(proj_lat0, proj_lon0, proj_rot, scantime, i, j)
```

**Note on the stored `lat`/`lon` arrays.** The coordinate arrays and the data arrays
are produced by two different routines and are offset by one cell in both axes:
`lat[j, i]`, `lon[j, i]` give the position of `M15[j+1, i+1]`. `earth_to_vgac()` returns
indices into the data arrays; use `align_latlon_to_data(lat, lon)` to obtain coordinate
arrays registered with the data (for example before calling `pcolormesh`). Tutorial 3
demonstrates this.

## References

- VGAC is produced by [NCICS](https://ncics.org/) in partnership with [NOAA/NCEI](https://www.ncei.noaa.gov/) from VIIRS data collected by the Suomi NPP, NOAA-20, and NOAA-21 satellites.
- VGAC was introduced at the [AMS 2019 Joint Satellite Conference](https://ams.confex.com/ams/JOINTSATMET/meetingapp.cgi/Paper/360556) 
- VGAC data is used by several [NOAA Climate Data Records](https://www.ncei.noaa.gov/products/climate-data-records)
- Supported by [Knapp WeatherSat](https://knappweathersat.com)