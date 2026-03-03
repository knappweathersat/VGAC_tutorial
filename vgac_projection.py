"""
VGAC Projection Library
========================

Converts between geographic (lat/lon) coordinates and VGAC satellite
pixel coordinates using the orbital projection parameters stored in
VGAC NetCDF files (proj_lat0, proj_lon0, proj_rot, time).

The core function ``earth_to_vgac()`` implements inverse mapping:
given any point on Earth, it determines which VGAC pixel covers that
location. This enables "true pixel" rendering where each VGAC footprint
appears at its actual shape and size on a map.

The algorithm applies a sequence of 3D rotations on the WGS84 ellipsoid
to transform geographic coordinates into the satellite scanning reference
frame, with an iterative correction for Earth rotation during the orbit.

Algorithm ported from IDL implementation by Ken Knapp (NOAA/NCDC/RSAD, 2019).

Usage
-----
    from vgac_projection import earth_to_vgac

    # Read projection parameters from a VGAC file
    ds = netCDF4.Dataset('VGAC_orbit.nc')
    proj_lat0 = float(ds.variables['proj_lat0'][:])
    proj_lon0 = float(ds.variables['proj_lon0'][:])
    proj_rot  = float(ds.variables['proj_rot'][:])
    scantime  = ds.variables['time'][:]

    # Find the VGAC pixel covering Charlotte, NC
    i, j = earth_to_vgac(proj_lat0, proj_lon0, proj_rot, scantime,
                          lat=35.23, lon=-80.84)
    # i = cross-track pixel (0-800, nadir = 400)
    # j = along-track scan  (0-10312)
"""

import numpy as np

# ── WGS84 Earth Ellipsoid Constants ────────────────────
AE = 6378.1370    # Semi-major axis (equatorial radius, km)
BE = 6356.7523    # Semi-minor axis (polar radius, km)
OMF2 = (BE / AE) ** 2  # Oblateness squared ~ 0.99331

# ── VGAC Pixel Geometry ────────────────────────────────
DD = 3.9           # VGAC footprint size (km)
RE = 6378.0        # Earth radius (km) — matches forward transform in grid.py
DTOR = np.pi / 180.0
ANGD = DD / RE / DTOR  # Angular pixel size ~ 0.0350 degrees

# ── VGAC Grid Dimensions ──────────────────────────────
NX = 801           # Cross-track pixels
NADIR = 401        # Nadir pixel index — matches production granule_processor.py
                   # which uses ceil(801/2) = 401. The forward transform (grid.py)
                   # puts nadir at array index 400; this +1 offset is embedded in
                   # all production VGAC data files.


def earth2xyz(lat, lon):
    """
    Convert geodetic (lat, lon) to Cartesian (x, y, z) on the WGS84 ellipsoid.

    Parameters
    ----------
    lat, lon : array_like
        Geodetic latitude and longitude in degrees.

    Returns
    -------
    x, y, z : ndarray
        Earth-centered Cartesian coordinates (km).
    """
    lat_rad = np.asarray(lat, dtype=np.float64) * DTOR
    lon_rad = np.asarray(lon, dtype=np.float64) * DTOR

    # Geodetic -> geocentric latitude (accounts for Earth's oblateness)
    philat = np.arctan(OMF2 * np.tan(lat_rad))

    # Ellipsoidal radius at this latitude
    p = OMF2 - 1.0
    earthradius = AE * np.sqrt(1.0 + p * np.sin(philat) ** 2)

    x = earthradius * np.cos(philat) * np.cos(lon_rad)
    y = earthradius * np.cos(philat) * np.sin(lon_rad)
    z = earthradius * np.sin(philat)

    return x, y, z


def xyz2earth(x, y, z, geocentric=False):
    """
    Convert Cartesian (x, y, z) to geodetic (or geocentric) lat/lon.

    Parameters
    ----------
    x, y, z : array_like
        Earth-centered Cartesian coordinates (km).
    geocentric : bool, optional
        If True, return geocentric latitude. Default: geodetic.

    Returns
    -------
    lat, lon : ndarray
        Latitude and longitude in degrees.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)

    # Geocentric latitude
    geolat = np.arctan2(z, np.sqrt(x**2 + y**2))

    if geocentric:
        lat_rad = geolat
    else:
        # Geocentric -> geodetic
        lat_rad = np.arctan(np.tan(geolat) / OMF2)

    lon_rad = np.arctan2(y, x)

    return lat_rad / DTOR, lon_rad / DTOR


def earth_to_vgac(proj_lat0, proj_lon0, proj_rot, scantime, lat, lon,
                  n_iter=5, debug=False):
    """
    Convert geographic (lat, lon) to VGAC pixel indices (i, j).

    For any point on Earth, determines which VGAC pixel covers it by
    applying 3D rotations to transform into the satellite scanning frame,
    with iterative correction for Earth rotation during the orbit.

    Parameters
    ----------
    proj_lat0 : float
        Sub-satellite latitude at orbit reference point (degrees).
    proj_lon0 : float
        Sub-satellite longitude at orbit reference point (degrees).
    proj_rot : float
        Orbit yaw/rotation angle (degrees). Stored as 360 - orbit_angle.
    scantime : array_like, shape (nscn,)
        Time for each scan line (hours since proj_time0).
    lat, lon : array_like
        Geographic coordinates of target points (degrees).
        Can be scalars, 1D, or 2D arrays.
    n_iter : int, optional
        Number of Earth rotation convergence iterations (default: 5).
    debug : bool, optional
        If True, print convergence diagnostics for each iteration.

    Returns
    -------
    i : ndarray of int
        Cross-track pixel index (0-800, nadir = 400).
        Values outside [0, 800] indicate the point is off the swath.
    j : ndarray of int
        Along-track scan index (0 to nscn-1).
        Values outside [0, nscn-1] indicate the point is outside the orbit.
    """
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    scantime = np.asarray(scantime, dtype=np.float64).ravel()
    scantime = np.nan_to_num(scantime, nan=0.0)
    ny = len(scantime)

    # Along-track angular spacing: the VGAC grid spans exactly 360 degrees
    # over nscn scan lines. This differs slightly from ANGD (= DD/RE) because
    # ANGD is the physical footprint angle while 360/nscn is the grid spacing.
    # Using ANGD for j causes a cumulative drift of ~0.5%/scan.
    scan_angd = 360.0 / ny

    # Use proj_lat0 directly — NO geodetic-to-geocentric conversion.
    # The forward transform (grid.py) uses spherical trig, so the stored
    # lat/lon are on a sphere, not an oblate ellipsoid.
    plat = float(proj_lat0)

    # Pre-compute rotation matrix elements (constant for the orbit)
    sw = np.sin(-plat * DTOR)
    cw = np.cos(-plat * DTOR)
    sg = np.sin(-float(proj_rot) * DTOR)
    cg = np.cos(-float(proj_rot) * DTOR)

    # Iterative Earth rotation correction
    # The Earth rotates ~25 deg during one orbit. We don't know which scan
    # line (j) a point falls on until we compute the transform, but the
    # Earth rotation correction depends on j. So we iterate: guess j,
    # compute the correction, re-transform, refine j, until convergence.
    dlon = np.zeros_like(lat)

    for iteration in range(n_iter):
        dlon_old = dlon.copy()
        lon_corr = lon + dlon

        # Step 1: Remove sub-satellite longitude offset
        p1l = lon_corr - float(proj_lon0)

        # Step 2: Geographic -> Cartesian (SPHERICAL Earth)
        # Matches the forward transform in grid.py which uses unit-sphere trig
        lat_rad = lat * DTOR
        lon_rad = p1l * DTOR
        xp = np.cos(lat_rad) * np.cos(lon_rad)
        yp = np.cos(lat_rad) * np.sin(lon_rad)
        zp = np.sin(lat_rad)

        # Step 3: Rotate about Y-axis by -plat (undo sub-satellite lat)
        xpp = xp * cw - zp * sw
        zpp = xp * sw + zp * cw

        # Step 4: Rotate about X-axis by -proj_rot (undo orbit yaw)
        yppp = yp * cg + zpp * sg
        zppp = -yp * sg + zpp * cg

        # Step 5: Cartesian -> lat/lon in satellite scanning frame (spherical)
        lat2 = np.arctan2(zppp, np.sqrt(xpp**2 + yppp**2)) / DTOR
        lon2 = np.arctan2(yppp, xpp) / DTOR

        # Ensure positive longitudes for scan indexing
        lon2 = np.where(lon2 < 0, lon2 + 360.0, lon2)

        # Step 6: Satellite angles -> pixel indices
        # Cross-track uses ANGD (physical footprint), along-track uses scan_angd (grid spacing)
        i = np.floor(lat2 / ANGD + NADIR).astype(np.int64)
        j = np.floor((lon2 + scan_angd / 2.0) / scan_angd).astype(np.int64)

        # Step 7: Update Earth rotation correction
        # Earth rotates 15 deg/hour; scantime is in hours since orbit start
        ok = (j >= 0) & (j < ny)
        dlon_new = np.zeros_like(dlon)
        dlon_new[ok] = scantime[j[ok]] * 15.0
        dlon = dlon_new

        if debug:
            delta = np.mean(np.abs(dlon - dlon_old))
            n_ok = np.sum(ok)
            print(f"  iter {iteration}: mean |Δdlon| = {delta:.6f}°, "
                  f"mean dlon = {np.mean(dlon):.4f}°, valid = {n_ok}")

    return i, j


def vgac_to_earth(proj_lat0, proj_lon0, proj_rot, lat_sat, lon_sat):
    """
    Convert satellite-frame coordinates to geographic (lat, lon).

    This is the forward mapping (satellite -> Earth). No iteration is
    needed because the scan line is known.

    Parameters
    ----------
    proj_lat0, proj_lon0, proj_rot : float
        VGAC projection parameters (degrees).
    lat_sat, lon_sat : array_like
        Coordinates in the satellite scanning frame (degrees).

    Returns
    -------
    lat, lon : ndarray
        Geographic latitude and longitude (degrees).
    """
    lat_sat = np.asarray(lat_sat, dtype=np.float64)
    lon_sat = np.asarray(lon_sat, dtype=np.float64)

    # Geocentric sub-satellite latitude
    plat_geo = np.arctan(OMF2 * np.tan(float(proj_lat0) * DTOR)) / DTOR

    sw = np.sin(-plat_geo * DTOR)
    cw = np.cos(-plat_geo * DTOR)
    sg = np.sin(-float(proj_rot) * DTOR)
    cg = np.cos(-float(proj_rot) * DTOR)

    # Satellite coords -> Cartesian
    x, y, z = earth2xyz(lat_sat, lon_sat)

    # Undo yaw (rotate about X-axis, transpose of forward rotation)
    y2 = y * cg - z * sg
    z2 = y * sg + z * cg

    # Undo latitude (rotate about Y-axis, transpose of forward rotation)
    x1 = x * cw + z2 * sw
    z1 = -x * sw + z2 * cw

    # Cartesian -> geographic lat/lon
    lat, lon_ = xyz2earth(x1, y2, z1)
    lon = lon_ + float(proj_lon0)

    return lat, lon
