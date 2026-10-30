"""
VGAC Projection Library
========================

Converts between geographic (lat/lon) coordinates and VGAC grid indices
using the orbital projection parameters stored in every VGAC NetCDF file
(``proj_lat0``, ``proj_lon0``, ``proj_rot``, ``time``).

``earth_to_vgac()`` is the inverse mapping: given any point on Earth it
returns the VGAC cell that covers it. This enables "true pixel" rendering
where each VGAC footprint appears at its actual shape and size on a map.
``vgac_to_earth()`` is the forward mapping: given a VGAC cell it returns
the geographic coordinates of the cell centre.

Earth model
-----------
VGAC is defined on a **sphere** of radius 6378 km. The production code
that builds the grid (``vgac/utils/grid.py``) and the code that places
VIIRS pixels on it (``vgac/processing/granule_processor.py``) both use
spherical trigonometry with ``EARTH_RADIUS = 6378.0`` km, so this module
does the same. No ellipsoid (WGS84) corrections are applied anywhere.

Index conventions
-----------------
All 2-D arrays in a VGAC file are dimensioned ``(nscn, npix)`` = (10313,
801) and are indexed ``arr[j, i]`` with ``j`` the along-track scan and
``i`` the cross-track cell.

Two families of arrays are produced by two different production routines
and use slightly different origins:

* ``lat`` / ``lon`` are evaluated analytically from the projection
  parameters at every cell centre. Their nadir is column ``i = 400`` and
  ``proj_lat0``/``proj_lon0`` are the coordinates of cell ``(j=0, i=400)``.
* The radiance, IMG, DNB and angle arrays are VIIRS pixel averages placed
  on the grid by a routine whose nadir is column ``i = 401`` and whose
  scans start one cell later.

The net effect, present in every production VGAC file, is a one-cell
shift in both axes::

    lat[j, i], lon[j, i]  is the location of  data[j + 1, i + 1]

``earth_to_vgac()`` therefore returns, by default, indices into the data
arrays (``data_indices=True``). Pass ``data_indices=False`` to obtain the
indices of the matching ``lat``/``lon`` cell instead. The helper
``align_latlon_to_data()`` shifts the stored coordinate arrays so they can
be used directly with the data arrays (e.g. in ``pcolormesh``).

Algorithm ported from IDL implementation by Ken Knapp (NOAA/NCDC/RSAD, 2019).

Usage
-----
    from vgac_projection import earth_to_vgac, vgac_to_earth

    ds = netCDF4.Dataset('VGAC_orbit.nc')
    proj_lat0 = float(ds.variables['proj_lat0'][:])
    proj_lon0 = float(ds.variables['proj_lon0'][:])
    proj_rot  = float(ds.variables['proj_rot'][:])
    scantime  = ds.variables['time'][:]

    # Find the VGAC cell covering Charlotte, NC
    i, j = earth_to_vgac(proj_lat0, proj_lon0, proj_rot, scantime,
                          lat=35.23, lon=-80.84)
    bt = ds.variables['M15'][j, i]          # data arrays are [scan, pixel]
    # i = cross-track cell (0-800, nadir = 401 in the data arrays)
    # j = along-track scan (0-10312)
    # The stored coordinates of that cell are lat[j-1, i-1], lon[j-1, i-1]
"""

import numpy as np

# ── VGAC cell geometry (spherical Earth, as in production grid.py) ──
DD = 3.9               # VGAC cell size (km)
RE = 6378.0            # Earth radius (km) — VIIRSConstants.EARTH_RADIUS
DTOR = np.pi / 180.0
ANGD = DD / RE / DTOR  # Cross-track angular cell size ~ 0.03504 degrees

# ── VGAC grid dimensions and index conventions ─────────────────────
NX = 801               # Cross-track cells
NSCN = 10313           # Along-track scans in a full orbit
LATLON_NADIR = 400     # Nadir column of the stored lat/lon arrays (grid.py)
NADIR = 401            # Nadir column of the data arrays
                       # (granule_processor.py: round(angle/DSC) + ceil(801/2))
DATA_OFFSET = 1        # data[j + 1, i + 1] is located at lat/lon[j, i]


def _rotation_terms(proj_lat0, proj_rot):
    """Sine/cosine of the two orbit rotation angles (degrees in)."""
    plat = float(proj_lat0)
    prot = float(proj_rot)
    return (np.sin(plat * DTOR), np.cos(plat * DTOR),
            np.sin(prot * DTOR), np.cos(prot * DTOR))


def earth_to_vgac(proj_lat0, proj_lon0, proj_rot, scantime, lat, lon,
                  n_iter=5, debug=False, data_indices=True):
    """
    Convert geographic (lat, lon) to VGAC grid indices (i, j).

    For any point on Earth, determines which VGAC cell covers it by
    applying 3-D rotations on a sphere to transform into the satellite
    scanning frame, with an iterative correction for Earth rotation
    during the orbit.

    Parameters
    ----------
    proj_lat0 : float
        Sub-satellite latitude at the orbit reference point (degrees).
    proj_lon0 : float
        Sub-satellite longitude at the orbit reference point (degrees).
    proj_rot : float
        Orbit rotation angle (degrees). Stored as 360 - orbit_angle.
    scantime : array_like, shape (nscn,)
        Time of each scan line (hours since the first scan). This is the
        ``time`` variable of the VGAC file.
    lat, lon : array_like
        Geographic coordinates of the target points (degrees).
        Can be scalars, 1-D or 2-D arrays.
    n_iter : int, optional
        Number of Earth-rotation convergence iterations (default 5).
    debug : bool, optional
        If True, print convergence diagnostics for each iteration.
    data_indices : bool, optional
        If True (default) the returned indices address the radiance,
        IMG, DNB and angle arrays (``M15[j, i]`` etc.). If False they
        address the stored ``lat``/``lon`` arrays, which are offset by
        one cell in both axes (see module docstring).

    Returns
    -------
    i : ndarray of int
        Cross-track index (0-800). Values outside [0, 800] mean the
        point is off the swath.
    j : ndarray of int
        Along-track scan index (0 to nscn-1). Values outside that range
        mean the point is outside the orbit.
    """
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    scantime = np.asarray(scantime, dtype=np.float64).ravel()
    scantime = np.nan_to_num(scantime, nan=0.0)
    ny = len(scantime)

    # Along-track angular spacing: the grid spans exactly 360 degrees over
    # nscn scans. This is slightly smaller than ANGD (3.9 km / 6378 km);
    # using ANGD along-track would drift by ~38 scans over an orbit.
    scan_angd = 360.0 / ny

    # Rotation terms. The stored proj_lat0 is a spherical latitude
    # (grid.py works on the unit sphere), so it is used directly.
    sw, cw, sg, cg = _rotation_terms(proj_lat0, proj_rot)

    # Iterative Earth-rotation correction. Earth turns ~25 deg during one
    # orbit. The correction depends on the scan line j, which we only know
    # after the transform, so: guess j, correct, re-transform, refine.
    dlon = np.zeros_like(lat)
    i_ll = np.zeros(lat.shape, dtype=np.int64)
    j_ll = np.zeros(lat.shape, dtype=np.int64)

    for iteration in range(n_iter):
        dlon_old = dlon.copy()
        lon_corr = lon + dlon

        # Step 1: remove the sub-satellite longitude
        p1l = lon_corr - float(proj_lon0)

        # Step 2: geographic -> Cartesian on the unit sphere
        lat_rad = lat * DTOR
        lon_rad = p1l * DTOR
        xp = np.cos(lat_rad) * np.cos(lon_rad)
        yp = np.cos(lat_rad) * np.sin(lon_rad)
        zp = np.sin(lat_rad)

        # Step 3: rotate about the Y axis by -proj_lat0 (undo sub-satellite latitude)
        xpp = xp * cw + zp * sw
        zpp = -xp * sw + zp * cw

        # Step 4: rotate about the X axis by -proj_rot (undo orbit rotation)
        yppp = yp * cg - zpp * sg
        zppp = yp * sg + zpp * cg

        # Step 5: Cartesian -> angles in the satellite scanning frame
        lat2 = np.arctan2(zppp, np.sqrt(xpp**2 + yppp**2)) / DTOR
        lon2 = np.arctan2(yppp, xpp) / DTOR
        lon2 = np.where(lon2 < 0, lon2 + 360.0, lon2)   # [0, 360) along track

        # Step 6: angles -> indices of the lat/lon arrays. In this frame
        # (origin = centre of lat/lon cell (j=0, i=400)) the lat/lon cell
        # (j, i) sits at lat2 = (i - 400) * ANGD, lon2 = j * scan_angd.
        i_ll = (np.round(lat2 / ANGD) + LATLON_NADIR).astype(np.int64)
        j_ll = np.round(lon2 / scan_angd).astype(np.int64)

        # Step 7: update the Earth-rotation correction (15 deg per hour)
        ok = (j_ll >= 0) & (j_ll < ny)
        dlon_new = np.zeros_like(dlon)
        dlon_new[ok] = scantime[j_ll[ok]] * 15.0
        dlon = dlon_new

        if debug:
            delta = np.mean(np.abs(dlon - dlon_old))
            print(f"  iter {iteration}: mean |Δdlon| = {delta:.6f}°, "
                  f"mean dlon = {np.mean(dlon):.4f}°, valid = {np.sum(ok)}")

    if data_indices:
        return i_ll + DATA_OFFSET, j_ll + DATA_OFFSET
    return i_ll, j_ll


def vgac_to_earth(proj_lat0, proj_lon0, proj_rot, scantime, i, j,
                  data_indices=True):
    """
    Convert VGAC grid indices (i, j) to the geographic coordinates of the
    cell centre. This is the inverse of ``earth_to_vgac()``.

    Parameters
    ----------
    proj_lat0, proj_lon0, proj_rot : float
        VGAC projection parameters (degrees), as for ``earth_to_vgac``.
    scantime : array_like, shape (nscn,)
        Time of each scan line (hours since the first scan).
    i, j : array_like of int
        Cross-track and along-track indices. Fractional values are
        allowed (e.g. i + 0.5 for a cell edge).
    data_indices : bool, optional
        If True (default) ``i, j`` address the data arrays; if False they
        address the stored ``lat``/``lon`` arrays.

    Returns
    -------
    lat, lon : ndarray
        Geographic latitude and longitude of the cell centres (degrees,
        longitude in [-180, 180]).
    """
    i = np.asarray(i, dtype=np.float64)
    j = np.asarray(j, dtype=np.float64)
    scantime = np.asarray(scantime, dtype=np.float64).ravel()
    scantime = np.nan_to_num(scantime, nan=0.0)
    ny = len(scantime)
    scan_angd = 360.0 / ny

    off = DATA_OFFSET if data_indices else 0
    i_ll = i - off                    # indices in the lat/lon convention
    j_ll = j - off

    # Angles in the satellite scanning frame
    lat_sat = (i_ll - LATLON_NADIR) * ANGD
    lon_sat = j_ll * scan_angd

    sw, cw, sg, cg = _rotation_terms(proj_lat0, proj_rot)

    # Satellite frame -> Cartesian on the unit sphere
    lat_rad = lat_sat * DTOR
    lon_rad = lon_sat * DTOR
    x = np.cos(lat_rad) * np.cos(lon_rad)
    y = np.cos(lat_rad) * np.sin(lon_rad)
    z = np.sin(lat_rad)

    # Undo step 4: rotate about the X axis by +proj_rot
    y2 = y * cg + z * sg
    z2 = -y * sg + z * cg

    # Undo step 3: rotate about the Y axis by +proj_lat0
    x1 = x * cw - z2 * sw
    z1 = x * sw + z2 * cw

    # Cartesian -> geographic
    lat = np.arctan2(z1, np.sqrt(x1**2 + y2**2)) / DTOR
    lon = np.arctan2(y2, x1) / DTOR + float(proj_lon0)

    # Remove the Earth rotation that earth_to_vgac added for this scan
    jt = np.clip(np.round(j_ll).astype(np.int64), 0, ny - 1)
    lon = lon - scantime[jt] * 15.0

    lon = (lon + 180.0) % 360.0 - 180.0
    return lat, lon


def align_latlon_to_data(lat, lon):
    """
    Shift the stored ``lat``/``lon`` arrays so they are registered with
    the data arrays.

    In production VGAC files ``lat[j, i]`` is the position of
    ``data[j + 1, i + 1]``. This returns arrays ``lat_d``, ``lon_d`` of the
    same shape with ``lat_d[j + 1, i + 1] = lat[j, i]``, so that
    ``pcolormesh(lon_d, lat_d, M15)`` (or any index-paired use) is
    correctly located.

    The first scan (``j = 0``) and first cross-track cell (``i = 0``) of the
    data arrays have no stored coordinates. They are filled by linear
    extrapolation from the two neighbouring cells (the grid is smooth, so
    the error is of order metres, far below the 3.9 km cell size) so that
    the returned arrays contain no NaN edges and can be passed straight to
    ``pcolormesh``.

    The equivalent slicing, if you prefer to trim instead of shift, is
    ``data[1:, 1:]`` paired with ``lat[:-1, :-1]`` and ``lon[:-1, :-1]``.

    Parameters
    ----------
    lat, lon : array_like, shape (nscn, npix)
        Stored VGAC coordinate arrays (masked values should already be NaN).

    Returns
    -------
    lat_d, lon_d : ndarray, shape (nscn, npix)
        Coordinates of the data cells.
    """
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    o = DATA_OFFSET
    lat_d = np.full(lat.shape, np.nan)
    lon_d = np.full(lon.shape, np.nan)
    lat_d[o:, o:] = lat[:-o, :-o]
    lon_d[o:, o:] = lon[:-o, :-o]

    def _extrapolate(a, axis):
        # Fill index 0 along `axis` from indices 1 and 2 (linear), handling
        # the longitude wrap by extrapolating the wrapped difference.
        a = np.swapaxes(a, 0, axis)
        step = (a[1] - a[2] + 180.0) % 360.0 - 180.0
        a[0] = a[1] + step
        return np.swapaxes(a, 0, axis)

    for axis in (0, 1):
        lat_d = _extrapolate(lat_d, axis)
        lon_d = _extrapolate(lon_d, axis)
    lon_d = (lon_d + 180.0) % 360.0 - 180.0
    return lat_d, lon_d
