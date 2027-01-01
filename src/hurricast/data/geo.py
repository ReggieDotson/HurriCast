"""Geodesic math and Natural Earth 10m coastline/country geometry utilities."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
import shapefile
from shapely.geometry import LineString, MultiLineString, Point, Polygon, shape
from shapely.ops import unary_union
from shapely.prepared import prep
from shapely.strtree import STRtree

EARTH_RADIUS_KM = 6371.0088
NM_TO_KM = 1.852


def haversine_km(
    lat1: float | np.ndarray,
    lon1: float | np.ndarray,
    lat2: float | np.ndarray,
    lon2: float | np.ndarray,
) -> float | np.ndarray:
    """Great-circle distance in kilometers."""
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def initial_bearing_rad(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial forward azimuth (radians clockwise from true north)."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlam = math.radians(lon2 - lon1)
    y = math.sin(dlam) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
    return math.atan2(y, x)


def along_cross_track_km(
    origin_lat: float,
    origin_lon: float,
    obs_lat: float,
    obs_lon: float,
    fcst_lat: float,
    fcst_lon: float,
) -> tuple[float, float]:
    """Decompose forecast error (fcst - obs) into along-track and cross-track km.

    Motion axis is defined by the verifying vector from origin (t0) to obs (t0 + tau).
    Positive along-track = forecast is fast (ahead of obs).
    Positive cross-track = forecast is to the right of the verifying track.
    """
    err_km = float(haversine_km(obs_lat, obs_lon, fcst_lat, fcst_lon))
    if err_km < 1e-6:
        return 0.0, 0.0
    motion_km = float(haversine_km(origin_lat, origin_lon, obs_lat, obs_lon))
    if motion_km < 1e-3:
        return float("nan"), float("nan")
    track_bearing = initial_bearing_rad(origin_lat, origin_lon, obs_lat, obs_lon)
    err_bearing = initial_bearing_rad(obs_lat, obs_lon, fcst_lat, fcst_lon)
    delta = err_bearing - track_bearing
    along = err_km * math.cos(delta)
    cross = err_km * math.sin(delta)
    return along, cross


def geodesic_circle_polygon(lat: float, lon: float, radius_km: float, n_pts: int = 48) -> Polygon:
    """Approximate a geodesic circle of radius_km centered at (lat, lon) in lon/lat degrees."""
    ang_rad = radius_km / EARTH_RADIUS_KM
    lat_r = math.radians(lat)
    lon_r = math.radians(lon)
    coords = []
    for i in range(n_pts):
        brg = 2.0 * math.pi * i / n_pts
        lat2 = math.asin(
            math.sin(lat_r) * math.cos(ang_rad)
            + math.cos(lat_r) * math.sin(ang_rad) * math.cos(brg)
        )
        lon2 = lon_r + math.atan2(
            math.sin(brg) * math.sin(ang_rad) * math.cos(lat_r),
            math.cos(ang_rad) - math.sin(lat_r) * math.sin(lat2),
        )
        coords.append((math.degrees(lon2), math.degrees(lat2)))
    coords.append(coords[0])
    return Polygon(coords)


def polygon_area_km2(geom) -> float:
    """Approximate spherical surface area (km^2) of a lon/lat Polygon or MultiPolygon."""
    if geom.is_empty:
        return 0.0
    # Use local equal-area equirectangular scaling around centroid latitude
    cy = geom.centroid.y
    km_per_deg_lat = 111.132
    km_per_deg_lon = 111.320 * math.cos(math.radians(cy))
    return float(geom.area) * km_per_deg_lat * km_per_deg_lon


def linestring_length_km(geom) -> float:
    """Approximate great-circle length (km) of a lon/lat LineString or MultiLineString."""
    if geom.is_empty:
        return 0.0
    total = 0.0
    if isinstance(geom, LineString):
        parts = [geom]
    elif isinstance(geom, MultiLineString):
        parts = list(geom.geoms)
    elif hasattr(geom, "geoms"):
        parts = [g for g in geom.geoms if isinstance(g, (LineString, MultiLineString))]
        return sum(linestring_length_km(g) for g in parts)
    else:
        return 0.0
    for ls in parts:
        coords = np.asarray(ls.coords)
        if len(coords) < 2:
            continue
        dists = haversine_km(coords[:-1, 1], coords[:-1, 0], coords[1:, 1], coords[1:, 0])
        total += float(np.sum(dists))
    return total


class AtlanticCoastGeometry:
    """Natural Earth 10m land, coastline, and country lookup for the Atlantic basin."""

    # Bounding box covering the Atlantic tropical cyclone basin & surrounding land
    BASIN_BBOX = (-110.0, 0.0, 10.0, 65.0)

    def __init__(self, ne10_shp_path: str | Path):
        self.shp_path = Path(ne10_shp_path)
        sf = shapefile.Reader(str(self.shp_path))
        fields = [f[0] for f in sf.fields[1:]]

        from shapely.geometry import box

        basin_box = box(*self.BASIN_BBOX)
        self.geoms = []
        self.names = []
        basin_geoms = []
        us_geoms = []

        for sr in sf.shapeRecords():
            rec = dict(zip(fields, sr.record))
            name = rec.get("ADMIN") or rec.get("NAME") or ""
            g = shape(sr.shape.__geo_interface__)
            if not g.is_valid:
                g = g.buffer(0)
            self.geoms.append(g)
            self.names.append(name)
            if g.intersects(basin_box):
                clipped = g.intersection(basin_box)
                if not clipped.is_empty:
                    basin_geoms.append(clipped)
                    if name == "United States of America":
                        us_geoms.append(clipped)

        self.tree = STRtree(self.geoms)
        self.basin_land = unary_union(basin_geoms)
        self.basin_land_prep = prep(self.basin_land)
        self.basin_coast = self.basin_land.boundary.simplify(0.03, preserve_topology=False)
        self.us_land = unary_union(us_geoms) if us_geoms else Polygon()
        self.us_land_prep = prep(self.us_land)
        self.us_coast = self.us_land.boundary.simplify(0.03, preserve_topology=False)
        self._basin_coast_parts = list(self.basin_coast.geoms) if hasattr(self.basin_coast, "geoms") else [self.basin_coast]
        self._us_coast_parts = list(self.us_coast.geoms) if hasattr(self.us_coast, "geoms") else [self.us_coast]
        self._basin_coast_tree = STRtree(self._basin_coast_parts)
        self._us_coast_tree = STRtree(self._us_coast_parts)

    def distance_to_coast_deg(self, geom, us_only: bool = False) -> float:
        tree = self._us_coast_tree if us_only else self._basin_coast_tree
        parts = self._us_coast_parts if us_only else self._basin_coast_parts
        idx = int(tree.nearest(geom))
        return float(geom.distance(parts[idx]))

    def nearest_country(self, lat: float, lon: float) -> str:
        pt = Point(lon, lat)
        idxs = self.tree.query(pt.buffer(0.5))
        best_name = ""
        best_d = 1e9
        for i in idxs:
            idx = int(i)
            d = self.geoms[idx].distance(pt)
            if d < best_d:
                best_d = d
                best_name = self.names[idx]
        if not best_name:
            for idx, g in enumerate(self.geoms):
                d = g.distance(pt)
                if d < best_d:
                    best_d = d
                    best_name = self.names[idx]
        return best_name

    def is_land(self, lat: float, lon: float) -> bool:
        pt = Point(lon, lat)
        return bool(self.basin_land_prep.contains(pt) or self.basin_land_prep.covers(pt))

    def is_us_land(self, lat: float, lon: float) -> bool:
        pt = Point(lon, lat)
        return bool(self.us_land_prep.contains(pt) or self.us_land_prep.covers(pt))

    def track_crosses_land(self, points_latlon: Iterable[tuple[float, float]], us_only: bool = False) -> bool:
        """Return True if an ordered forecast track polyline crosses from ocean onto land (or enters land)."""
        pts = [(lon, lat) for lat, lon in points_latlon if not (math.isnan(lat) or math.isnan(lon))]
        if len(pts) < 2:
            return False
        ls = LineString(pts)
        target_prep = self.us_land_prep if us_only else self.basin_land_prep
        return bool(target_prep.intersects(ls))

    def corridor_coast_span_km(self, cone_geom, us_only: bool = False) -> float:
        """Length (km) of coastline intersected by a forecast cone/corridor polygon (STRtree-indexed)."""
        if cone_geom.is_empty:
            return 0.0
        tree = self._us_coast_tree if us_only else self._basin_coast_tree
        parts = self._us_coast_parts if us_only else self._basin_coast_parts
        idxs = tree.query(cone_geom, predicate="intersects")
        total = 0.0
        for i in idxs:
            inter = parts[int(i)].intersection(cone_geom)
            if not inter.is_empty:
                total += linestring_length_km(inter)
        return total
