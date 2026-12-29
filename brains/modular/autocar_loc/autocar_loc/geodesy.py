"""Local map (x, y) to WGS84 latitude and longitude and back. Pure Python, no ROS.

Equirectangular projection about the map origin (maps/<map>/origin.yaml): x is
east, y is north, on a sphere of EARTH_RADIUS_M. The two functions are exact
inverses up to float rounding. loc_node converts fixes with gnss_to_xy and the
simulated GNSS producer (autocar_vehicle_interface.gnss_sim) with xy_to_gnss,
so this module is the only place the projection is written down. Longitude is
not wrapped, so a map must not straddle the 180 degree meridian.
"""
from __future__ import annotations

import math

EARTH_RADIUS_M = 6_378_137.0


def gnss_to_xy(lat_deg: float, lon_deg: float, origin_lat_deg: float, origin_lon_deg: float) -> tuple[float, float]:
    x = math.radians(lon_deg - origin_lon_deg) * EARTH_RADIUS_M * math.cos(math.radians(origin_lat_deg))
    y = math.radians(lat_deg - origin_lat_deg) * EARTH_RADIUS_M
    return (x, y)


def xy_to_gnss(x_m: float, y_m: float, origin_lat_deg: float, origin_lon_deg: float) -> tuple[float, float]:
    lat_deg = origin_lat_deg + math.degrees(y_m / EARTH_RADIUS_M)
    cos_lat = math.cos(math.radians(origin_lat_deg))
    if abs(cos_lat) < 1e-12:
        raise ValueError(f"origin_lat_deg too close to pole: {origin_lat_deg}")
    lon_deg = origin_lon_deg + math.degrees(x_m / (EARTH_RADIUS_M * cos_lat))
    return (lat_deg, lon_deg)
