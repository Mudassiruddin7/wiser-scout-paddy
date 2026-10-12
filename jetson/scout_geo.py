"""Geometry and pose helpers for the SCOUT drone runtime (no pyproj on the drone): camera pixels -> lat/lon on flat
ground, and the camera pose of a frame from EXIF / DJI XMP or a telemetry CSV."""
import csv
import math
import re

import numpy as np

# ------------------------------------------------------------------ geometry (no pyproj needed on the drone)
WGS84_A, WGS84_E2 = 6378137.0, 6.69437999014e-3


def enu_to_latlon(e, n, lat0, lon0):
    """Local east/north offsets (m) -> lat/lon using WGS84 radii of curvature (mm-accurate within ~1 km)."""
    phi = math.radians(lat0)
    s2 = math.sin(phi) ** 2
    r_n = WGS84_A / math.sqrt(1 - WGS84_E2 * s2)
    r_m = WGS84_A * (1 - WGS84_E2) / (1 - WGS84_E2 * s2) ** 1.5
    return lat0 + np.degrees(np.asarray(n) / r_m), lon0 + np.degrees(np.asarray(e) / (r_n * math.cos(phi)))


def camera_rotation(yaw_deg, pitch_deg=-90.0, roll_deg=0.0):
    """Camera (x right, y down, z optical axis) -> ENU; yaw clockwise from north, pitch -90 = nadir."""
    psi = math.radians(yaw_deg)
    head = np.array([math.sin(psi), math.cos(psi), 0.0])
    right = np.array([math.cos(psi), -math.sin(psi), 0.0])
    r_nadir = np.stack([right, -head, np.array([0.0, 0.0, -1.0])], axis=1)
    t = math.radians(90.0 + pitch_deg)
    rx = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
    ro = math.radians(roll_deg)
    ry = np.array([[math.cos(ro), 0, math.sin(ro)], [0, 1, 0], [-math.sin(ro), 0, math.cos(ro)]])
    return r_nadir @ rx @ ry


def pixels_to_latlon(u, v, pose, cam):
    """Flat-ground ray casting. pose: lat, lon, alt_agl, yaw, pitch, roll; cam: fx, fy, cx, cy."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    rays = np.stack([(u - cam["cx"]) / cam["fx"], (v - cam["cy"]) / cam["fy"], np.ones_like(u)], -1)
    d = rays @ camera_rotation(pose["yaw"], pose["pitch"], pose["roll"]).T
    dz = np.minimum(d[..., 2], -1e-6)
    t = pose["alt_agl"] / -dz
    return enu_to_latlon(t * d[..., 0], t * d[..., 1], pose["lat"], pose["lon"])


# ------------------------------------------------------------------ pose from EXIF / DJI XMP / telemetry CSV
def _dms(v):
    d, m, s = (float(x) for x in v)
    return d + m / 60 + s / 3600


def read_pose(path, telemetry, defaults):
    pose = dict(defaults)
    if path.name in telemetry:
        pose.update(telemetry[path.name])
        return pose
    try:
        from PIL import Image
        with Image.open(path) as im:
            gps = im.getexif().get_ifd(0x8825)
            if gps and 2 in gps and 4 in gps:
                pose["lat"] = _dms(gps[2]) * (-1 if gps.get(1) == "S" else 1)
                pose["lon"] = _dms(gps[4]) * (-1 if gps.get(3) == "W" else 1)
        xmp = path.read_bytes()[:200_000].decode("latin-1", errors="ignore")
        for key, name in (("alt_agl", "RelativeAltitude"), ("yaw", "GimbalYawDegree"), ("pitch", "GimbalPitchDegree"),
                          ("roll", "GimbalRollDegree")):
            m = re.search(rf'drone-dji:{name}="([+-]?[\d.]+)"', xmp)
            if m:
                pose[key] = float(m.group(1))
    except Exception as e:  # keep flying: fall back to defaults
        print(f"[pose] {path.name}: {e}")
    return pose


def load_telemetry(csv_path):
    """CSV columns: file, lat, lon, alt_agl, yaw, pitch, roll (one row per image)."""
    if not csv_path:
        return {}
    out = {}
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            out[r["file"]] = {k: float(r[k]) for k in ("lat", "lon", "alt_agl", "yaw", "pitch", "roll") if r.get(k)}
    return out
