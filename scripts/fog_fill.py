"""Traegt Nebel als Code 45 in das HymecNG-Raster ein (nur in trockene Pixel).

  1. ICON-D2-RUC: "ww" 45/48 aus niederschlagsart.nc
  2. msg_fes:clm    -> Nebel streichen, wo klar (ausser rgb_fog zeigt Nebel)
  3. mtg_fd:rgb_fog -> nur nachts: klare Pixel streichen, Nebel nahe ICON-Nebel ergaenzen
"""
import datetime as dt
import io
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import requests
import xarray as xr
from PIL import Image
from scipy.ndimage import binary_dilation, median_filter

from ptype_fill import _grid_indices, _sample_nearest, _time_bracket

NC_PATH = Path("niederschlagsart.nc")
WMS = "https://view.eumetsat.int/geoserver/wms"
FOG_CODE = 45
DRY_CLASSES = (0, -2)        # 0 = kein Niederschlag, -2 = undetect; nodata (-1) bleibt 255
NIGHT_SUN_DEG = -6.0
DELAYS_MIN = (5, 15, 25, 35)
# Schwellen fuer das Nebelbild (selbst gewaehlt, anpassbar)
FOG_BTD_MIN_K = 2.0          # ab hier Wassertropfen
CLEAR_BTD_MAX_K = 1.5        # darunter (und warm, keine duenne Eiswolke) = klar
SPLIT_MIN_K = -2.0
TOP_MIN_K = 263.0
ADD_RADIUS_PX = 10           # nur so nah am ICON-Nebel ergaenzen (0,02 Grad: ca. 15-20 km)


def sun_elevation(t, lat=51.0, lon=10.0):
    day = t.timetuple().tm_yday
    decl = np.radians(-23.44) * np.cos(2 * np.pi * (day + 10) / 365)
    hour = np.radians((t.hour + t.minute / 60 + lon / 15 - 12) * 15)
    la = np.radians(lat)
    return float(np.degrees(np.arcsin(np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(hour))))


def fetch(layer, ts, step_min, lat, lon):
    """Neuestes Bild auf dem nc-Gitter (Zeile 0 = Sueden). Rueckgabe (rgb, Bildzeit)."""
    dy, dx = lat[1] - lat[0], lon[1] - lon[0]
    error = None
    for delay in DELAYS_MIN:
        t = ts - dt.timedelta(minutes=delay)
        t = t.replace(minute=t.minute // step_min * step_min, second=0, microsecond=0)
        try:
            r = requests.get(WMS, timeout=20, params={
                "service": "WMS", "version": "1.3.0", "request": "GetMap", "layers": layer, "styles": "",
                "crs": "CRS:84", "format": "image/png", "time": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "bbox": f"{lon[0] - dx / 2},{lat[0] - dy / 2},{lon[-1] + dx / 2},{lat[-1] + dy / 2}",
                "width": lon.size, "height": lat.size})
            r.raise_for_status()
            if not r.headers.get("content-type", "").startswith("image/"):
                raise RuntimeError(r.text[:200])
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
            return np.asarray(img, np.int16)[::-1], t
        except (requests.RequestException, RuntimeError, OSError) as e:
            error = e
    raise RuntimeError(f"{layer}: {error}")


def is_clear(rgb):
    """clm: gruen = klar ueber Land, blau = klar ueber Wasser."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return ((g - r > 60) & (g - b > 60)) | ((b - r > 60) & (b - g > 60))


def classify_night_rgb(rgb):
    """Rueckgabe (nebel, klar) aus dem Nachtbild."""
    m = median_filter(rgb, size=(5, 5, 1)).astype(np.float32) / 255.0
    d_split = -4.0 + m[..., 0] * 6.0         # BT12.3 - BT10.5 in K
    d_fog = m[..., 1] * 10.0                 # BT10.5 - BT3.8 (0..10 aus Bildfarben abgeleitet)
    bt105 = 243.0 + m[..., 2] * 50.0
    solid = (d_split >= SPLIT_MIN_K) & (bt105 >= TOP_MIN_K)
    return solid & (d_fog >= FOG_BTD_MIN_K), solid & (d_fog < CLEAR_BTD_MAX_K)


def apply_satellite(icon, ts, lat, lon):
    sun = sun_elevation(ts)
    night = sun < NIGHT_SUN_DEG
    sources = ["ICON-D2-RUC WW 45/48"]
    stats = {"sun_elevation_deg": round(sun, 1), "night_fog_rgb_active": False}
    empty = np.zeros(icon.shape, bool)
    clear, rgb_fog, rgb_clear = empty, empty, empty

    try:
        rgb, t = fetch("msg_fes:clm", ts, 15, lat, lon)
        clear = is_clear(rgb)
        local = t.astimezone(ZoneInfo("Europe/Berlin")).strftime("%Y-%m-%d-%H%M")
        stats["cloud_check"] = {"id": local, "timestamp": t.isoformat(),
                                "age_min": round((ts - t).total_seconds() / 60, 1)}
        sources.append(f"Satellit-Wolken ({local})")
    except RuntimeError as e:
        print(f"Warnung: Wolkenmaske fehlt ({e})", file=sys.stderr)

    if night:
        try:
            rgb, t = fetch("mtg_fd:rgb_fog", ts, 10, lat, lon)
            rgb_fog, rgb_clear = classify_night_rgb(rgb)
            stats["night_fog_rgb_active"] = True
            stats["mtg_fog_rgb"] = {"layer": "mtg_fd:rgb_fog", "slot_utc": t.isoformat()}
            sources.append("MTG rgb_fog (Nacht)")
        except RuntimeError as e:
            print(f"Warnung: rgb_fog fehlt ({e})", file=sys.stderr)

    cut_cloud = icon & clear & ~rgb_fog
    fog = icon & ~cut_cloud
    cut_rgb = fog & rgb_clear
    fog = fog & ~cut_rgb
    add = rgb_fog & ~fog & binary_dilation(icon, iterations=ADD_RADIUS_PX)
    fog = fog | add

    stats.update(icon_fog_pixels=int(icon.sum()),
                 removed_cloud_clear_pixels=int(cut_cloud.sum()),
                 removed_rgb_clear_pixels=int(cut_rgb.sum()),
                 added_rgb_fog_pixels=int(add.sum()),
                 final_fog_pixels=int(fog.sum()))
    meta = {"fog_source": " + ".join(sources),
            "fog_analysis": {"sources": sources, **stats}}
    return fog, meta


def add_fog(class_arr, rate, ts, grid, min_rate=0.019, nc_path=NC_PATH):
    """ts muss UTC mit Zeitzone sein. Rueckgabe (class_arr, meta); meta None ohne nc."""
    try:
        with xr.open_dataset(nc_path) as ds:
            t = np.datetime64(ts.replace(tzinfo=None), "ns")
            times = ds["time"].values.astype("datetime64[ns]")
            i0, i1, w = _time_bracket(times, t)
            i = i1 if w >= 0.5 else i0
            lat, lon = ds["lat"].values.astype(float), ds["lon"].values.astype(float)
            icon = np.isin(ds["ww"].values[i], (45, 48))
    except (OSError, ValueError, KeyError) as e:
        print(f"Warnung: kein Nebel, {nc_path} nicht nutzbar ({e}).", file=sys.stderr)
        return class_arr, None

    fog, meta = apply_satellite(icon, ts, lat, lon)
    data = xr.Dataset({"fog": (("time", "lat", "lon"), fog[None].astype(np.uint8))},
                      coords={"time": [times[i]], "lat": lat, "lon": lon})
    values = _sample_nearest(data, "fog", 0, _grid_indices(data, grid))

    mask = (values > 0) & np.isin(class_arr, DRY_CLASSES)
    if rate is not None:
        mask &= ~(rate >= min_rate)      # NaN zaehlt nicht als Niederschlag
    out = class_arr.copy()
    out[mask] = FOG_CODE
    meta["fog_analysis"]["pixels"] = int(mask.sum())
    print(f"Nebel: {int(mask.sum())} Pixel als {FOG_CODE} eingetragen. {meta}")
    return out, meta