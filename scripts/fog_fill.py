"""Traegt Nebel als Code 45 in das HymecNG-Raster ein (nur in trockene Pixel).

Quelle: niederschlagsart.nc
  - "fog" (fog_time, lat, lon; > 0 = Nebel): ICON + Satellit aus nebel.py, sonst
  - "ww"  (time, lat, lon; 45 / 48 = Nebel, beides wird als 45 ausgegeben)
Fehlt beides, laeuft die Pipeline ohne Nebel weiter.
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

from ptype_fill import _grid_indices, _sample_nearest, _time_bracket

FOG_PATHS = (Path("niederschlagsart.nc"),)
FOG_CODE = 45
DRY_CLASSES = (0, -2)     # 0 = kein Niederschlag, -2 = undetect; nodata (-1) bleibt 255


def add_fog(class_arr, rate, ts, grid, min_rate=0.019, paths=FOG_PATHS):
    """Rueckgabe (class_arr, info). info ist None, wenn keine Nebeldaten nutzbar waren."""
    t = np.datetime64(ts.replace(tzinfo=None), "ns")
    for path in map(Path, paths):
        if not path.exists():
            continue
        for var in ("fog", "ww"):       # ist "fog" zu alt, gilt "ww"
            try:
                with xr.open_dataset(path) as ds:
                    if var not in ds:
                        continue
                    data = ds[[var]]
                    if "fog_time" in data.dims:
                        data = data.rename(fog_time="time")
                    times = data["time"].values.astype("datetime64[ns]")
                    i0, i1, w = _time_bracket(times, t)
                    i = i1 if w >= 0.5 else i0
                    values = _sample_nearest(data, var, i, _grid_indices(data, grid))
            except (OSError, ValueError, KeyError) as e:
                print(f"Warnung: {var} aus {path} nicht nutzbar ({e}).", file=sys.stderr)
                continue

            fog = values > 0 if var == "fog" else np.isin(values, (45, 48))
            mask = fog & np.isin(class_arr, DRY_CLASSES)
            if rate is not None:
                mask &= ~(rate >= min_rate)      # NaN zaehlt nicht als Niederschlag
            out = class_arr.copy()
            out[mask] = FOG_CODE
            print(f"Nebel: {int(mask.sum())} Pixel als {FOG_CODE} eingetragen ({path}, {var}).")
            return out, {"source": str(path), "variable": var,
                         "valid_time": str(times[i]), "pixels": int(mask.sum())}

    print("Warnung: keine Nebeldaten gefunden (Variable 'fog' oder 'ww').", file=sys.stderr)
    return class_arr, None