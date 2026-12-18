#!/usr/bin/env python3
"""EUMETNET OPERA Europa-Komposit (DBZH, ODIM-HDF5) im NATIVEN Raster (~2 km, LAEA).

Kein Warp. Ausgabe: rohe uint8-Bytes, keine Dateiendung (wie px250).
Layout: HEIGHT x WIDTH, row-major, Zeile 0 = Norden (wie im HDF5).

Pixel-Codes (identisch zu px250):
  0..253 = floor(dBZ)  (kein Echo / undetect / < 0 dBZ = 0)
  255    = keine Radardaten (nodata)

Das Raster (3800 x 4400, 1 km) ist in meta_opera.py hinterlegt; hier wird nur geprueft, dass die Datei dazu passt.
"""
import argparse
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import h5py
import numpy as np

# --------------------------------------------------------------------------- #
# Konfiguration
# --------------------------------------------------------------------------- #
SRC_DIR = Path("data/opera")
OUT_DIR = Path("output/opera")

# z.B. OPERA@20261218T1100@0@DBZH.h5
FILENAME_RE = re.compile(r"OPERA@(\d{8})T(\d{4})@0@DBZH\.h5$")

DBZ_MIN = 0.0
DBZ_STEP = 1.0
MAX_CODE = 253           # 254 reserviert (wie px250)
NODATA_CODE = 255

BERLIN = ZoneInfo("Europe/Berlin")
EXPECTED_SIZE = (3800, 4400)   # (Breite, Hoehe) - muss zu GRID in meta_opera.py passen


# --------------------------------------------------------------------------- #
# Hilfsfunktionen
# --------------------------------------------------------------------------- #
def parse_timestamp(filename: str) -> datetime:
    m = FILENAME_RE.search(filename)
    if not m:
        raise ValueError(f"Dateiname passt nicht zum Schema: {filename}")
    naive = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M")
    return naive.replace(tzinfo=timezone.utc)


def _attr_float(attrs, key, default=None):
    v = attrs.get(key)
    if v is None:
        return default
    return float(np.asarray(v).ravel()[0])


def _attr_str(attrs, key, default=""):
    v = attrs.get(key)
    if v is None:
        return default
    if isinstance(v, bytes):
        return v.decode(errors="ignore")
    if isinstance(v, np.ndarray) and v.size == 1:
        v = v.ravel()[0]
        if isinstance(v, bytes):
            return v.decode(errors="ignore")
    return str(v)


_DATA_PATH_RE = re.compile(r"(^|/)dataset\d+/data\d+/data$")


def find_dbzh_dataset(h5file: h5py.File) -> h5py.Dataset:
    """2D-Datensatz dataset*/data*/data, bevorzugt mit quantity DBZH."""
    candidates = []

    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset) and obj.ndim == 2 and _DATA_PATH_RE.search(name):
            candidates.append(obj)

    h5file.visititems(visitor)
    if not candidates:
        raise RuntimeError("Kein 2D-Datensatz (dataset*/data*/data) in der OPERA-Datei gefunden.")

    for ds in candidates:
        what = ds.parent.get("what")
        if what is not None and "DBZH" in _attr_str(what.attrs, "quantity").upper():
            return ds

    candidates.sort(key=lambda d: d.name)
    print(f"Warnung: keine Quantity DBZH gefunden - nehme Fallback-Dataset {candidates[0].name}. Bitte pruefen!",
          file=sys.stderr)
    return candidates[0]


def find_where_group(h5file: h5py.File):
    required = ("projdef", "xsize", "ysize", "xscale", "yscale", "LL_lon", "LL_lat")

    def complete(grp) -> bool:
        return all(k in grp.attrs for k in required)

    root_where = h5file.get("where")
    if root_where is not None and complete(root_where):
        return root_where

    found = []

    def visitor(name, obj):
        if isinstance(obj, h5py.Group) and name.split("/")[-1] == "where" and complete(obj):
            found.append(obj)

    h5file.visititems(visitor)
    return found[0] if found else None


def extract_grid_info(where: h5py.Group) -> dict:
    return {
        "projdef": _attr_str(where.attrs, "projdef").strip(),
        "xsize": int(_attr_float(where.attrs, "xsize")),
        "ysize": int(_attr_float(where.attrs, "ysize")),
        "xscale": _attr_float(where.attrs, "xscale"),
        "yscale": _attr_float(where.attrs, "yscale"),
        "ll_lon": _attr_float(where.attrs, "LL_lon"),
        "ll_lat": _attr_float(where.attrs, "LL_lat"),
    }


def load_dbz(dataset: h5py.Dataset):
    """Liest DBZH -> (dbz float32, nodata_mask, undetect_mask). dBZ = raw * gain + offset."""
    raw = dataset[()]
    what = dataset.parent.get("what")
    attrs = what.attrs if what is not None else {}

    gain = _attr_float(attrs, "gain", 1.0)
    offset = _attr_float(attrs, "offset", 0.0)
    if not gain:
        gain = 1.0
    nodata = _attr_float(attrs, "nodata")
    undetect = _attr_float(attrs, "undetect")

    raw64 = raw.astype(np.float64)
    nodata_mask = ~np.isfinite(raw64)
    if nodata is not None:
        nodata_mask |= raw64 == nodata
    undetect_mask = np.zeros(raw64.shape, bool)
    if undetect is not None:
        undetect_mask = (raw64 == undetect) & ~nodata_mask

    dbz = (raw64 * gain + offset).astype(np.float32)
    dbz[nodata_mask | undetect_mask] = np.nan
    return dbz, nodata_mask, undetect_mask


def encode_codes(dbz, nodata_mask) -> np.ndarray:
    codes = np.zeros(dbz.shape, dtype=np.uint8)      # Standard: gemessen, kein Echo = 0
    valid = np.isfinite(dbz) & (dbz >= DBZ_MIN - 1e-3)
    k = np.floor((dbz[valid] - DBZ_MIN) / DBZ_STEP + 1e-3)
    codes[valid] = np.clip(k, 0, MAX_CODE).astype(np.uint8)
    codes[nodata_mask] = NODATA_CODE
    return codes


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", help="Pfad zur OPERA-Datei (sonst neueste in data/opera)")
    args = ap.parse_args()

    if args.file:
        src_path = Path(args.file)
    else:
        candidates = sorted(p for p in SRC_DIR.glob("OPERA@*@0@DBZH.h5") if FILENAME_RE.search(p.name))
        if not candidates:
            sys.exit(f"Keine OPERA-Datei in {SRC_DIR} gefunden.")
        src_path = candidates[-1]
    ts = parse_timestamp(src_path.name)
    print(f"Slot: {ts:%Y-%m-%d %H:%M} UTC ({src_path.name})")

    with h5py.File(src_path, "r") as f:
        ds = find_dbzh_dataset(f)
        dbz, nodata_mask, undetect_mask = load_dbz(ds)
        where = find_where_group(f)
        if where is None:
            sys.exit("Keine 'where'-Projektionsinfo in der OPERA-Datei gefunden.")
        grid = extract_grid_info(where)

    h, w = dbz.shape
    if (w, h) != (grid["xsize"], grid["ysize"]):
        sys.exit(f"Rastergroesse passt nicht: Array {w}x{h}, where {grid['xsize']}x{grid['ysize']}")
    print(f"Natives Raster: {w} x {h} px, {grid['xscale']} m / px")
    if (w, h) != EXPECTED_SIZE or grid["xscale"] != 1000.0 or grid["yscale"] != 1000.0:
        sys.exit(f"OPERA-Raster {w}x{h} @ {grid['xscale']} m weicht von {EXPECTED_SIZE} @ 1000 m ab - meta_opera.py anpassen.")

    codes = encode_codes(dbz, nodata_mask)
    n_echo = int((codes[(codes != NODATA_CODE)] > 0).sum())
    print(f"Echo-Pixel: {n_echo}, nodata: {int(nodata_mask.sum())}, undetect: {int(undetect_mask.sum())}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"opera_{ts.astimezone(BERLIN):%Y%m%d_%H%M}"
    np.ascontiguousarray(codes).tofile(out_path)
    print(f"Gespeichert: {out_path} ({w}x{h}, {codes.nbytes} Bytes)")


if __name__ == "__main__":
    main()
