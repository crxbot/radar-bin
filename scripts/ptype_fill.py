"""Fuellt HymecNG-Pixel mit Klasse 0 (kein Niederschlag), wo HX Niederschlag sieht, mit der Art aus niederschlagsart.nc.
undetect (-2) und nodata (-1) werden NICHT gefuellt und bleiben unveraendert (-> Ausgabe 255).

Regel: HymecNG-Klasse in FILL_SOURCE_CODES (nur 0)  UND  HX-Rate >= min_rate  ->  Art aus der nc.
Die Art wird als HymecNG-Basiscode gesetzt (3 Regen, 7 Schnee, 6 Schneeregen, 4/5 gefr. Regen),
refine_with_hybrid_strategy() macht danach wie gewohnt die Intensitaet (30-33, 71-73, 61/62).

Die Art wird in Stufen bestimmt (die erste, die ein Ergebnis liefert, gewinnt):
  1. prob_*-Felder der nc (Regen/Schnee/gefr. Regen; Regen+Schnee -> Schneeregen)
  2. ptype_dominant der nc (dort, wo prob_* NaN ist)
  3. Feuchtkugeltemperatur tw_sfc (dort, wo ICON keine Niederschlagsschicht rechnet)
  4. naechster Nachbar mit bekannter Art (dort, wo die nc gar keine Werte hat)
So wird jedes Pixel gefuellt, in dem HX Niederschlag sieht.

Zeitliche Gewichtung (ICON-D2-RUC, stuendlicher Lauf, neuer Lauf ab ca. :35):
  Die nc enthaelt mehrere Vorhersagestunden eines Laufs. Fuer die Radarzeit ts werden die beiden
  umgebenden Stunden gesucht (z.B. Lauf 11:00, ts 11:35 -> PT000 und PT001, time_weight 0.5833).
  prob_* und tw_sfc werden linear gemischt:  (1-w) * Stunde_a + w * Stunde_b
  ptype_dominant (Kategorie) kommt vom naechstliegenden Schritt (ww_lead_hour: w < 0.5 -> a, sonst b).
"""
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xarray as xr
from pyproj import Transformer

try:
    from scipy.ndimage import distance_transform_edt
except ImportError:                      # Stufe 4 faellt dann weg
    distance_transform_edt = None

# --------------------------------------------------------------------------- #
# Konfiguration
# --------------------------------------------------------------------------- #
NC_PATH = Path("niederschlagsart.nc")
NC_MAX_DT_MIN = 90                # max. Abstand zum naechsten nc-Zeitschritt, wenn ts ausserhalb der nc-Zeiten liegt
ICON_MODEL = "ICON-D2-RUC"
ICON_SOURCE = "https://opendata.dwd.de/weather/nwp/v1/m/icon-d2-ruc/p"

# Nur 0 = HymecNG "kein Niederschlag", aber HX sieht welchen.
# -2 (undetect, 254) und -1 (nodata, 255) werden bewusst nicht gefuellt.
FILL_SOURCE_CODES = (0,)

# Mischung Regen/Schnee -> Schneeregen (Code 6), wenn beide Wahrscheinlichkeiten nah beieinander liegen
MIX_MIN_PROB = 20.0               # beide mindestens so hoch (%)
MIX_RATIO = 0.5                   # kleinere >= 50 % der groesseren

# Gleichstand mit gefrierendem Regen (Abstand in Prozentpunkten) -> gefrierender Regen (Glaettegefahr)
FZRA_TIE_TOL = 0.5

# Stufe 3: Art aus der Feuchtkugeltemperatur (2 m, Grad C). ANNAHME, bitte bei Bedarf anpassen.
TW_SNOW_MAX = 0.5                 # tw <= 0,5 -> Schnee
TW_RAIN_MIN = 1.5                 # tw >= 1,5 -> Regen, dazwischen Schneeregen

# Ausgabe-Basiscodes
CODE_RAIN, CODE_SNOW, CODE_SLEET = 3, 7, 6
CODE_FZRA_LIGHT, CODE_FZRA_STRONG = 4, 5
FZRA_STRONG_MMH = 1.0             # ANNAHME: 5 = staerkerer gefrierender Regen. Bitte an deine Code-Bedeutung anpassen.

DIAGNOSE = True                   # Kurzstatistik zu Klassen/HX bei jedem Lauf ausgeben

KIND_RA, KIND_SN, KIND_FZRA, KIND_SLEET, KIND_NONE = 0, 1, 2, 3, -1


# --------------------------------------------------------------------------- #
def _grid_indices(ds, grid):
    """Fraktionale nc-Indizes (lat, lon) fuer jede Pixelmitte des nativen HymecNG-Rasters."""
    w, h = grid["xsize"], grid["ysize"]
    fwd = Transformer.from_crs("EPSG:4326", grid["projdef"], always_xy=True)
    inv = Transformer.from_crs(grid["projdef"], "EPSG:4326", always_xy=True)
    ll_x, ll_y = fwd.transform(grid["ll_lon"], grid["ll_lat"])

    xs = ll_x + (np.arange(w) + 0.5) * grid["xscale"]
    ys = ll_y + (h - np.arange(h) - 0.5) * grid["yscale"]            # Zeile 0 = Norden
    xx, yy = np.meshgrid(xs, ys)
    lon, lat = inv.transform(xx, yy)

    lat_ax, lon_ax = ds["lat"].values.astype(np.float64), ds["lon"].values.astype(np.float64)
    li = np.interp(lat, lat_ax, np.arange(lat_ax.size))
    lj = np.interp(lon, lon_ax, np.arange(lon_ax.size))
    outside = (lat < lat_ax.min()) | (lat > lat_ax.max()) | (lon < lon_ax.min()) | (lon > lon_ax.max())
    return li, lj, outside, lat_ax.size, lon_ax.size


def _sample_probs(ds, tidx, idx):
    """Wahrscheinlichkeiten der nc bilinear auf das native Raster."""
    li, lj, outside, nlat, nlon = idx
    i0 = np.clip(np.floor(li).astype(int), 0, nlat - 2)
    j0 = np.clip(np.floor(lj).astype(int), 0, nlon - 2)
    fi, fj = li - i0, lj - j0

    out = {}
    for name in ("prob_rain", "prob_snow", "prob_fzra", "prob_pl"):
        a = ds[name].isel(time=tidx).values.astype(np.float32)
        v = ((1 - fi) * (1 - fj) * a[i0, j0] + (1 - fi) * fj * a[i0, j0 + 1]
             + fi * (1 - fj) * a[i0 + 1, j0] + fi * fj * a[i0 + 1, j0 + 1])
        v[outside] = np.nan
        out[name] = v
    return out


def _sample_nearest(ds, name, tidx, idx):
    """Feld der nc per naechstem Nachbarn auf das native Raster (fuer Kategorien)."""
    li, lj, outside, nlat, nlon = idx
    i = np.clip(np.rint(li).astype(int), 0, nlat - 1)
    j = np.clip(np.rint(lj).astype(int), 0, nlon - 1)
    v = ds[name].isel(time=tidx).values.astype(np.float32)[i, j]
    v[outside] = np.nan
    return v


def _blend(a, b, w):
    """Linear (1-w)*a + w*b. Ist ein Schritt NaN (keine Niederschlagsschicht), gilt der andere."""
    if w <= 0:
        return a
    if w >= 1:
        return b
    out = ((1.0 - w) * a + w * b).astype(np.float32)
    out = np.where(np.isnan(a), b, out)
    out = np.where(np.isnan(b), a, out)
    return out.astype(np.float32)


def _sample_probs_t(ds, tidx, w, idx):
    """prob_* zeitlich gewichtet: tidx = (i0, i1), w = Gewicht von i1."""
    p0 = _sample_probs(ds, tidx[0], idx)
    if w <= 0 or tidx[1] == tidx[0]:
        return p0
    p1 = _sample_probs(ds, tidx[1], idx)
    return {k: _blend(p0[k], p1[k], w) for k in p0}


def _sample_nearest_t(ds, name, tidx, w, idx):
    """Kontinuierliches Feld (z.B. tw_sfc) zeitlich gewichtet."""
    a = _sample_nearest(ds, name, tidx[0], idx)
    if w <= 0 or tidx[1] == tidx[0]:
        return a
    return _blend(a, _sample_nearest(ds, name, tidx[1], idx), w)


def _time_bracket(times, t):
    """Die beiden nc-Zeitschritte um t. Rueckgabe (i0, i1, w); w = Gewicht von i1 (0..1).
    Ausserhalb der nc-Zeiten: naechster Schritt (i0 == i1, w = 0), sofern <= NC_MAX_DT_MIN entfernt."""
    n = times.size
    if n == 1 or t <= times[0] or t >= times[-1]:
        i = 0 if (n == 1 or t <= times[0]) else n - 1
        dt_min = abs((times[i] - t) / np.timedelta64(1, "m"))
        if dt_min > NC_MAX_DT_MIN:
            raise ValueError(f"nc-Zeit {times[i]} liegt {dt_min:.0f} min von {t} entfernt")
        return i, i, 0.0
    i1 = int(np.searchsorted(times, t, side="right"))     # erster Schritt > t
    i0 = i1 - 1
    w = float((t - times[i0]) / (times[i1] - times[i0]))
    return i0, i1, w


def _nc_run(ds):
    """Modelllauf der nc (UTC) aus Attribut 'run' bzw. 'source', sonst None."""
    r = ds.attrs.get("run")
    if r is None:
        m = re.search(r"Lauf (\S+)", str(ds.attrs.get("source", "")))
        r = m.group(1) if m else None
    if r is None:
        return None
    return datetime.fromisoformat(str(r)).replace(tzinfo=timezone.utc)


def _phase_info(ds, times, i0, i1, w, ww, ts):
    """phase_correction-Dict fuer die Client-Metadaten."""
    run = _nc_run(ds)

    def lead(i):
        if run is None:
            return None
        run64 = np.datetime64(run.replace(tzinfo=None), "ns")
        return int(round((times[i] - run64) / np.timedelta64(1, "h")))

    used = [i0] if (i1 == i0 or w <= 0) else [i0, i1]
    return {
        "model": ICON_MODEL,
        "source": ICON_SOURCE,
        "run": run.isoformat() if run else None,
        "lead_hours": [lead(i) for i in used],
        "ww_lead_hour": lead(ww),
        "time_weight": round(w, 4),
        "valid_time": ts.isoformat(),
    }


def classify_kinds(p):
    """Stufe 1: Dominanten Typ aus RA, SN, FZRA (ohne Eiskoerner). RA und SN nah beieinander -> Schneeregen."""
    ra, sn, fz = p["prob_rain"], p["prob_snow"], p["prob_fzra"]          # prob_pl wird ignoriert
    stack = np.stack([ra, sn, fz])
    invalid = np.isnan(stack).any(axis=0)
    dom = np.nan_to_num(stack, nan=-1).argmax(axis=0)                # 0 RA, 1 SN, 2 FZRA
    dom[(fz > 0) & (fz >= stack.max(axis=0) - FZRA_TIE_TOL)] = 2       # Gleichstand -> FZRA

    mx, mn = np.maximum(ra, sn), np.minimum(ra, sn)
    mix = (dom <= 1) & (mn >= MIX_MIN_PROB) & (mn >= MIX_RATIO * mx)

    kind = np.full(dom.shape, KIND_NONE, dtype=np.int8)
    kind[dom == 0] = KIND_RA
    kind[dom == 1] = KIND_SN
    kind[dom == 2] = KIND_FZRA
    kind[mix] = KIND_SLEET
    kind[invalid | ~(stack.max(axis=0) > 0)] = KIND_NONE             # nur PL moeglich -> spaetere Stufe
    return kind


def kind_from_ptype(ptype):
    """Stufe 2: ptype_dominant (0 RA, 1 SN, 2 FZRA, -1 keine Schicht, NaN) -> kind. 3 (PL) wird ignoriert."""
    kind = np.full(ptype.shape, KIND_NONE, dtype=np.int8)
    ok = np.isfinite(ptype) & (ptype >= 0) & (ptype < 2.5)
    kind[ok] = np.rint(ptype[ok]).astype(np.int8)
    return kind


def kind_from_tw(tw):
    """Stufe 3: Art aus der Feuchtkugeltemperatur."""
    kind = np.full(tw.shape, KIND_NONE, dtype=np.int8)
    ok = np.isfinite(tw)
    kind[ok & (tw <= TW_SNOW_MAX)] = KIND_SN
    kind[ok & (tw > TW_SNOW_MAX) & (tw < TW_RAIN_MIN)] = KIND_SLEET
    kind[ok & (tw >= TW_RAIN_MIN)] = KIND_RA
    return kind


def kind_from_nearest(kind):
    """Stufe 4: Pixel ohne Art bekommen die Art des naechsten Pixels mit bekannter Art."""
    if distance_transform_edt is None or not (kind >= 0).any():
        return kind
    _, (ri, ci) = distance_transform_edt(kind < 0, return_indices=True)
    return kind[ri, ci]


def _diagnose(class_arr, rate, min_rate):
    """Zeigt, warum (nicht) Pixel gefuellt werden: Klassenverteilung und HX-Abdeckung."""
    def top(vals, n=12):
        u, c = np.unique(vals, return_counts=True)
        order = np.argsort(-c)[:n]
        return ", ".join(f"{int(u[i])}: {int(c[i])}" for i in order)

    fin = np.isfinite(rate)
    prec = fin & (rate >= min_rate)
    print("[Diagnose] Klassen (Code: Pixel):", top(class_arr))
    print(f"[Diagnose] HX: {int(fin.sum())} Pixel mit Wert, {int(prec.sum())} mit Rate >= {min_rate} mm/h, "
          f"{int((~fin).sum())} ohne Wert (NaN)")
    if prec.any():
        print("[Diagnose] Klassen dort, wo HX Niederschlag sieht:", top(class_arr[prec]))
    for code in FILL_SOURCE_CODES:
        m = class_arr == code
        print(f"[Diagnose] Code {code}: {int(m.sum())} Pixel, davon HX-Wert vorhanden {int((m & fin).sum())}, "
              f"HX >= Schwelle {int((m & prec).sum())}, HX NaN {int((m & ~fin).sum())}")
        r = np.where(fin, rate, np.nan)
        print(f"[Diagnose]   Code {code} nach HX-Rate: genau 0 mm/h {int((m & (r == 0)).sum())}, "
              f"0 < Rate < {min_rate} (unter Schwelle, evtl. durch 4x4-Mittel verduennt) "
              f"{int((m & (r > 0) & (r < min_rate)).sum())}, >= Schwelle {int((m & (r >= min_rate)).sum())}")


def fill_unclassified_from_nc(class_arr, rate, ts, grid, min_rate=0.019, nc_path=NC_PATH):
    """class_arr: int32-Klassen (nativ). rate: HX mm/h (nativ) oder None. ts: aware datetime (UTC).
    Rueckgabe (class_arr, info): class_arr ist ein neues Array (bei Problemen unveraendert),
    info das phase_correction-Dict (Lauf, lead_hours, time_weight, ...) oder None, wenn die nc nicht nutzbar war."""
    if rate is None:
        print("Warnung: HX nicht verfuegbar - Fuellung uebersprungen (Niederschlag unbekannt).", file=sys.stderr)
        return class_arr, None
    has_precip = ~np.isnan(rate) & (rate >= min_rate)
    if DIAGNOSE:
        _diagnose(class_arr, rate, min_rate)
    src = np.isin(class_arr, FILL_SOURCE_CODES) & has_precip

    try:
        ds = xr.open_dataset(nc_path)
        t = np.datetime64(ts.replace(tzinfo=None), "ns")
        times = ds["time"].values.astype("datetime64[ns]")
        i0, i1, w = _time_bracket(times, t)
        ww = i1 if w >= 0.5 else i0                       # Kategorie: naechstliegender Schritt
        info = _phase_info(ds, times, i0, i1, w, ww, ts)
        print(f"[nc] Lauf {info['run']}, lead_hours {info['lead_hours']}, "
              f"ww_lead_hour {info['ww_lead_hour']}, time_weight {info['time_weight']}")

        if not src.any():
            ds.close()
            print("Fuellung: keine betroffenen Pixel.")
            return class_arr, info

        idx = _grid_indices(ds, grid)
        kind = classify_kinds(_sample_probs_t(ds, (i0, i1), w, idx))              # Stufe 1
        n1 = int((src & (kind >= 0)).sum())

        if "ptype_dominant" in ds:                                                # Stufe 2
            k2 = kind_from_ptype(_sample_nearest(ds, "ptype_dominant", ww, idx))
            m = (kind < 0) & (k2 >= 0)
            kind[m] = k2[m]
        n2 = int((src & (kind >= 0)).sum()) - n1

        if "tw_sfc" in ds:                                                        # Stufe 3
            k3 = kind_from_tw(_sample_nearest_t(ds, "tw_sfc", (i0, i1), w, idx))
            m = (kind < 0) & (k3 >= 0)
            kind[m] = k3[m]
        n3 = int((src & (kind >= 0)).sum()) - n1 - n2

        kind = kind_from_nearest(kind)                                            # Stufe 4
        n4 = int((src & (kind >= 0)).sum()) - n1 - n2 - n3
        ds.close()
    except (OSError, ValueError, KeyError) as e:
        print(f"Warnung: {nc_path} nicht nutzbar ({e}) - Fuellung uebersprungen.", file=sys.stderr)
        return class_arr, None

    out = class_arr.copy()
    out[src & (kind == KIND_RA)] = CODE_RAIN
    out[src & (kind == KIND_SN)] = CODE_SNOW
    out[src & (kind == KIND_SLEET)] = CODE_SLEET
    fz = src & (kind == KIND_FZRA)
    out[fz & (rate < FZRA_STRONG_MMH)] = CODE_FZRA_LIGHT
    out[fz & (rate >= FZRA_STRONG_MMH)] = CODE_FZRA_STRONG

    n_src = int(src.sum())
    filled = int((out != class_arr).sum())
    print(f"Fuellung: {n_src} Pixel mit Niederschlag, {filled} klassifiziert "
          f"(RA {int((src & (kind == 0)).sum())}, SN {int((src & (kind == 1)).sum())}, "
          f"FZRA {int(fz.sum())}, Schneeregen {int((src & (kind == 3)).sum())}), "
          f"nc-Zeit {times[i0]}..{times[i1]} (w={w:.4f}).")
    print(f"Fuellung nach Stufe: prob {n1}, ptype_dominant {n2}, tw_sfc {n3}, Nachbar {n4}, "
          f"ungefuellt {n_src - filled}")
    return out, info


# --------------------------------------------------------------------------- #
# Nebel aus fog.nc
# --------------------------------------------------------------------------- #
FOG_PATH = Path("fog.nc")
CODE_FOG = 45
FOG_MIN_PROB = 50.0               # ab diesem Wert wird Nebel eingetragen


def apply_fog(out_codes, class_arr, rate, ts, grid, min_rate=0.019, fog_path=FOG_PATH):
    """Traegt Code 45 ins native 1-km-Raster ein (naechster Nachbar, naechster Zeitschritt).
    Nur im Radarbereich ohne Niederschlag: HymecNG-Klasse 0 oder undetect (-2) und HX nicht >= min_rate.
    out_codes (uint8) wird direkt geaendert. Rueckgabe: Anzahl Nebelpixel."""
    try:
        with xr.open_dataset(fog_path) as ds:
            t = np.datetime64(ts.replace(tzinfo=None), "ns")
            i0, i1, w = _time_bracket(ds["time"].values.astype("datetime64[ns]"), t)
            fog = _sample_nearest_t(ds, "fog_prob", (i0, i1), w, _grid_indices(ds, grid))
    except (OSError, ValueError, KeyError) as e:
        print(f"Warnung: {fog_path} nicht nutzbar ({e}) - kein Nebel.", file=sys.stderr)
        return 0

    m = (fog >= FOG_MIN_PROB) & np.isin(class_arr, (0, -2))
    if rate is not None:
        m &= ~(rate >= min_rate)          # NaN zaehlt als "kein Niederschlag"
    out_codes[m] = CODE_FOG
    return int(m.sum())
