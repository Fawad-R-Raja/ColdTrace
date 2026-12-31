"""Cabinet-air traces from a published household logging study.

The deposit holds one workbook per household, but the five national teams used
different logging hardware and each wrote its own sheet layout, so the
temperature column is located per file rather than assumed. Two workbooks in the
Romanian folder are microbiology records that carry the same file-naming pattern
as the temperature logs; they are rejected here by content.

Several teams logged for a period before the logger was placed in the cabinet.
Where the depositors aggregated over an explicit row range, that range is the
in-cabinet window and is used as given. Where they did not, the leading warm
block is trimmed on temperature.
"""

from __future__ import annotations

import re
import zipfile
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# A reading warmer than this cannot be inside a working refrigerator, so a
# leading run of such readings is the logger waiting to be installed.
_ROOM_C = 15.0
# Below this the logger is in a freezer compartment, not fresh food.
_FREEZER_C = -6.0
_MIN_READINGS = 200
_MIN_SPAN_H = 48.0
# A household logger in this deposit samples between twice a minute and hourly.
# Anything outside that means the time axis was not read correctly.
_MIN_INTERVAL_H = 0.5 / 60
_MAX_INTERVAL_H = 75.0 / 60

_TEMP_HEADER = re.compile(r"temp|celsius|°c|\uff70c|temperatur", re.I)
_AGG = re.compile(
    r"(?:AVERAGE|COUNTIF|COUNTIFS|MAX|MIN|QUARTILE[._A-Z]*)\(\s*([A-Z]+)(\d+)\s*:\s*[A-Z]+(\d+)",
    re.I,
)
_CELL = re.compile(r"<c\b[^>]*/>|<c\b[^>]*>.*?</c>", re.S)
_EXCEL_EPOCH_DAYS = 25569.0  # 1899-12-30 to 1970-01-01


@dataclass
class Profile:
    """One household's cabinet-air trace."""

    name: str
    country: str
    hours: np.ndarray          # hours from the first retained reading
    air_C: np.ndarray
    column: str
    window: Optional[Tuple[int, int]]
    trimmed: int               # readings dropped ahead of the in-cabinet window

    @property
    def span_h(self) -> float:
        return float(self.hours[-1] - self.hours[0])

    @property
    def interval_h(self) -> float:
        return float(np.median(np.diff(self.hours))) if self.hours.size > 1 else float("nan")


def _sheet(path: Path) -> Tuple[Dict[Tuple[int, str], str], List[str]]:
    with zipfile.ZipFile(path) as z:
        sheets = sorted(n for n in z.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml$", n))
        if not sheets:
            return {}, []
        xml = z.read(sheets[0]).decode("utf-8", "replace")
        shared: List[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            sx = z.read("xl/sharedStrings.xml").decode("utf-8", "replace")
            shared = [re.sub(r"<[^>]+>", "", m) for m in re.findall(r"<si>(.*?)</si>", sx, re.S)]

    grid: Dict[Tuple[int, str], str] = {}
    formulas: List[str] = []
    for row in re.findall(r"<row\b[^>]*>.*?</row>", xml, re.S):
        rm = re.search(r'r="(\d+)"', row)
        if not rm:
            continue
        rn = int(rm.group(1))
        for cell in _CELL.findall(row):
            ref = re.search(r'r="([A-Z]+)(\d+)"', cell)
            if not ref:
                continue
            col = ref.group(1)
            f = re.search(r"<f>([^<]*)</f>", cell)
            if f:
                formulas.append(f.group(1))
                continue
            t = re.search(r't="([^"]+)"', cell)
            v = re.search(r"<v>([^<]*)</v>", cell)
            if v is None:
                tx = re.search(r"<t[^>]*>([^<]*)</t>", cell)
                if tx:
                    grid[(rn, col)] = tx.group(1)
                continue
            if t is not None and t.group(1) == "s":
                i = int(v.group(1))
                grid[(rn, col)] = shared[i] if i < len(shared) else ""
            else:
                grid[(rn, col)] = v.group(1)
    return grid, formulas


def _column(grid, col: str, first_row: int) -> List[Tuple[int, float]]:
    out = []
    for (rn, c), raw in grid.items():
        if c != col or rn < first_row:
            continue
        try:
            out.append((rn, float(raw)))
        except (TypeError, ValueError):
            pass
    out.sort()
    return out


def _locate(grid, formulas) -> Tuple[Optional[str], int]:
    """The temperature column and the first row of readings below it."""
    for (rn, col), raw in sorted(grid.items()):
        if isinstance(raw, str) and len(raw) < 40 and _TEMP_HEADER.search(raw):
            if len(_column(grid, col, rn + 1)) >= _MIN_READINGS:
                return col, rn + 1
    # No header names the column. The depositors' own summary formulas do.
    counts: Dict[str, int] = {}
    for f in formulas:
        for m in _AGG.finditer(f):
            col, a, b = m.group(1), int(m.group(2)), int(m.group(3))
            if b - a >= _MIN_READINGS:
                counts[col] = counts.get(col, 0) + 1
    for col in sorted(counts, key=lambda c: -counts[c]):
        vals = _column(grid, col, 1)
        if len(vals) >= _MIN_READINGS:
            return col, vals[0][0]
    return None, 0


def _marked_window(formulas, col: str) -> Optional[Tuple[int, int]]:
    spans = [
        (int(m.group(2)), int(m.group(3)))
        for f in formulas
        for m in _AGG.finditer(f)
        if m.group(1) == col and int(m.group(3)) - int(m.group(2)) >= _MIN_READINGS
    ]
    if not spans:
        return None
    return min(s[0] for s in spans), max(s[1] for s in spans)


def _times(grid, temp_col: str, rows: Sequence[int]) -> Optional[np.ndarray]:
    """Hours from the first reading, from whichever columns carry the clock."""
    wanted = set(rows)
    letters = sorted({c for (_, c) in grid}, key=lambda c: (len(c), c))
    texts: Dict[str, List[str]] = {}
    for col in letters:
        if col == temp_col:
            continue
        serial = {rn: float(v) for (rn, c), v in grid.items()
                  if c == col and rn in wanted and _is_float(v)}
        if len(serial) >= 0.9 * len(rows):
            vals = np.array([serial.get(r, np.nan) for r in rows])
            finite = vals[np.isfinite(vals)]
            if finite.size and finite.min() > _EXCEL_EPOCH_DAYS and np.all(np.diff(finite) >= 0):
                return (vals - np.nanmin(vals)) * 24.0
        cells = {rn: v for (rn, c), v in grid.items()
                 if c == col and rn in wanted and isinstance(v, str)}
        if len(cells) >= 0.9 * len(rows):
            texts[col] = [cells.get(r, "") for r in rows]

    # One column carrying date and time together.
    for col, cells in texts.items():
        got = _parse_datetimes(cells)
        if got is not None and np.all(np.diff(got) >= 0) and got[-1] > 0:
            return got

    # A date column plus a separate clock column, as the French team wrote them.
    dates = {c: _parse_dates(v) for c, v in texts.items()}
    clocks = {c: _parse_clock(v) for c, v in texts.items()}
    for dc, dv in dates.items():
        if dv is None:
            continue
        for cc, cv in clocks.items():
            if cc == dc or cv is None:
                continue
            combined = dv + cv
            if np.all(np.diff(combined) >= 0) and combined[-1] > 0:
                return combined - combined[0]
    for dc, dv in dates.items():
        if dv is not None and np.all(np.diff(dv) >= 0) and dv[-1] > 0:
            return dv
    return None


def _is_float(v) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


_DATE = re.compile(r"(\d{1,2})[./-](\d{1,2})[./-](\d{2,4})")
_CLOCK = re.compile(r"^\s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*$")


def _parse_dates(cells: Sequence[str]) -> Optional[np.ndarray]:
    """Day-first calendar dates, as every team in this deposit wrote them."""
    out = []
    for s in cells:
        m = _DATE.search(s or "")
        if not m:
            return None
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y += 2000
        if not (1 <= mo <= 12 and 1 <= d <= 31):
            return None
        try:
            out.append(datetime(y, mo, d))
        except ValueError:
            return None
    base = out[0]
    return np.array([(t - base).total_seconds() / 3600.0 for t in out], dtype=float)


def _parse_clock(cells: Sequence[str]) -> Optional[np.ndarray]:
    """Time of day, in hours, from a column holding only a clock reading."""
    out = []
    for s in cells:
        m = _CLOCK.match(s or "")
        if not m:
            return None
        hh, mi = int(m.group(1)), int(m.group(2))
        ss = int(m.group(3) or 0)
        if hh > 23 or mi > 59 or ss > 59:
            return None
        out.append(hh + mi / 60.0 + ss / 3600.0)
    return np.array(out, dtype=float)


def _parse_datetimes(cells: Sequence[str]) -> Optional[np.ndarray]:
    """A single column holding both date and time, never a date alone."""
    out = []
    with_time = 0
    for s in cells:
        m = _DATE.search(s or "")
        if not m:
            return None
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y += 2000
        tm = re.search(r"(\d{1,2}):(\d{2})(?::(\d{2}))?", (s or "")[m.end():])
        with_time += 1 if tm else 0
        hh = int(tm.group(1)) if tm else 0
        mi = int(tm.group(2)) if tm else 0
        ss = int(tm.group(3) or 0) if tm else 0
        if not (1 <= mo <= 12 and 1 <= d <= 31) or hh > 23 or mi > 59 or ss > 59:
            return None
        try:
            out.append(datetime(y, mo, d, hh, mi, ss))
        except ValueError:
            return None
    if with_time < 0.9 * len(out):
        return None
    base = out[0]
    return np.array([(t - base).total_seconds() / 3600.0 for t in out], dtype=float)


def load_profile(path: Path, country: str) -> Tuple[Optional[Profile], str]:
    grid, formulas = _sheet(Path(path))
    if not grid:
        return None, "no worksheet"
    col, first = _locate(grid, formulas)
    if col is None:
        return None, f"no temperature column with at least {_MIN_READINGS} readings"

    readings = _column(grid, col, first)
    window = _marked_window(formulas, col)
    if window is not None:
        kept = [(r, v) for r, v in readings if window[0] <= r <= window[1]]
    else:
        kept = list(readings)
    if len(kept) < _MIN_READINGS:
        return None, "fewer readings than the minimum inside the marked window"

    trimmed = 0
    if window is None:
        # Drop the leading run of room-temperature readings: the logger was not
        # yet in the cabinet. Stop at the first reading a refrigerator could hold.
        i = 0
        while i < len(kept) and kept[i][1] > _ROOM_C:
            i += 1
        trimmed = i
        kept = kept[i:]
        if len(kept) < _MIN_READINGS:
            return None, "fewer readings than the minimum after trimming the warm lead-in"

    rows = [r for r, _ in kept]
    air = np.array([v for _, v in kept], dtype=float)
    hours = _times(grid, col, rows)
    if hours is None:
        return None, "no usable time column"
    good = np.isfinite(hours) & np.isfinite(air)
    hours, air = hours[good], air[good]
    if hours.size < _MIN_READINGS:
        return None, "fewer finite readings than the minimum"
    hours = hours - hours[0]
    if hours[-1] < _MIN_SPAN_H:
        return None, f"logged span {hours[-1]:.1f} h is under the {_MIN_SPAN_H:.0f} h minimum"
    if float(np.median(air)) < _FREEZER_C:
        return None, "median below the fresh-food range: a freezer logger"
    interval = float(np.median(np.diff(hours)))
    if not (_MIN_INTERVAL_H <= interval <= _MAX_INTERVAL_H):
        return None, (f"derived sampling interval {interval * 60:.2f} min is outside "
                      f"{_MIN_INTERVAL_H * 60:.1f}-{_MAX_INTERVAL_H * 60:.0f} min: "
                      "the time axis could not be read")

    return Profile(Path(path).stem, country, hours, air, col, window, trimmed), "ok"


def load_all(data_dir="data/safeconsume") -> Tuple[List[Profile], List[Tuple[str, str]]]:
    root = Path(data_dir)
    kept: List[Profile] = []
    rejected: List[Tuple[str, str]] = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        for path in sorted(folder.glob("*.xlsx")):
            prof, why = load_profile(path, folder.name)
            if prof is None:
                rejected.append((f"{folder.name}/{path.name}", why))
            else:
                kept.append(prof)
    return kept, rejected


def food_from_air(prof: Profile, tau_h: float) -> np.ndarray:
    """Food core driven by the measured cabinet air, first order with lag tau_h.

    The core is started at the trace's own first reading, which is the warmest
    start consistent with the measurement and so does not understate exposure.
    """
    t, air = prof.hours, prof.air_C
    core = np.empty_like(air)
    core[0] = air[0]
    for i in range(1, air.size):
        dt = t[i] - t[i - 1]
        if not np.isfinite(dt) or dt <= 0:
            core[i] = core[i - 1]
            continue
        alpha = 1.0 - np.exp(-dt / tau_h)
        core[i] = core[i - 1] + alpha * (air[i] - core[i - 1])
    return core


def hours_above(t: np.ndarray, y: np.ndarray, limit: float) -> np.ndarray:
    """Cumulative hours above limit, trapezoidal in the time above."""
    out = np.zeros_like(t)
    for i in range(1, t.size):
        dt = t[i] - t[i - 1]
        if not np.isfinite(dt) or dt <= 0:
            out[i] = out[i - 1]
            continue
        a, b = y[i - 1] - limit, y[i] - limit
        if a > 0 and b > 0:
            frac = 1.0
        elif a <= 0 and b <= 0:
            frac = 0.0
        else:
            frac = (a / (a - b)) if a > 0 else (b / (b - a))
        out[i] = out[i - 1] + dt * frac
    return out


def max_trailing_window(t: np.ndarray, cumulative: np.ndarray, window_h: float) -> float:
    """Largest exposure in any trailing window of width window_h."""
    if t.size == 0:
        return 0.0
    start = np.interp(t - window_h, t, cumulative, left=cumulative[0])
    return float(np.max(cumulative - start))
