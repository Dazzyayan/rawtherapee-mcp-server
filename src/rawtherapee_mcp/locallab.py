"""Locallab (local adjustments) support for RawTherapee 5.13 PP3 profiles.

Provides spatial (ellipse/rectangle + color-similarity scope) and tonal/color
(luminance, chroma, hue) masked local adjustments via RT 5.13's Locallab
system. Each "spot" targets an optional spatial region and/or luminance,
chroma, and hue range and applies exposure, highlights/shadows, color, HSL
curves, vibrance, sharpening, or denoise adjustments only to matching pixels.

The PP3 Locallab format uses indexed keys (e.g. Expcomp_0, Lightness_0) for
each spot under the ``[Locallab]`` section with ``Enabled=true``.
"""

from __future__ import annotations

import colorsys
import io
import logging
import math
import re
from pathlib import Path
from typing import Any

from rawtherapee_mcp.pp3_parser import PP3Profile

logger = logging.getLogger("rawtherapee_mcp")

# ---------------------------------------------------------------------------
# Predefined luminance ranges
# ---------------------------------------------------------------------------

_LUMINANCE_RANGES: dict[str, dict[str, int]] = {
    "shadows": {"lower": 0, "upper": 30, "lower_transition": 0, "upper_transition": 20},
    "midtones": {"lower": 25, "upper": 75, "lower_transition": 15, "upper_transition": 15},
    "highlights": {"lower": 70, "upper": 100, "lower_transition": 20, "upper_transition": 0},
}

# ---------------------------------------------------------------------------
# RT 5.13 FlatCurve defaults and hue calibration
# ---------------------------------------------------------------------------

# In RT 5.13 Locallab mask curves (FCT_MinMaxCPoints: 1;x0;y0;lt0;rt0;...),
# y=1.0 (top) is excluded/black mask and y=0.0 (bottom) is active/included.
_FLAT_CURVE_FULL = "1;0;1;0.35;0.35;0.5;1;0.35;0.35;1;1;0.35;0.35;"

# Neutral HSL FlatCurve (LHCurve_, HHCurve_, CHCurve_) where y=0.5 is no change.
_FLAT_HSL_IDENTITY = (
    "1;0;0.5;0.35;0.35;0.166;0.5;0.35;0.35;0.333;0.5;0.35;0.35;"
    "0.5;0.5;0.35;0.35;0.666;0.5;0.35;0.35;0.833;0.5;0.35;0.35;"
)

# Empirically calibrated (HSV degrees -> RT 5.13 Lab hue x in [0, 1]) anchors.
# Strictly increasing in both hsv_deg and rt_x around the hue circle.
_HUE_CALIBRATION: tuple[tuple[float, float], ...] = (
    (16.0, 2.0 / 12.0),
    (37.0, 3.0 / 12.0),
    (59.0, 4.0 / 12.0),
    (82.0, 5.0 / 12.0),
    (145.0, 6.0 / 12.0),
    (169.0, 7.0 / 12.0),
    (179.0, 8.0 / 12.0),
    (192.0, 9.0 / 12.0),
    (208.0, 10.0 / 12.0),
    (264.0, 11.0 / 12.0),
    (311.0, 12.0 / 12.0),
    (329.0, 13.0 / 12.0),
)

_NAMED_HUES: dict[str, float] = {
    "red": 0.0,
    "orange": 30.0,
    "yellow": 60.0,
    "chartreuse": 90.0,
    "green": 120.0,
    "aqua": 155.0,
    "cyan": 180.0,
    "azure": 200.0,
    "blue": 220.0,
    "violet": 265.0,
    "purple": 275.0,
    "magenta": 310.0,
    "rose": 340.0,
}

# Module mask key specs:
# (enable_key, ll_curve, cc_curve, hh_curve, blend_key, reco_key, low_key, high_key)
_MODULE_MASK_KEYS: dict[str, tuple[str, str, str, str, str, str, str, str]] = {
    "exposure": (
        "EnaExpMask_{i}",
        "LLmaskexpCurve_{i}",
        "CCmaskexpCurve_{i}",
        "HHmaskexpCurve_{i}",
        "Blendmaskexp_{i}",
        "Recothrese_{i}",
        "Lowthrese_{i}",
        "Higthrese_{i}",
    ),
    "color": (
        "EnaColorMask_{i}",
        "LLmaskCurve_{i}",
        "CCmaskCurve_{i}",
        "HHmaskCurve_{i}",
        "Blendmaskcol_{i}",
        "Recothresc_{i}",
        "Lowthresc_{i}",
        "Higthresc_{i}",
    ),
    "shadhigh": (
        "EnaSHMask_{i}",
        "LLmaskSHCurve_{i}",
        "CCmaskSHCurve_{i}",
        "HHmaskSHCurve_{i}",
        "BlendmaskSH_{i}",
        "Recothress_{i}",
        "Lowthress_{i}",
        "Higthress_{i}",
    ),
    "vibrance": (
        "EnavibMask_{i}",
        "LLmaskvibCurve_{i}",
        "CCmaskvibCurve_{i}",
        "HHmaskvibCurve_{i}",
        "Blendmaskvib_{i}",
        "Recothresv_{i}",
        "Lowthresv_{i}",
        "Higthresv_{i}",
    ),
}

_SPOT_KEY_PATTERN = re.compile(r"^(.+_)(\d+)$")


# ---------------------------------------------------------------------------
# Color & curve math helpers
# ---------------------------------------------------------------------------


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _hsv_deg_to_rt_hue(hsv_deg: float) -> float:
    """Map standard HSV hue degrees [0, 360) to RT 5.13 Lab curve x in [0, 1)."""
    deg = hsv_deg % 360.0
    # Unwrap into [16.0, 376.0) matching _HUE_CALIBRATION
    if deg < _HUE_CALIBRATION[0][0]:
        deg += 360.0

    pts = list(_HUE_CALIBRATION) + [(_HUE_CALIBRATION[0][0] + 360.0, _HUE_CALIBRATION[0][1] + 1.0)]
    for (d0, x0), (d1, x1) in zip(pts, pts[1:], strict=False):
        if d0 <= deg <= d1:
            t = (deg - d0) / (d1 - d0) if d1 > d0 else 0.0
            return (x0 + t * (x1 - x0)) % 1.0
    return 0.0


def _rt_hue_to_hsv_deg(rt_x: float) -> float:
    """Map RT 5.13 Lab curve x in [0, 1] back to standard HSV hue degrees [0, 360)."""
    x = rt_x % 1.0
    if x < _HUE_CALIBRATION[0][1]:
        x += 1.0

    pts = list(_HUE_CALIBRATION) + [(_HUE_CALIBRATION[0][0] + 360.0, _HUE_CALIBRATION[0][1] + 1.0)]
    for (d0, x0), (d1, x1) in zip(pts, pts[1:], strict=False):
        if x0 <= x <= x1:
            t = (x - x0) / (x1 - x0) if x1 > x0 else 0.0
            return (d0 + t * (d1 - d0)) % 360.0
    return 0.0


def _format_flat_curve(points: list[tuple[float, float]]) -> str:
    """Format (x, y) control points into RT 5.13 FCT_MinMaxCPoints string."""
    parts: list[str] = ["1"]
    for x, y in points:
        parts.extend([f"{_clamp(x, 0.0, 1.0):.4f}", f"{_clamp(y, 0.0, 1.0):.4f}", "0.3500", "0.3500"])
    return ";".join(parts) + ";"


def _parse_flat_curve_points(curve_str: str) -> list[tuple[float, float]] | None:
    """Parse an RT 5.13 FlatCurve string (1;x0;y0;lt0;rt0;...) into (x, y) pairs."""
    if not curve_str:
        return None
    parts = curve_str.rstrip(";").split(";")
    if len(parts) < 5:
        return None
    try:
        if int(parts[0]) != 1:
            return None
        coords = [float(p) for p in parts[1:]]
    except ValueError:
        return None

    if len(coords) < 4 or len(coords) % 4 != 0:
        return None

    points: list[tuple[float, float]] = []
    for idx in range(0, len(coords), 4):
        points.append((coords[idx], coords[idx + 1]))
    points.sort(key=lambda pt: pt[0])
    return points


def evaluate_flat_curve(curve_str: str, x: float) -> float:
    """Evaluate an RT 5.13 FlatCurve at normalized position ``x`` in [0, 1]."""
    points = _parse_flat_curve_points(curve_str)
    if not points:
        return 1.0
    xq = _clamp(x, 0.0, 1.0)
    if xq <= points[0][0]:
        return points[0][1]
    if xq >= points[-1][0]:
        return points[-1][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False):
        if x0 <= xq <= x1:
            if x1 == x0:
                return y0
            t = (xq - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return points[-1][1]


def _range_to_flat_curve(
    lower: int,
    upper: int,
    lower_transition: int = 15,
    upper_transition: int = 15,
    active_y: float = 0.0,
) -> str:
    """Convert a 0-100 range to an RT 5.13 FlatCurve mask string.

    In RT 5.13 Locallab masks, ``y = active_y`` (0.0 by default) enables the
    mask and ``y = 1.0`` excludes pixels.
    """
    lo = _clamp(lower / 100.0, 0.0, 1.0)
    hi = _clamp(upper / 100.0, 0.0, 1.0)
    if hi < lo:
        lo, hi = hi, lo
    lt = max(0.0, lower_transition / 100.0)
    ut = max(0.0, upper_transition / 100.0)

    lo_start = max(0.0, lo - lt)
    hi_end = min(1.0, hi + ut)

    points: list[tuple[float, float]] = []
    if lo_start > 0.0:
        points.append((0.0, 1.0))
    if lt > 0.0 and lo > 0.0:
        points.append((lo_start, 1.0))
    elif lo > 0.0 and lo_start == 0.0:
        points.append((0.0, 1.0))

    points.append((lo, active_y))
    if hi > lo:
        points.append((hi, active_y))

    if ut > 0.0 and hi < 1.0:
        points.append((hi_end, 1.0))
    elif hi < 1.0 and hi_end == 1.0:
        points.append((1.0, 1.0))

    if hi_end < 1.0:
        points.append((1.0, 1.0))

    # Deduplicate identical x positions
    deduped: list[tuple[float, float]] = []
    for x, y in points:
        if deduped and abs(deduped[-1][0] - x) < 1e-6:
            deduped[-1] = (x, min(deduped[-1][1], y))
        else:
            deduped.append((x, y))

    if len(deduped) == 1:
        deduped = [(0.0, active_y), (1.0, active_y)]

    return _format_flat_curve(deduped)


def luminance_range_to_curve(
    lower: int,
    upper: int,
    lower_transition: int = 15,
    upper_transition: int = 15,
    *,
    active_y: float = 0.0,
) -> str:
    """Convert a luminance range (0-100) to an RT 5.13 ``LLmask*Curve_`` string.

    Args:
        lower: Lower luminance bound (0-100).
        upper: Upper luminance bound (0-100).
        lower_transition: Transition width below lower (0-100).
        upper_transition: Transition width above upper (0-100).
        active_y: Target curve y value (0.0 = full mask activity in RT 5.13).

    Returns:
        RT 5.13 FlatCurve string in the format ``1;x0;y0;lt0;rt0;...;``.
    """
    return _range_to_flat_curve(lower, upper, lower_transition, upper_transition, active_y=active_y)


def chroma_range_to_curve(
    lower: int,
    upper: int,
    lower_transition: int = 15,
    upper_transition: int = 15,
    *,
    active_y: float = 0.0,
) -> str:
    """Convert a chroma range (0-100) to an RT 5.13 ``CCmask*Curve_`` string."""
    return _range_to_flat_curve(lower, upper, lower_transition, upper_transition, active_y=active_y)


def _hue_weight_deg(deg: float, lower: float, upper: float, lt: float, ut: float) -> float:
    """Compute circular hue inclusion weight in [0, 1] for HSV degree ``deg``."""
    d = deg % 360.0
    lo = lower % 360.0
    hi = upper % 360.0

    if lo <= hi:
        in_core = lo <= d <= hi
    else:
        in_core = d >= lo or d <= hi

    if in_core:
        return 1.0

    # Circular distance outside core toward lower / upper
    dist_lo = (lo - d) % 360.0
    dist_hi = (d - hi) % 360.0
    w_lo = (1.0 - dist_lo / lt) if (lt > 0.0 and dist_lo <= lt) else 0.0
    w_hi = (1.0 - dist_hi / ut) if (ut > 0.0 and dist_hi <= ut) else 0.0
    return max(0.0, min(1.0, max(w_lo, w_hi)))


def hue_range_to_curve(
    lower: int | float,
    upper: int | float,
    lower_transition: int | float = 15,
    upper_transition: int | float = 15,
    *,
    active_y: float = 0.0,
) -> str:
    """Convert an HSV hue degree range (0-360) to an RT 5.13 ``HHmask*Curve_`` string.

    Maps standard HSV hue angles (0=Red, 60=Yellow, 120=Green, 180=Cyan,
    240=Blue, 300=Magenta) onto RawTherapee's CIE Lab hue axis via
    ``_hsv_deg_to_rt_hue``. Supports wrap-around bands (e.g. lower=340, upper=20).
    """
    lo = float(lower) % 360.0
    hi = float(upper) % 360.0
    lt = _clamp(float(lower_transition), 0.0, 180.0)
    ut = _clamp(float(upper_transition), 0.0, 180.0)

    # Full circle
    if abs((hi - lo) % 360.0) >= 359.5 or (lower <= 0 and upper >= 360):
        return _format_flat_curve([(0.0, active_y), (0.5, active_y), (1.0, active_y)])

    # Collect sample RT x positions: uniform grid + exact critical boundary angles
    sample_xs: list[float] = [k / 36.0 for k in range(37)]
    for deg in (lo - lt, lo, hi, hi + ut):
        sample_xs.append(_hsv_deg_to_rt_hue(deg))
        # Add tiny nudge points for crisp transitions when lt/ut == 0
        if lt == 0.0 or ut == 0.0:
            sample_xs.append((_hsv_deg_to_rt_hue(deg) - 0.002) % 1.0)
            sample_xs.append((_hsv_deg_to_rt_hue(deg) + 0.002) % 1.0)

    # Deduplicate and sort x in [0.0, 1.0]
    cleaned_xs: list[float] = []
    for x in sorted(sample_xs):
        xc = _clamp(x, 0.0, 1.0)
        if not cleaned_xs or abs(xc - cleaned_xs[-1]) > 1e-4:
            cleaned_xs.append(xc)
    if cleaned_xs[0] > 1e-4:
        cleaned_xs.insert(0, 0.0)
    if cleaned_xs[-1] < 1.0 - 1e-4:
        cleaned_xs.append(1.0)

    points: list[tuple[float, float]] = []
    for x in cleaned_xs:
        deg = _rt_hue_to_hsv_deg(x)
        w = _hue_weight_deg(deg, lo, hi, lt, ut)
        y = 1.0 - w * (1.0 - active_y)
        points.append((x, y))

    # Prune redundant interior collinear flat points to keep PP3 concise
    pruned: list[tuple[float, float]] = [points[0]]
    for idx in range(1, len(points) - 1):
        prev_y = pruned[-1][1]
        cur_y = points[idx][1]
        next_y = points[idx + 1][1]
        if abs(cur_y - prev_y) < 1e-3 and abs(cur_y - next_y) < 1e-3:
            continue
        pruned.append(points[idx])
    pruned.append(points[-1])

    return _format_flat_curve(pruned)


def _resolve_hue_key(key: str | int | float) -> float:
    """Resolve a hue band key (name or degree) to HSV degrees [0, 360)."""
    if isinstance(key, (int, float)):
        return float(key) % 360.0
    cleaned = str(key).strip().lower()
    if cleaned in _NAMED_HUES:
        return _NAMED_HUES[cleaned]
    try:
        return float(cleaned) % 360.0
    except ValueError as exc:
        msg = f"Unknown hue band name: {key!r}. Use degrees (0-360) or one of {', '.join(_NAMED_HUES)}."
        raise ValueError(msg) from exc


def _scale_hsl_delta(val: float, strength: int) -> float:
    """Normalize an HSL delta (either [-1, 1] or [-100, 100]) to RT y offset [-0.5, 0.5]."""
    norm = val if abs(val) <= 1.0 else val / 100.0
    return _clamp(norm * (strength / 100.0) * 0.5, -0.5, 0.5)


def hsl_spec_to_curve(spec: object, strength: int = 100) -> str:
    """Convert an HSL adjustment specification to an RT 5.13 FlatCurve string.

    Accepts:
        - Raw RT curve string starting with ``"1;"``
        - Uniform numeric shift (``float`` in ``-1..1`` or ``int``/``float`` in ``-100..100``)
        - Hue-band dict (e.g. ``{"blue": -0.3, "orange": 0.2}`` or ``{210: -25}``)
        - List of ``(hue_deg_or_x, value)`` control points

    In RT 5.13 ``LHCurve_``, ``CHCurve_``, and ``HHCurve_``, ``y = 0.5`` is
    neutral, ``y > 0.5`` increases lightness/chroma/hue, ``y < 0.5`` decreases.
    """
    if isinstance(spec, str) and spec.startswith("1;"):
        return spec

    if isinstance(spec, (int, float)):
        delta = _scale_hsl_delta(float(spec), strength)
        y = _clamp(0.5 + delta, 0.0, 1.0)
        anchors = [0.0, 0.166, 0.333, 0.5, 0.666, 0.833]
        return _format_flat_curve([(x, y) for x in anchors])

    if isinstance(spec, dict):
        # Start with neutral 6-hue anchor set, override near specified bands
        specified: list[tuple[float, float]] = []
        for k, v in spec.items():
            deg = _resolve_hue_key(k)
            delta = _scale_hsl_delta(float(v), strength)
            specified.append((_hsv_deg_to_rt_hue(deg), _clamp(0.5 + delta, 0.0, 1.0)))

        if not specified:
            return _FLAT_HSL_IDENTITY

        # Keep neutral anchors that are at least 0.07 away on the RT hue circle
        pts: list[tuple[float, float]] = list(specified)
        for anchor_deg in (0.0, 60.0, 120.0, 180.0, 240.0, 300.0):
            ax = _hsv_deg_to_rt_hue(anchor_deg)
            if all(min(abs(ax - sx), 1.0 - abs(ax - sx)) >= 0.07 for sx, _ in specified):
                pts.append((ax, 0.5))

        pts.sort(key=lambda pt: pt[0])
        # Wrap endpoint continuity at x=0 and x=1 if needed
        if pts[0][0] > 0.02 and pts[-1][0] < 0.98:
            # Interpolate boundary value across 1.0 -> 0.0
            x_prev, y_prev = pts[-1]
            x_next, y_next = pts[0]
            span = (1.0 - x_prev) + x_next
            t = (1.0 - x_prev) / span if span > 0 else 0.5
            y_wrap = y_prev + t * (y_next - y_prev)
            pts.insert(0, (0.0, y_wrap))
            pts.append((1.0, y_wrap))
        return _format_flat_curve(pts)

    if isinstance(spec, (list, tuple)):
        pts = []
        raw_pairs = [
            (float(p[0]), float(p[1])) for p in spec if isinstance(p, (list, tuple)) and len(p) >= 2
        ]
        if not raw_pairs:
            return _FLAT_HSL_IDENTITY
        all_unit_x = all(0.0 <= float(p[0]) <= 1.0 for p in raw_pairs)
        all_unit_y = all(0.0 <= float(p[1]) <= 1.0 for p in raw_pairs)
        for rx_raw, ry_raw in raw_pairs:
            rx_f, ry_f = float(rx_raw), float(ry_raw)
            if all_unit_x and all_unit_y:
                x = rx_f
                # Scale deviation from 0.5 by strength
                y = _clamp(0.5 + (ry_f - 0.5) * (strength / 100.0), 0.0, 1.0)
            else:
                x = _hsv_deg_to_rt_hue(rx_f)
                y = _clamp(0.5 + _scale_hsl_delta(ry_f, strength), 0.0, 1.0)
            pts.append((x, y))
        pts.sort(key=lambda pt: pt[0])
        return _format_flat_curve(pts)

    msg = f"Unsupported HSL curve specification: {type(spec).__name__}"
    raise ValueError(msg)


# ---------------------------------------------------------------------------
# Default PP3 keys for a Locallab spot (RT 5.13 verified schema)
# ---------------------------------------------------------------------------


def _spot_defaults(index: int) -> dict[str, str]:
    """Return default PP3 keys for a Locallab spot in RawTherapee 5.13.

    Creates a full-frame spot with neutral processing defaults. Only enabled
    modules and active mask curves need to be overridden.
    """
    i = str(index)
    return {
        # -- Spot geometry & global settings --
        f"Name_{i}": f"Spot {index}",
        f"Isvisible_{i}": "true",
        f"PrevMethod_{i}": "hide",
        f"Shape_{i}": "ELI",
        f"SpotMethod_{i}": "full",
        f"WavMethod_{i}": "D6",
        f"SensiExclu_{i}": "12",
        f"StructExclu_{i}": "0",
        f"Struc_{i}": "4",
        f"ShapeMethod_{i}": "IND",
        f"AvoidgamutMethod_{i}": "MUNS",
        f"Loc_{i}": "2000;2000;2000;2000;",
        f"CenterX_{i}": "0",
        f"CenterY_{i}": "0",
        f"Circrad_{i}": "18",
        f"QualityMethod_{i}": "enh",
        f"ComplexMethod_{i}": "mod",
        f"Transit_{i}": "60",
        f"Feather_{i}": "25",
        f"Thresh_{i}": "2",
        f"Iter_{i}": "2",
        f"Balan_{i}": "1",
        f"Balanh_{i}": "1",
        f"Colorde_{i}": "5",
        f"Colorscope_{i}": "30",
        f"Avoidrad_{i}": "0",
        f"Transitweak_{i}": "1",
        f"Transitgrad_{i}": "0",
        f"Hishow_{i}": "false",
        f"Activ_{i}": "true",
        f"Avoidneg_{i}": "true",
        f"Blwh_{i}": "false",
        f"Recurs_{i}": "false",
        f"Laplac_{i}": "true",
        f"Deltae_{i}": "false",
        f"Shortc_{i}": "false",
        f"Savrest_{i}": "false",
        f"Scopemask_{i}": "60",
        f"Denoichmask_{i}": "0",
        f"Lumask_{i}": "10",
        # -- Exposure (Dynamic Range & Exposure) --
        f"Expexpose_{i}": "false",
        f"Complexexpose_{i}": "0",
        f"Expcomp_{i}": "0",
        f"Hlcompr_{i}": "0",
        f"Hlcomprthresh_{i}": "0",
        f"Black_{i}": "0",
        f"Shadex_{i}": "0",
        f"Shcompr_{i}": "50",
        f"Expchroma_{i}": "5",
        f"Sensiex_{i}": "60",
        f"Structexp_{i}": "0",
        f"Blurexpde_{i}": "5",
        f"Gamex_{i}": "1",
        f"Strexp_{i}": "0",
        f"Angexp_{i}": "0",
        f"Featherexp_{i}": "25",
        f"ExCurve_{i}": "3;0;0;1;1;",
        f"Norm_{i}": "true",
        f"Inversex_{i}": "false",
        f"EnaExpMask_{i}": "false",
        f"EnaExpMaskaft_{i}": "false",
        f"CCmaskexpCurve_{i}": _FLAT_CURVE_FULL,
        f"LLmaskexpCurve_{i}": _FLAT_CURVE_FULL,
        f"HHmaskexpCurve_{i}": _FLAT_CURVE_FULL,
        f"Blendmaskexp_{i}": "0",
        f"Radmaskexp_{i}": "0",
        f"Chromaskexp_{i}": "0",
        f"Gammaskexp_{i}": "1",
        f"Slomaskexp_{i}": "0",
        f"Lapmaskexp_{i}": "0",
        f"Strmaskexp_{i}": "0",
        f"Angmaskexp_{i}": "0",
        f"Softradiusexp_{i}": "0",
        f"LmaskexpCurve_{i}": "3;0;0;1;1;",
        f"ExpMethod_{i}": "std",
        f"ExnoiseMethod_{i}": "none",
        f"Laplacexp_{i}": "0",
        f"Reparexp_{i}": "100",
        f"Balanexp_{i}": "1",
        f"Linearexp_{i}": "0.05",
        f"Recothrese_{i}": "1",
        f"Lowthrese_{i}": "12",
        f"Higthrese_{i}": "85",
        f"Decaye_{i}": "2",
        # -- Shadows & Highlights --
        f"Expshadhigh_{i}": "false",
        f"Complexshadhigh_{i}": "0",
        f"ShMethod_{i}": "sh",
        f"highlights_{i}": "0",
        f"h_tonalwidth_{i}": "70",
        f"shadows_{i}": "0",
        f"s_tonalwidth_{i}": "30",
        f"sh_radius_{i}": "40",
        f"sensihs_{i}": "30",
        f"EnaSHMask_{i}": "false",
        f"CCmaskSHCurve_{i}": _FLAT_CURVE_FULL,
        f"LLmaskSHCurve_{i}": _FLAT_CURVE_FULL,
        f"HHmaskSHCurve_{i}": _FLAT_CURVE_FULL,
        f"BlendmaskSH_{i}": "0",
        f"Recothress_{i}": "1",
        f"Lowthress_{i}": "12",
        f"Higthress_{i}": "85",
        f"Decays_{i}": "2",
        # -- Color & Light (includes Contrast & HSL curves in RT 5.13) --
        f"Expcolor_{i}": "false",
        f"Complexcolor_{i}": "2",
        f"Curvactiv_{i}": "false",
        f"QualityCurveMethod_{i}": "none",
        f"Lightness_{i}": "0",
        f"Reparcol_{i}": "100",
        f"Gamc_{i}": "1",
        f"Contrast_{i}": "0",
        f"Chroma_{i}": "0",
        f"Sensi_{i}": "30",
        f"Structcol_{i}": "0",
        f"Strcol_{i}": "0",
        f"Strcolab_{i}": "0",
        f"Strcolh_{i}": "0",
        f"Angcol_{i}": "0",
        f"Feathercol_{i}": "25",
        f"Blurcolde_{i}": "5",
        f"Blurcol_{i}": "0.2",
        f"Contcol_{i}": "0",
        f"Blendmaskcol_{i}": "0",
        f"Radmaskcol_{i}": "0",
        f"Chromaskcol_{i}": "0",
        f"Gammaskcol_{i}": "1",
        f"Slomaskcol_{i}": "0",
        f"gridMethod_{i}": "one",
        f"Merg_Method_{i}": "mone",
        f"ToneMethod_{i}": "fou",
        f"mergecolMethod_{i}": "one",
        f"LLCurve_{i}": "3;0;0;1;1;",
        f"LCCurve_{i}": "3;0;0;1;1;",
        f"CCCurve_{i}": "3;0;0;1;1;",
        f"CLCurve_{i}": "3;0;0;1;1;",
        f"RGBCurve_{i}": "3;0;0;1;1;",
        f"LHCurve_{i}": _FLAT_HSL_IDENTITY,
        f"HHCurve_{i}": _FLAT_HSL_IDENTITY,
        f"CHCurve_{i}": _FLAT_HSL_IDENTITY,
        f"Invers_{i}": "false",
        f"Special_{i}": "false",
        f"Toolcol_{i}": "false",
        f"EnaColorMask_{i}": "false",
        f"FftColorMask_{i}": "true",
        f"CCmaskCurve_{i}": _FLAT_CURVE_FULL,
        f"LLmaskCurve_{i}": _FLAT_CURVE_FULL,
        f"HHmaskCurve_{i}": _FLAT_CURVE_FULL,
        f"Softradiuscol_{i}": "0",
        f"Opacol_{i}": "60",
        f"LmaskCurve_{i}": "3;0;0;1;1;",
        f"Recothresc_{i}": "1",
        f"Lowthresc_{i}": "12",
        f"Higthresc_{i}": "85",
        f"Decayc_{i}": "2",
        # -- Sharpening (local) --
        f"Expsharp_{i}": "false",
        f"Sharcontrast_{i}": "20",
        f"Sharradius_{i}": "0.75",
        f"Sharamount_{i}": "100",
        f"Shardamping_{i}": "0",
        f"Shariter_{i}": "30",
        f"Sharblur_{i}": "0.2",
        f"Sensisha_{i}": "40",
        f"Inverssha_{i}": "false",
        # -- Blur & Denoise (Expblur_ in RT 5.13) --
        f"Expblur_{i}": "false",
        f"BlMethod_{i}": "blur",
        f"noiselumf_{i}": "0",
        f"noiselumf0_{i}": "0",
        f"noiselumf2_{i}": "0",
        f"noiselumc_{i}": "0",
        f"noiselumdetail_{i}": "50",
        f"noiselequal_{i}": "7",
        f"noisechrof_{i}": "0",
        f"noisechroc_{i}": "0",
        f"noisechrodetail_{i}": "50",
        f"Adjblur_{i}": "0",
        f"Bilateral_{i}": "0",
        f"Sensiden_{i}": "60",
        f"Detailthr_{i}": "50",
        # -- Tone mapping (local) --
        f"Exptonemap_{i}": "false",
        f"Stren_{i}": "0.5",
        f"Gamma_{i}": "1",
        f"Estop_{i}": "1.4",
        f"Scaltm_{i}": "1",
        f"Rewei_{i}": "0",
        f"Sensitm_{i}": "60",
        f"Softradiustm_{i}": "0",
        f"Amount_{i}": "95",
        f"Equiltm_{i}": "true",
        # -- Vibrance (local) --
        f"Expvibrance_{i}": "false",
        f"Saturated_{i}": "0",
        f"Pastels_{i}": "0",
        f"Warm_{i}": "0",
        f"PSThreshold_{i}": "0;75;",
        f"ProtectSkins_{i}": "false",
        f"AvoidColorShift_{i}": "true",
        f"PastSatTog_{i}": "true",
        f"Sensiv_{i}": "30",
        f"SkinTonesCurve_{i}": "0;",
        f"CCmaskvibCurve_{i}": _FLAT_CURVE_FULL,
        f"LLmaskvibCurve_{i}": _FLAT_CURVE_FULL,
        f"HHmaskvibCurve_{i}": _FLAT_CURVE_FULL,
        f"EnavibMask_{i}": "false",
        f"Blendmaskvib_{i}": "0",
        f"Recothresv_{i}": "1",
        f"Lowthresv_{i}": "12",
        f"Higthresv_{i}": "85",
        f"Decayv_{i}": "2",
        # -- Soft light --
        f"Expsoft_{i}": "false",
        f"Streng_{i}": "0",
        f"Sensisf_{i}": "30",
        f"Laplace_{i}": "25",
        f"SoftMethod_{i}": "soft",
    }


# ---------------------------------------------------------------------------
# Parameter mapping: high-level -> PP3 keys (RT 5.13 verified)
# ---------------------------------------------------------------------------

_PARAM_MAP: dict[str, tuple[str, str, str]] = {
    # Exposure module
    "exposure": ("Expcomp_{i}", "Expexpose_{i}", "exposure"),
    "highlight_compression": ("Hlcompr_{i}", "Expexpose_{i}", "exposure"),
    "highlight_compression_threshold": ("Hlcomprthresh_{i}", "Expexpose_{i}", "exposure"),
    "black": ("Shadex_{i}", "Expexpose_{i}", "exposure"),
    # Shadows & Highlights module (requires ShMethod_{i}=sh)
    "highlights": ("highlights_{i}", "Expshadhigh_{i}", "shadhigh"),
    "shadows": ("shadows_{i}", "Expshadhigh_{i}", "shadhigh"),
    "highlights_tonal_width": ("h_tonalwidth_{i}", "Expshadhigh_{i}", "shadhigh"),
    "h_tonalwidth": ("h_tonalwidth_{i}", "Expshadhigh_{i}", "shadhigh"),
    "shadows_tonal_width": ("s_tonalwidth_{i}", "Expshadhigh_{i}", "shadhigh"),
    "s_tonalwidth": ("s_tonalwidth_{i}", "Expshadhigh_{i}", "shadhigh"),
    "sh_radius": ("sh_radius_{i}", "Expshadhigh_{i}", "shadhigh"),
    # Color & Light module (Contrast_ belongs here in RT 5.13)
    "lightness": ("Lightness_{i}", "Expcolor_{i}", "color"),
    "brightness": ("Lightness_{i}", "Expcolor_{i}", "color"),
    "contrast": ("Contrast_{i}", "Expcolor_{i}", "color"),
    "chroma": ("Chroma_{i}", "Expcolor_{i}", "color"),
    # Vibrance module
    "saturation": ("Saturated_{i}", "Expvibrance_{i}", "vibrance"),
    "saturated": ("Saturated_{i}", "Expvibrance_{i}", "vibrance"),
    "pastels": ("Pastels_{i}", "Expvibrance_{i}", "vibrance"),
    "warmth": ("Warm_{i}", "Expvibrance_{i}", "vibrance"),
    "white_balance_shift": ("Warm_{i}", "Expvibrance_{i}", "vibrance"),
    # Sharpening module
    "sharpening": ("Sharamount_{i}", "Expsharp_{i}", "sharpening"),
    # Blur & Denoise module (Expblur_ / BlMethod_=nois in RT 5.13)
    "denoise_luma": ("noiselumf_{i}", "Expblur_{i}", "blur"),
    "denoise_chroma": ("noisechrof_{i}", "Expblur_{i}", "blur"),
}

_HSL_CURVE_PARAMS: dict[str, str] = {
    "hue_shift": "HHCurve_{i}",
    "hsl_lightness": "LHCurve_{i}",
    "hsl_chroma": "CHCurve_{i}",
}

_MODULE_SCOPE_KEYS: dict[str, str] = {
    "exposure": "Sensiex_{i}",
    "color": "Sensi_{i}",
    "shadhigh": "sensihs_{i}",
    "vibrance": "Sensiv_{i}",
    "sharpening": "Sensisha_{i}",
    "blur": "Sensiden_{i}",
}


def _apply_parameters_to_spot(
    defaults: dict[str, str],
    index: int,
    parameters: dict[str, Any],
    strength: int = 100,
    color_scope: int | None = None,
    has_tonal_color_mask: bool = False,
) -> set[str]:
    """Apply high-level parameters to a spot's PP3 key dict.

    Returns the set of module names enabled on this spot.
    """
    i = str(index)
    enabled_modules: set[str] = set()

    for param_name, value in parameters.items():
        if param_name in _HSL_CURVE_PARAMS:
            curve_key = _HSL_CURVE_PARAMS[param_name].replace("{i}", i)
            defaults[curve_key] = hsl_spec_to_curve(value, strength=strength)
            defaults[f"Expcolor_{i}"] = "true"
            defaults[f"Curvactiv_{i}"] = "true"
            defaults[f"QualityCurveMethod_{i}"] = "norm"
            enabled_modules.add("color")
            continue

        mapping = _PARAM_MAP.get(param_name)
        if mapping is None:
            logger.warning("Unknown local adjustment parameter: %s", param_name)
            continue

        key_template, enable_template, module = mapping
        pp3_key = key_template.replace("{i}", i)
        enable_key = enable_template.replace("{i}", i)

        # Scale numeric parameters by strength
        if isinstance(value, (int, float)) and strength != 100:
            scaled = value * strength / 100.0
            value = int(scaled) if scaled == int(scaled) else scaled

        defaults[pp3_key] = str(value)
        defaults[enable_key] = "true"
        enabled_modules.add(module)

        if module == "shadhigh":
            defaults[f"ShMethod_{i}"] = "sh"
        elif module == "blur":
            defaults[f"BlMethod_{i}"] = "nois"

    # When tonal/color curve masks (Ena*Mask=true) are active, RT 5.13 evaluates
    # per-module Sensi* against the mask-altered image; setting module Sensi* to
    # 100 prevents the module from rejecting mask-selected bright/dark pixels while
    # Colorscope_{i} still enforces spot-level deltaE similarity.
    effective_scope = (
        100 if (color_scope is None or has_tonal_color_mask) else int(_clamp(color_scope, 0, 100))
    )
    for module in enabled_modules:
        scope_template = _MODULE_SCOPE_KEYS.get(module)
        if scope_template:
            defaults[scope_template.replace("{i}", i)] = str(effective_scope)

    return enabled_modules


def _apply_tonal_color_masks(
    defaults: dict[str, str],
    index: int,
    enabled_modules: set[str],
    *,
    luminance_range: dict[str, int] | None = None,
    chroma_range: dict[str, int] | None = None,
    hue_range: dict[str, int] | None = None,
) -> None:
    """Wire luminance, chroma, and hue mask curves onto active maskable modules."""
    if luminance_range is None and chroma_range is None and hue_range is None:
        return

    # Luminance and hue curves modulate mask luminance evaluated by Recothres*=2.
    # Keep Blendmask*=0 because Blendmask>0 adds raw mask pixels onto the image.
    luma_hue_count = sum(1 for r in (luminance_range, hue_range) if r is not None)
    if luma_hue_count == 2:
        active_y = 0.5
        low_thres = "85"
        reco = "2"
    elif luma_hue_count == 1:
        active_y = 0.0
        low_thres = "50"
        reco = "2"
    else:
        # Chroma-only mask refines shape detection without luminance recovery clipping
        active_y = 0.0
        low_thres = "12"
        reco = "1"

    ll_curve = (
        luminance_range_to_curve(
            luminance_range.get("lower", 0),
            luminance_range.get("upper", 100),
            luminance_range.get("lower_transition", 15),
            luminance_range.get("upper_transition", 15),
            active_y=active_y,
        )
        if luminance_range is not None
        else _FLAT_CURVE_FULL
    )
    cc_curve = (
        chroma_range_to_curve(
            chroma_range.get("lower", 0),
            chroma_range.get("upper", 100),
            chroma_range.get("lower_transition", 15),
            chroma_range.get("upper_transition", 15),
            active_y=0.0,
        )
        if chroma_range is not None
        else _FLAT_CURVE_FULL
    )
    hh_curve = (
        hue_range_to_curve(
            hue_range.get("lower", 0),
            hue_range.get("upper", 360),
            hue_range.get("lower_transition", 15),
            hue_range.get("upper_transition", 15),
            active_y=active_y,
        )
        if hue_range is not None
        else _FLAT_CURVE_FULL
    )

    i = str(index)
    target_modules = [m for m in enabled_modules if m in _MODULE_MASK_KEYS]
    if not target_modules:
        target_modules = ["exposure"]

    for module in target_modules:
        ena_t, ll_t, cc_t, hh_t, blend_t, reco_t, lo_t, hi_t = _MODULE_MASK_KEYS[module]
        defaults[ena_t.replace("{i}", i)] = "true"
        defaults[ll_t.replace("{i}", i)] = ll_curve
        defaults[cc_t.replace("{i}", i)] = cc_curve
        defaults[hh_t.replace("{i}", i)] = hh_curve
        defaults[blend_t.replace("{i}", i)] = "0"
        defaults[reco_t.replace("{i}", i)] = reco
        defaults[lo_t.replace("{i}", i)] = low_thres
        defaults[hi_t.replace("{i}", i)] = "100"


# ---------------------------------------------------------------------------
# Spot read/write operations on PP3Profile
# ---------------------------------------------------------------------------


def get_spot_count(profile: PP3Profile) -> int:
    """Return the number of Locallab spots in a profile.

    Checks both the ``Spots`` key (if written) and indexed spot keys
    (``Name_0``, ``Activ_0``, ``Shape_0``) used by RawTherapee 5.13 natively.
    """
    raw = profile.get("Locallab", "Spots", "")
    explicit_count = 0
    if raw:
        try:
            explicit_count = max(0, int(raw))
        except ValueError:
            return 0

    max_indexed = -1
    for key in profile.keys("Locallab"):
        match = _SPOT_KEY_PATTERN.match(key)
        if match and match.group(1) in {"Name_", "Activ_", "Shape_", "SpotMethod_"}:
            idx = int(match.group(2))
            if idx > max_indexed:
                max_indexed = idx

    return max(explicit_count, max_indexed + 1)


def add_spot(
    profile: PP3Profile,
    adjustment_type: str,
    parameters: dict[str, Any],
    luminance_range: dict[str, int] | None = None,
    transition: int = 30,
    strength: int = 100,
    spot_name: str | None = None,
) -> int:
    """Add a full-frame Locallab spot with a luminance mask to a PP3 profile.

    Args:
        profile: The PP3 profile to modify in-place.
        adjustment_type: One of ``"shadows"``, ``"midtones"``, ``"highlights"``, ``"custom"``.
        parameters: Processing parameters (e.g. ``{"exposure": 0.3}``).
        luminance_range: Custom range dict (required when type is ``"custom"``).
        transition: Transition softness (0-100), used for predefined types.
        strength: Overall strength 0-100.
        spot_name: Optional name for the spot.

    Returns:
        The index of the newly added spot.
    """
    if adjustment_type == "custom":
        if luminance_range is None:
            msg = "luminance_range is required when adjustment_type is 'custom'"
            raise ValueError(msg)
        resolved_range = {
            "lower": luminance_range.get("lower", 0),
            "upper": luminance_range.get("upper", 100),
            "lower_transition": luminance_range.get("lower_transition", 15),
            "upper_transition": luminance_range.get("upper_transition", 15),
        }
    elif adjustment_type in _LUMINANCE_RANGES:
        preset = _LUMINANCE_RANGES[adjustment_type]
        lower_trans = preset["lower_transition"] if transition == 30 else transition
        upper_trans = preset["upper_transition"] if transition == 30 else transition
        if adjustment_type == "shadows":
            lower_trans = 0
        elif adjustment_type == "highlights":
            upper_trans = 0
        resolved_range = {
            "lower": preset["lower"],
            "upper": preset["upper"],
            "lower_transition": lower_trans,
            "upper_transition": upper_trans,
        }
    else:
        msg = f"Invalid adjustment_type: {adjustment_type!r}. Use 'shadows', 'midtones', 'highlights', or 'custom'."
        raise ValueError(msg)

    name = spot_name or f"{adjustment_type.title()} adjustment"
    return add_masked_spot(
        profile,
        parameters=parameters,
        luminance_range=resolved_range,
        color_scope=100,
        strength=strength,
        spot_name=name,
        _split_modules=False,
    )


def _group_parameters_by_maskable_module(parameters: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Partition parameters into groups with at most one maskable module per group.

    RT 5.13 corrupts output (solid black-blue) if two or more ``Ena*Mask_i=true``
    modules are active on the same spot. Non-maskable parameters (sharpening,
    blur/denoise) are merged into the first group.
    """
    grouped: dict[str, dict[str, Any]] = {}
    unmasked: dict[str, Any] = {}

    for param_name, value in parameters.items():
        if param_name in _HSL_CURVE_PARAMS:
            grouped.setdefault("color", {})[param_name] = value
            continue
        mapping = _PARAM_MAP.get(param_name)
        if mapping is None:
            unmasked[param_name] = value
            continue
        _key_t, _ena_t, module = mapping
        if module in _MODULE_MASK_KEYS:
            grouped.setdefault(module, {})[param_name] = value
        else:
            unmasked[param_name] = value

    if not grouped:
        return [("spot", dict(parameters))]

    groups = list(grouped.items())
    if unmasked:
        first_mod, first_params = groups[0]
        groups[0] = (first_mod, {**first_params, **unmasked})
    return groups


def _write_single_masked_spot(
    profile: PP3Profile,
    parameters: dict[str, Any],
    *,
    shape_norm: str,
    has_spatial: bool,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    feather: int,
    transition: int,
    color_scope: int,
    luminance_range: dict[str, int] | None,
    chroma_range: dict[str, int] | None,
    hue_range: dict[str, int] | None,
    strength: int,
    spot_name: str | None,
) -> int:
    """Write a single Locallab spot to ``profile`` and return its index."""
    count = get_spot_count(profile)
    new_index = count
    i = str(new_index)

    defaults = _spot_defaults(new_index)
    defaults[f"Name_{i}"] = spot_name or f"Masked spot {new_index}"
    defaults[f"Shape_{i}"] = "ELI" if shape_norm == "ellipse" else "RECT"
    defaults[f"Feather_{i}"] = str(feather)
    defaults[f"Transit_{i}"] = str(transition)
    defaults[f"Colorscope_{i}"] = str(color_scope)

    if has_spatial:
        rt_cx = round((cx - 0.5) * 2000)
        rt_cy = round((cy - 0.5) * 2000)
        rt_rx = max(1, round(rx * 2000))
        rt_ry = max(1, round(ry * 2000))
        defaults[f"SpotMethod_{i}"] = "norm"
        defaults[f"CenterX_{i}"] = str(rt_cx)
        defaults[f"CenterY_{i}"] = str(rt_cy)
        defaults[f"Loc_{i}"] = f"{rt_rx};{rt_rx};{rt_ry};{rt_ry};"
        defaults[f"Deltae_{i}"] = "true" if color_scope < 100 else "false"
        effective_scope = color_scope
    else:
        defaults[f"SpotMethod_{i}"] = "full"
        defaults[f"CenterX_{i}"] = "0"
        defaults[f"CenterY_{i}"] = "0"
        defaults[f"Loc_{i}"] = "2000;2000;2000;2000;"
        defaults[f"Deltae_{i}"] = "false"
        effective_scope = 100

    has_tonal_color_mask = any(r is not None for r in (luminance_range, chroma_range, hue_range))
    enabled_modules = _apply_parameters_to_spot(
        defaults,
        new_index,
        parameters,
        strength=strength,
        color_scope=effective_scope,
        has_tonal_color_mask=has_tonal_color_mask,
    )

    _apply_tonal_color_masks(
        defaults,
        new_index,
        enabled_modules,
        luminance_range=luminance_range,
        chroma_range=chroma_range,
        hue_range=hue_range,
    )

    for key, value in defaults.items():
        profile.set("Locallab", key, value)

    profile.set("Locallab", "Enabled", "true")
    profile.set("Locallab", "Spots", str(count + 1))
    profile.set("Locallab", "Selspot", str(new_index))

    return new_index


def add_masked_spot(
    profile: PP3Profile,
    parameters: dict[str, Any],
    *,
    shape: str = "ellipse",
    center_x: float | None = None,
    center_y: float | None = None,
    radius_x: float | None = None,
    radius_y: float | None = None,
    feather: int = 25,
    transition: int = 60,
    color_scope: int = 30,
    luminance_range: dict[str, int] | None = None,
    chroma_range: dict[str, int] | None = None,
    hue_range: dict[str, int] | None = None,
    strength: int = 100,
    spot_name: str | None = None,
    _split_modules: bool = True,
) -> int:
    """Add a spatially and/or tonally/color-masked Locallab spot to a PP3 profile.

    When all spatial parameters (``center_x``, ``center_y``, ``radius_x``,
    ``radius_y``) are ``None``, creates a full-frame spot (``SpotMethod=full``).
    When any spatial parameter is provided, creates a normal spatial spot
    (``SpotMethod=norm``) with normalized image coordinates in ``[0.0, 1.0]``.

    When tonal/color curve masks are provided and ``parameters`` spans multiple
    maskable RT modules (e.g. ``color`` + ``shadhigh`` or ``exposure`` + ``color``),
    automatically splits into separate single-module spots sharing the same masks
    to avoid RawTherapee 5.13's multi-mask collision bug, and returns the primary
    (first) spot index.
    """
    shape_norm = shape.strip().lower()
    if shape_norm not in {"ellipse", "rectangle"}:
        msg = f"Invalid shape: {shape!r}. Use 'ellipse' or 'rectangle'."
        raise ValueError(msg)

    if not (0 <= feather <= 100):
        msg = f"feather must be between 0 and 100, got {feather}"
        raise ValueError(msg)
    if not (0 <= transition <= 100):
        msg = f"transition must be between 0 and 100, got {transition}"
        raise ValueError(msg)
    if not (0 <= color_scope <= 100):
        msg = f"color_scope must be between 0 and 100, got {color_scope}"
        raise ValueError(msg)
    if not (0 <= strength <= 100):
        msg = f"strength must be between 0 and 100, got {strength}"
        raise ValueError(msg)

    has_spatial = any(v is not None for v in (center_x, center_y, radius_x, radius_y))
    cx = 0.5 if center_x is None else float(center_x)
    cy = 0.5 if center_y is None else float(center_y)
    rx = 0.25 if radius_x is None else float(radius_x)
    ry = 0.25 if radius_y is None else float(radius_y)
    if has_spatial:
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
            msg = f"center_x and center_y must be in [0.0, 1.0], got ({cx}, {cy})"
            raise ValueError(msg)
        if not (0.0 < rx <= 1.0 and 0.0 < ry <= 1.0):
            msg = f"radius_x and radius_y must be in (0.0, 1.0], got ({rx}, {ry})"
            raise ValueError(msg)

    has_tonal_color_mask = any(r is not None for r in (luminance_range, chroma_range, hue_range))
    module_groups = (
        _group_parameters_by_maskable_module(parameters)
        if (_split_modules and has_tonal_color_mask)
        else []
    )

    if len(module_groups) <= 1:
        return _write_single_masked_spot(
            profile,
            parameters,
            shape_norm=shape_norm,
            has_spatial=has_spatial,
            cx=cx,
            cy=cy,
            rx=rx,
            ry=ry,
            feather=feather,
            transition=transition,
            color_scope=color_scope,
            luminance_range=luminance_range,
            chroma_range=chroma_range,
            hue_range=hue_range,
            strength=strength,
            spot_name=spot_name,
        )

    base_name = spot_name or f"Masked spot {get_spot_count(profile)}"
    first_index = -1
    for group_idx, (mod_name, group_params) in enumerate(module_groups):
        label = base_name if group_idx == 0 else f"{base_name} ({mod_name})"
        idx = _write_single_masked_spot(
            profile,
            group_params,
            shape_norm=shape_norm,
            has_spatial=has_spatial,
            cx=cx,
            cy=cy,
            rx=rx,
            ry=ry,
            feather=feather,
            transition=transition,
            color_scope=color_scope,
            luminance_range=luminance_range,
            chroma_range=chroma_range,
            hue_range=hue_range,
            strength=strength,
            spot_name=label,
        )
        if first_index == -1:
            first_index = idx
    return first_index


def _read_spot_mask_curve(profile: PP3Profile, index: int, curve_kind: str) -> str | None:
    """Return the first active mask curve string of ``curve_kind`` ('LL', 'CC', or 'HH')."""
    i = str(index)
    for ena_t, ll_t, cc_t, hh_t, _b, _r, _lo, _hi in _MODULE_MASK_KEYS.values():
        if profile.get("Locallab", ena_t.replace("{i}", i), "false") != "true":
            continue
        template = {"LL": ll_t, "CC": cc_t, "HH": hh_t}[curve_kind]
        curve = profile.get("Locallab", template.replace("{i}", i), "")
        pts = _parse_flat_curve_points(curve)
        if pts and any(y < 0.95 for _, y in pts):
            return curve
    return None


def _read_spatial_mask(profile: PP3Profile, index: int) -> dict[str, Any] | None:
    """Extract normalized spatial mask geometry for a spot if ``SpotMethod=norm``."""
    i = str(index)
    spot_method = profile.get("Locallab", f"SpotMethod_{i}", "full")
    if spot_method != "norm":
        return None

    shape_raw = profile.get("Locallab", f"Shape_{i}", "ELI")
    shape = "rectangle" if shape_raw == "RECT" else "ellipse"

    try:
        cx = round(0.5 + float(profile.get("Locallab", f"CenterX_{i}", "0")) / 2000.0, 4)
        cy = round(0.5 + float(profile.get("Locallab", f"CenterY_{i}", "0")) / 2000.0, 4)
    except ValueError:
        cx, cy = 0.5, 0.5

    loc_raw = profile.get("Locallab", f"Loc_{i}", "500;500;500;500;")
    loc_parts = [p for p in loc_raw.rstrip(";").split(";") if p]
    try:
        rx = round(float(loc_parts[0]) / 2000.0, 4) if len(loc_parts) >= 2 else 0.25
        ry = round(float(loc_parts[2]) / 2000.0, 4) if len(loc_parts) >= 4 else rx
    except ValueError:
        rx, ry = 0.25, 0.25

    try:
        feather = int(float(profile.get("Locallab", f"Feather_{i}", "25")))
    except ValueError:
        feather = 25
    try:
        transition = int(float(profile.get("Locallab", f"Transit_{i}", "60")))
    except ValueError:
        transition = 60
    try:
        color_scope = int(float(profile.get("Locallab", f"Colorscope_{i}", "30")))
    except ValueError:
        color_scope = 30

    return {
        "shape": shape,
        "center_x": cx,
        "center_y": cy,
        "radius_x": rx,
        "radius_y": ry,
        "feather": feather,
        "transition": transition,
        "color_scope": color_scope,
        "delta_e": profile.get("Locallab", f"Deltae_{i}", "true") == "true",
    }


def get_spot_mask_curves(profile: PP3Profile, index: int) -> dict[str, str | None]:
    """Return raw active LL/CC/HH mask curve strings for a spot."""
    return {
        "ll": _read_spot_mask_curve(profile, index, "LL"),
        "cc": _read_spot_mask_curve(profile, index, "CC"),
        "hh": _read_spot_mask_curve(profile, index, "HH"),
    }


def read_spot(profile: PP3Profile, index: int) -> dict[str, Any] | None:
    """Read a Locallab spot's high-level parameters and masks from a PP3 profile."""
    count = get_spot_count(profile)
    if index < 0 or index >= count:
        return None

    i = str(index)
    name = profile.get("Locallab", f"Name_{i}", f"Spot {index}")
    enabled = profile.get("Locallab", f"Activ_{i}", "true") == "true"

    params: dict[str, Any] = {}
    seen_keys: set[str] = set()
    for param_name, (key_template, _enable_template, _module) in _PARAM_MAP.items():
        pp3_key = key_template.replace("{i}", i)
        if pp3_key in seen_keys:
            continue
        raw = profile.get("Locallab", pp3_key, "")
        if raw:
            try:
                val = float(raw)
                if val != 0.0:
                    seen_keys.add(pp3_key)
                    params[param_name] = int(val) if val == int(val) else val
            except ValueError:
                seen_keys.add(pp3_key)
                params[param_name] = raw

    # Check active HSL curves
    if profile.get("Locallab", f"Curvactiv_{i}", "false") == "true":
        for param_name, key_template in _HSL_CURVE_PARAMS.items():
            raw_curve = profile.get("Locallab", key_template.replace("{i}", i), "")
            pts = _parse_flat_curve_points(raw_curve)
            if pts and any(abs(y - 0.5) > 1e-3 for _, y in pts):
                params[param_name] = raw_curve

    ll_curve = _read_spot_mask_curve(profile, index, "LL")
    cc_curve = _read_spot_mask_curve(profile, index, "CC")
    hh_curve = _read_spot_mask_curve(profile, index, "HH")

    lum_range = parse_curve_to_range(ll_curve) if ll_curve else None
    chroma_range = parse_curve_to_range(cc_curve) if cc_curve else None
    hue_range = parse_hue_curve_to_range(hh_curve) if hh_curve else None
    spatial_mask = _read_spatial_mask(profile, index)

    adj_type = _detect_adjustment_type_from_range(lum_range)

    return {
        "index": index,
        "name": name,
        "type": adj_type,
        "luminance_range": lum_range,
        "chroma_range": chroma_range,
        "hue_range": hue_range,
        "spatial_mask": spatial_mask,
        "parameters": params,
        "enabled": enabled,
    }


def _detect_adjustment_type_from_range(lum_range: dict[str, int] | None) -> str:
    if lum_range is None:
        return "custom"
    lo = lum_range.get("lower", 0)
    hi = lum_range.get("upper", 100)
    for name, preset in _LUMINANCE_RANGES.items():
        if abs(lo - preset["lower"]) <= 5 and abs(hi - preset["upper"]) <= 5:
            return name
    return "custom"


def parse_curve_to_range(curve_str: str) -> dict[str, int] | None:
    """Parse an RT 5.13 FlatCurve mask string back to a 0-100 range.

    Extracts the range where the curve is active (``y <= 0.65``, since ``y=0``
    is active in RT 5.13).
    """
    points = _parse_flat_curve_points(curve_str)
    if not points:
        return None

    active_x = [x for x, y in points if y <= 0.65]
    if not active_x:
        return {"lower": 0, "upper": 100}

    return {
        "lower": int(round(min(active_x) * 100)),
        "upper": int(round(max(active_x) * 100)),
    }


def parse_hue_curve_to_range(curve_str: str) -> dict[str, int] | None:
    """Parse an RT 5.13 ``HHmask*Curve_`` back to an approximate HSV degree range."""
    points = _parse_flat_curve_points(curve_str)
    if not points:
        return None

    active = [(x, y) for x, y in points if y <= 0.65]
    if not active:
        return {"lower": 0, "upper": 360}
    if len(active) == len(points):
        return {"lower": 0, "upper": 360}

    # Find largest gap between consecutive active points around [0, 1)
    xs = sorted(x % 1.0 for x, _ in active)
    if len(xs) == 1:
        deg = int(round(_rt_hue_to_hsv_deg(xs[0])))
        return {"lower": deg, "upper": deg}

    max_gap = -1.0
    gap_end_idx = 0
    for idx in range(len(xs)):
        nxt = xs[(idx + 1) % len(xs)]
        cur = xs[idx]
        gap = (nxt - cur) % 1.0
        if gap > max_gap:
            max_gap = gap
            gap_end_idx = (idx + 1) % len(xs)

    start_x = xs[gap_end_idx]
    end_x = xs[(gap_end_idx - 1) % len(xs)]
    return {
        "lower": int(round(_rt_hue_to_hsv_deg(start_x))) % 360,
        "upper": int(round(_rt_hue_to_hsv_deg(end_x))) % 360,
    }


def remove_spot(profile: PP3Profile, index: int) -> bool:
    """Remove a Locallab spot from a PP3 profile and re-index remaining spots.

    Cleanly deletes removed spot keys from ``[Locallab]`` rather than leaving
    empty ``Key_i=""`` entries.
    """
    count = get_spot_count(profile)
    if index < 0 or index >= count:
        return False

    # Collect all indexed keys in [Locallab] grouped by spot index
    by_index: dict[int, dict[str, str]] = {}
    for key in list(profile.keys("Locallab")):
        match = _SPOT_KEY_PATTERN.match(key)
        if match:
            prefix, idx_str = match.group(1), match.group(2)
            idx_num = int(idx_str)
            by_index.setdefault(idx_num, {})[prefix] = profile.get("Locallab", key, "")
            profile.remove_key("Locallab", key)

    if count == 1:
        profile.set("Locallab", "Enabled", "false")
        profile.set("Locallab", "Spots", "0")
        profile.set("Locallab", "Selspot", "0")
        return True

    # Re-write surviving spots with contiguous 0..count-2 indices
    new_idx = 0
    for old_idx in range(count):
        if old_idx == index:
            continue
        for prefix, val in by_index.get(old_idx, {}).items():
            if prefix == "Name_" and val == f"Spot {old_idx}":
                val = f"Spot {new_idx}"
            profile.set("Locallab", f"{prefix}{new_idx}", val)
        new_idx += 1

    profile.set("Locallab", "Enabled", "true")
    profile.set("Locallab", "Spots", str(count - 1))
    try:
        sel = int(profile.get("Locallab", "Selspot", "0"))
    except ValueError:
        sel = 0
    if sel >= count - 1:
        profile.set("Locallab", "Selspot", str(max(0, count - 2)))

    return True


def update_spot(
    profile: PP3Profile,
    index: int,
    parameters: dict[str, Any] | None = None,
    luminance_range: dict[str, int] | None = None,
    strength: int | None = None,
    enabled: bool | None = None,
    *,
    chroma_range: dict[str, int] | None = None,
    hue_range: dict[str, int] | None = None,
) -> bool:
    """Update an existing Locallab spot's parameters and/or masks."""
    count = get_spot_count(profile)
    if index < 0 or index >= count:
        return False

    i = str(index)

    if enabled is not None:
        profile.set("Locallab", f"Activ_{i}", "true" if enabled else "false")

    has_existing_mask = any(
        profile.get("Locallab", ena_t.replace("{i}", i), "false") == "true"
        for ena_t, *_rest in _MODULE_MASK_KEYS.values()
    )
    has_any_mask = has_existing_mask or any(r is not None for r in (luminance_range, chroma_range, hue_range))

    spot_keys: dict[str, str] = {}
    if parameters is not None:
        effective_strength = strength if strength is not None else 100
        try:
            scope = int(float(profile.get("Locallab", f"Colorscope_{i}", "100")))
        except ValueError:
            scope = 100
        if profile.get("Locallab", f"SpotMethod_{i}", "full") == "full":
            scope = 100
        _apply_parameters_to_spot(
            spot_keys,
            index,
            parameters,
            effective_strength,
            color_scope=scope,
            has_tonal_color_mask=has_any_mask,
        )
        for key, value in spot_keys.items():
            profile.set("Locallab", key, value)

    if luminance_range is not None or chroma_range is not None or hue_range is not None:
        # Collect all currently enabled modules on the spot
        enabled_modules: set[str] = set()
        for mod in _MODULE_MASK_KEYS:
            enable_flag_key = {
                "exposure": f"Expexpose_{i}",
                "color": f"Expcolor_{i}",
                "shadhigh": f"Expshadhigh_{i}",
                "vibrance": f"Expvibrance_{i}",
            }[mod]
            if profile.get("Locallab", enable_flag_key, "false") == "true":
                enabled_modules.add(mod)

        # Preserve any existing ranges not overridden in this call
        existing = read_spot(profile, index)
        eff_lum = (
            luminance_range
            if luminance_range is not None
            else (existing["luminance_range"] if existing else None)
        )
        eff_chr = chroma_range if chroma_range is not None else (existing["chroma_range"] if existing else None)
        eff_hue = hue_range if hue_range is not None else (existing["hue_range"] if existing else None)

        mask_updates: dict[str, str] = {}
        _apply_tonal_color_masks(
            mask_updates,
            index,
            enabled_modules,
            luminance_range=eff_lum,
            chroma_range=eff_chr,
            hue_range=eff_hue,
        )
        for key, value in mask_updates.items():
            profile.set("Locallab", key, value)

    return True


# ---------------------------------------------------------------------------
# Mask preview rendering (spatial + luminance + chroma + hue + color_scope)
# ---------------------------------------------------------------------------


def _rgb_to_lab_lch_hsv(r: int, g: int, b: int) -> tuple[float, float, float]:
    """Compute approximate perceptual lightness (0-100), chroma (0-100), and HSV hue (0-360)."""
    rf, gf, bf = r / 255.0, g / 255.0, b / 255.0
    h, s, v = colorsys.rgb_to_hsv(rf, gf, bf)
    # Perceptual lightness L* approximation from Rec.709 Y
    y_lin = 0.2126 * (rf**2.2) + 0.7152 * (gf**2.2) + 0.0722 * (bf**2.2)
    l_star = 116.0 * (y_lin ** (1.0 / 3.0)) - 16.0 if y_lin > 0.008856 else 903.3 * y_lin
    l_star = _clamp(l_star, 0.0, 100.0)
    # Perceptual chroma scaled ~0-100
    chroma = _clamp(s * v * 100.0, 0.0, 100.0)
    return l_star, chroma, h * 360.0


def render_spot_mask_preview(
    image_path: Path,
    spot_info: dict[str, Any],
    max_width: int = 600,
    overlay: bool = True,
    curves: dict[str, str | None] | None = None,
) -> bytes:
    """Render a preview JPEG visualizing a spot's combined spatial + tonal/color mask.

    When ``overlay=True``, draws a translucent rubylith/cyan-green darkroom mask
    overlay on top of the source image (included areas bright & tinted cyan-green,
    excluded areas dimmed & tinted crimson, plus a crisp outline of the spatial
    ellipse/rectangle). When ``overlay=False``, renders a pure grayscale mask
    (white = 100% included, black = 0% excluded).
    """
    from PIL import Image, ImageDraw, ImageOps

    with Image.open(image_path) as file_img:
        img: Image.Image = ImageOps.exif_transpose(file_img) or file_img
        img = img.convert("RGB")
        w, h = img.size
        if max(w, h) > max_width:
            scale = max_width / max(w, h)
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)

    w, h = img.size
    get_pixels = getattr(img, "get_flattened_data", img.getdata)
    src_pixels: list[tuple[int, int, int]] = list(get_pixels())

    spatial = spot_info.get("spatial_mask")
    resolved_curves = curves if curves is not None else spot_info.get("_curves", {})
    ll_curve = resolved_curves.get("ll")
    cc_curve = resolved_curves.get("cc")
    hh_curve = resolved_curves.get("hh")

    # Fallback: synthesize curves from range dicts if _curves absent
    if ll_curve is None and spot_info.get("luminance_range") is not None:
        lr = spot_info["luminance_range"]
        ll_curve = luminance_range_to_curve(
            lr.get("lower", 0), lr.get("upper", 100), lr.get("lower_transition", 15), lr.get("upper_transition", 15)
        )
    if cc_curve is None and spot_info.get("chroma_range") is not None:
        cr = spot_info["chroma_range"]
        cc_curve = chroma_range_to_curve(
            cr.get("lower", 0), cr.get("upper", 100), cr.get("lower_transition", 15), cr.get("upper_transition", 15)
        )
    if hh_curve is None and spot_info.get("hue_range") is not None:
        hr = spot_info["hue_range"]
        hh_curve = hue_range_to_curve(
            hr.get("lower", 0), hr.get("upper", 360), hr.get("lower_transition", 15), hr.get("upper_transition", 15)
        )

    # Normalize curve min_y so multi-mask active_y (e.g. 0.5) maps to weight 1.0
    def curve_weight(curve_str: str | None, x_val: float) -> float:
        if curve_str is None:
            return 1.0
        pts = _parse_flat_curve_points(curve_str)
        if not pts:
            return 1.0
        min_y = min(y for _, y in pts)
        if min_y >= 0.99:
            return 1.0
        y = evaluate_flat_curve(curve_str, x_val)
        return _clamp((1.0 - y) / (1.0 - min_y), 0.0, 1.0)

    # Reference color at spatial center for color_scope / deltaE estimation
    ref_lab: tuple[float, float, float] | None = None
    use_delta_e = False
    color_scope = 100
    if spatial is not None:
        cx = float(spatial["center_x"])
        cy = float(spatial["center_y"])
        rx = max(1e-4, float(spatial["radius_x"]))
        ry = max(1e-4, float(spatial["radius_y"]))
        shape = spatial["shape"]
        transit_frac = _clamp(float(spatial.get("transition", 60)) / 100.0, 0.05, 1.0)
        color_scope = int(spatial.get("color_scope", 30))
        use_delta_e = bool(spatial.get("delta_e", color_scope < 100)) and color_scope < 100

        if use_delta_e:
            px = min(w - 1, max(0, int(round(cx * (w - 1)))))
            py = min(h - 1, max(0, int(round(cy * (h - 1)))))
            r0, g0, b0 = src_pixels[py * w + px]
            l0, c0, h0 = _rgb_to_lab_lch_hsv(r0, g0, b0)
            a0 = c0 * math.cos(math.radians(h0))
            b_0 = c0 * math.sin(math.radians(h0))
            ref_lab = (l0, a0, b_0)

    weights: list[float] = []
    for y_px in range(h):
        yn = (y_px + 0.5) / h
        for x_px in range(w):
            xn = (x_px + 0.5) / w

            # 1. Spatial weight
            w_sp = 1.0
            if spatial is not None:
                dx = abs(xn - cx) / rx
                dy = abs(yn - cy) / ry
                dist = math.hypot(dx, dy) if shape == "ellipse" else max(dx, dy)
                inner = max(0.0, 1.0 - transit_frac * 0.5)
                outer = 1.0 + transit_frac * 0.5
                if dist <= inner:
                    w_sp = 1.0
                elif dist >= outer:
                    w_sp = 0.0
                else:
                    t = (dist - inner) / max(1e-6, outer - inner)
                    w_sp = 0.5 * (1.0 + math.cos(math.pi * t))

            if w_sp <= 1e-3:
                weights.append(0.0)
                continue

            r, g, b = src_pixels[y_px * w + x_px]
            l_star, chroma, hsv_deg = _rgb_to_lab_lch_hsv(r, g, b)

            # 2. Color scope deltaE weight
            w_de = 1.0
            if use_delta_e and ref_lab is not None:
                a_p = chroma * math.cos(math.radians(hsv_deg))
                b_p = chroma * math.sin(math.radians(hsv_deg))
                de = math.sqrt((l_star - ref_lab[0]) ** 2 + (a_p - ref_lab[1]) ** 2 + (b_p - ref_lab[2]) ** 2)
                threshold = max(5.0, float(color_scope) * 1.1)
                if de > threshold:
                    w_de = max(0.0, math.exp(-((de - threshold) / max(8.0, threshold * 0.4)) ** 2))

            # 3. Tonal & color mask weights
            w_ll = curve_weight(ll_curve, l_star / 100.0)
            w_cc = curve_weight(cc_curve, chroma / 100.0)
            w_hh = curve_weight(hh_curve, _hsv_deg_to_rt_hue(hsv_deg))

            weights.append(_clamp(w_sp * w_de * w_ll * w_cc * w_hh, 0.0, 1.0))

    if not overlay:
        mask_img = Image.new("L", (w, h))
        mask_img.putdata([int(round(wt * 255.0)) for wt in weights])
        buf = io.BytesIO()
        mask_img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    # Build translucent overlay: included = vivid natural + subtle cyan highlight;
    # excluded = darkened rubylith crimson tint.
    out_pixels: list[tuple[int, int, int]] = []
    for (r, g, b), wt in zip(src_pixels, weights, strict=False):
        if wt >= 0.01:
            # Blend excluded component with dark crimson, included with natural + light cyan glow
            ex_r = int(r * 0.35 + 140 * 0.25)
            ex_g = int(g * 0.20)
            ex_b = int(b * 0.25)
            in_r = r
            in_g = min(255, int(g * 0.92 + 255 * 0.08))
            in_b = min(255, int(b * 0.92 + 255 * 0.08))
            out_pixels.append(
                (
                    int(ex_r + (in_r - ex_r) * wt),
                    int(ex_g + (in_g - ex_g) * wt),
                    int(ex_b + (in_b - ex_b) * wt),
                )
            )
        else:
            out_pixels.append((int(r * 0.35 + 140 * 0.25), int(g * 0.20), int(b * 0.25)))

    out_img = Image.new("RGB", (w, h))
    out_img.putdata(out_pixels)

    # Draw spatial boundary outline if spatial mask is active
    if spatial is not None:
        draw = ImageDraw.Draw(out_img)
        x0 = (float(spatial["center_x"]) - float(spatial["radius_x"])) * w
        y0 = (float(spatial["center_y"]) - float(spatial["radius_y"])) * h
        x1 = (float(spatial["center_x"]) + float(spatial["radius_x"])) * w
        y1 = (float(spatial["center_y"]) + float(spatial["radius_y"])) * h
        if spatial["shape"] == "rectangle":
            draw.rectangle([x0, y0, x1, y1], outline=(0, 240, 220), width=2)
        else:
            draw.ellipse([x0, y0, x1, y1], outline=(0, 240, 220), width=2)

    buf = io.BytesIO()
    out_img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Preset definitions
# ---------------------------------------------------------------------------

_PRESETS: dict[str, dict[str, Any]] = {
    "shadow_recovery": {
        "description": "Lift shadows with gentle noise reduction",
        "spots": [
            {
                "type": "shadows",
                "name": "Shadow recovery",
                "parameters": {"exposure": 0.5, "contrast": 10, "denoise_luma": 5},
            },
        ],
    },
    "highlight_protection": {
        "description": "Compress highlights and reduce saturation to prevent blow-outs",
        "spots": [
            {
                "type": "highlights",
                "name": "Highlight protection",
                "parameters": {"exposure": -0.3, "saturation": -10, "highlight_compression": 40},
            },
        ],
    },
    "split_tone_warm_cool": {
        "description": "Warm shadows and cool highlights for cinematic look",
        "spots": [
            {
                "type": "shadows",
                "name": "Warm shadows",
                "parameters": {"white_balance_shift": 300},
            },
            {
                "type": "highlights",
                "name": "Cool highlights",
                "parameters": {"white_balance_shift": -200},
            },
        ],
    },
    "midtone_contrast": {
        "description": "Add contrast and clarity to midtones",
        "spots": [
            {
                "type": "midtones",
                "name": "Midtone contrast",
                "parameters": {"contrast": 25, "sharpening": 15},
            },
        ],
    },
    "shadow_desaturation": {
        "description": "Desaturate shadows to reduce color noise in dark areas",
        "spots": [
            {
                "type": "shadows",
                "name": "Shadow desaturation",
                "parameters": {"saturation": -30},
            },
        ],
    },
    "amoled_optimize": {
        "description": "Deep blacks and vibrant midtones for AMOLED displays",
        "spots": [
            {
                "type": "shadows",
                "name": "Deep blacks",
                "parameters": {"black": 100, "contrast": 10},
            },
            {
                "type": "midtones",
                "name": "Vibrant midtones",
                "parameters": {"saturation": 10, "contrast": 5},
            },
        ],
    },
    "hdr_natural": {
        "description": "Natural HDR look: lift shadows, boost midtones, compress highlights",
        "spots": [
            {
                "type": "shadows",
                "name": "HDR shadow lift",
                "parameters": {"exposure": 0.5, "denoise_luma": 5},
            },
            {
                "type": "midtones",
                "name": "HDR midtone boost",
                "parameters": {"contrast": 15, "saturation": 5},
            },
            {
                "type": "highlights",
                "name": "HDR highlight compress",
                "parameters": {"exposure": -0.3, "highlight_compression": 30},
            },
        ],
    },
}


def get_preset(name: str) -> dict[str, Any] | None:
    """Get a local adjustment preset by name."""
    return _PRESETS.get(name)


def list_presets() -> dict[str, str]:
    """List all available local adjustment presets."""
    return {name: info["description"] for name, info in _PRESETS.items()}


def apply_preset(
    profile: PP3Profile,
    preset_name: str,
    intensity: int = 50,
) -> list[int]:
    """Apply a local adjustment preset to a PP3 profile."""
    preset = _PRESETS.get(preset_name)
    if preset is None:
        msg = f"Unknown preset: {preset_name!r}. Available: {', '.join(_PRESETS)}"
        raise ValueError(msg)

    scale = intensity / 50.0
    indices: list[int] = []
    for spot_def in preset["spots"]:
        scaled_params: dict[str, Any] = {}
        for k, v in spot_def["parameters"].items():
            if isinstance(v, (int, float)):
                scaled = v * scale
                scaled_params[k] = int(scaled) if scaled == int(scaled) else scaled
            else:
                scaled_params[k] = v

        idx = add_spot(
            profile,
            adjustment_type=spot_def["type"],
            parameters=scaled_params,
            spot_name=spot_def.get("name"),
        )
        indices.append(idx)

    return indices
