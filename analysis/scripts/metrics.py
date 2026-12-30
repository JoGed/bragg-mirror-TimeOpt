"""Saved-spectrum diagnostics, using the existing archive definitions.

No solver imports. Prominence/half-prominence widths follow scipy.signal;
references and interpretation are in docs/SPECTRAL_DEFECT_MEASURES.md.
The source-connected half-power interval is not arbitrary interior trimming.
"""

import json

import numpy as np
import yaml
from scipy.signal import butter, find_peaks, peak_widths, sosfiltfilt


def measured_fwhm(x, power):
    """Interpolated half-power crossings of the connected lobe containing the maximum."""
    x, power = np.asarray(x, float), np.asarray(power, float)
    if x.shape != power.shape or len(x) < 3 or not np.all(np.diff(x) > 0):
        raise ValueError("Invalid source spectrum grid")
    if not np.all(np.isfinite(power)) or np.max(power) <= 0:
        raise ValueError("Source power must be finite and nonzero")
    peak = int(np.argmax(power))
    half = power[peak] / 2
    left = peak
    while left > 0 and power[left] >= half:
        left -= 1
    right = peak
    while right < len(power) - 1 and power[right] >= half:
        right += 1
    if power[left] >= half or power[right] >= half:
        raise ValueError("Source half-power lobe is truncated")
    lo = x[left] + (half - power[left]) * (x[left + 1] - x[left]) / (power[left + 1] - power[left])
    hi = x[right - 1] + (half - power[right - 1]) * (x[right] - x[right - 1]) / (
        power[right] - power[right - 1]
    )
    return float(lo), float(hi)


def smooth_spectrum(f, r, trusted, band, reference_spacing, normalized_cutoff):
    """Filter common trusted contiguous support, odd extension, fixed physical scale."""
    f, r, trusted = np.asarray(f), np.asarray(r), np.asarray(trusted, bool)
    df = float(np.median(np.diff(f)))
    if not np.allclose(np.diff(f), df, rtol=1e-10, atol=1):
        raise ValueError("Butterworth diagnostic requires the original uniform frequency grid")
    lo = max(0, np.searchsorted(f, band[0], side="right") - 1)
    hi = min(len(f) - 1, np.searchsorted(f, band[1], side="left"))
    if not np.all(trusted[lo : hi + 1]) or not np.all(np.isfinite(r[lo : hi + 1])):
        raise ValueError("Band not covered by contiguous trusted input")
    while lo > 0 and trusted[lo - 1] and np.isfinite(r[lo - 1]):
        lo -= 1
    while hi < len(f) - 1 and trusted[hi + 1] and np.isfinite(r[hi + 1]):
        hi += 1
    # Wn / (2*df) is fixed in cycles/Hz, not fixed in bins under mesh/record changes.
    wn = normalized_cutoff * df / reference_spacing
    if not 0 < wn < 1:
        raise ValueError("Physical filter cutoff outside digital Nyquist range")
    x, y = f[lo : hi + 1], r[lo : hi + 1]
    sos = butter(4, wn, output="sos")
    padlen = min(round(15 * reference_spacing / df), len(y) - 2)
    if padlen < 1:
        raise ValueError("Insufficient trusted samples for filter edge treatment")
    smooth = sosfiltfilt(sos, y, padtype="odd", padlen=padlen)
    return (
        x,
        y,
        smooth,
        {
            "actual_Wn": wn,
            "padlen": padlen,
            "trusted_low_hz": float(x[0]),
            "trusted_high_hz": float(x[-1]),
            "physical_cutoff_cycles_per_thz": normalized_cutoff / (2 * reference_spacing) * 1e12,
            "outside_unit_interval_samples": int(np.sum((smooth < 0) | (smooth > 1))),
        },
    )


def fraction_below(f, r, threshold):
    left, right = r[:-1], r[1:]
    portion = np.zeros_like(left)
    portion[(left < threshold) & (right < threshold)] = 1
    cross = (left < threshold) != (right < threshold)
    ratio = (threshold - left[cross]) / (right[cross] - left[cross])
    portion[cross] = np.where(left[cross] < threshold, ratio, 1 - ratio)
    return float(np.sum(np.diff(f) * portion) / (f[-1] - f[0]))


def spectrum_diagnostics(result, variant, band_name="nominal"):
    summary = json.loads((result / "summary.json").read_text())
    m = summary["evaluations"][variant]["metrics"]
    metadata = yaml.safe_load((result / "run.yaml").read_text())
    cfg = metadata["config"]
    center = metadata["derived"]["source_f0_hz"]
    with np.load(result / variant / "reflectance_frequency.npz", allow_pickle=False) as s:
        f, r = s["frequency_hz"], s["reflectance_f"]
        trusted = s["trusted_incident_mask"].astype(bool)
        measured = measured_fwhm(
            s["incident_monitor_frequency_hz"], s["incident_monitor_fft_power"]
        )
    lo, hi = (
        (
            center * (1 - cfg["source"]["fwhm_fraction"] / 2),
            center * (1 + cfg["source"]["fwhm_fraction"] / 2),
        )
        if band_name == "nominal"
        else measured
    )
    inside = (f >= lo) & (f <= hi)
    indexes = np.flatnonzero(inside)
    if not len(indexes) or not np.all(trusted[indexes]) or not np.all(np.isfinite(r[indexes])):
        raise ValueError("Prescribed band lacks trusted native samples")
    brackets = np.r_[max(indexes[0] - 1, 0), indexes, min(indexes[-1] + 1, len(f) - 1)]
    if f[0] > lo or f[-1] < hi or not np.all(trusted[brackets]):
        raise ValueError("Band interpolation brackets unsupported")
    ff = np.r_[lo, f[(f > lo) & (f < hi)], hi]
    rr = np.interp(ff, f, r)
    df = float(np.median(np.diff(f)))
    dt = metadata["derived"]["dt_s"]
    resolution = 1 / (cfg["grid"]["t_steps"] * dt)
    # Find local minima on native bins; both prominence bases must lie strictly
    # inside the prescribed band. Interpolation only locates half-prominence
    # crossings and never supplies independent resolution.
    fx, rx = f[inside], r[inside]
    peaks, props = find_peaks(-rx, prominence=0)
    widths = peak_widths(
        -rx,
        peaks,
        rel_height=0.5,
        prominence_data=(props["prominences"], props["left_bases"], props["right_bases"]),
    )
    features = []
    for j, index in enumerate(peaks):
        if props["left_bases"][j] == 0 or props["right_bases"][j] == len(rx) - 1:
            continue
        width = (widths[3][j] - widths[2][j]) * df
        depth = float(props["prominences"][j])
        shoulder = float(rx[index] + depth)
        features.append(
            {
                "frequency_hz": float(fx[index]),
                "minimum_R": float(rx[index]),
                "prominence": depth,
                "shoulder_R": shoulder,
                "relative_drop": depth / shoulder if shoulder > 0 else None,
                "half_prominence_width_hz": float(width),
                "width_fraction_of_band": float(width / (hi - lo)),
                "independent_intervals": float(width / resolution),
                "qualifies": bool(depth >= 0.1 and width < 0.1 * (hi - lo)),
            }
        )
    native_index = int(indexes[np.argmin(r[inside])])
    metrics = {
        "eta_r": m["eta_r"],
        "T_AC": m["T_AC"],
        "sampled_minimum_R": float(r[native_index]),
        "minimum_frequency_hz": float(f[native_index]),
        "minimum_distance_to_edge_intervals": float(
            min(f[native_index] - lo, hi - f[native_index]) / resolution
        ),
        "fraction_below_0p8": fraction_below(ff, rr, 0.8),
        "fraction_below_0p95": fraction_below(ff, rr, 0.95),
        "band_lo_hz": float(lo),
        "band_hi_hz": float(hi),
        "native_df_hz": df,
        "independent_resolution_hz": resolution,
        "frequency_averaged_R": float(np.trapezoid(rr, ff) / (hi - lo)),
        "diagnostic_notch_count": sum(d["qualifies"] for d in features),
        "five_interval_notch_count": sum(
            d["qualifies"] and d["independent_intervals"] >= 5 for d in features
        ),
        "maximum_narrow_prominence": max(
            [d["prominence"] for d in features if d["width_fraction_of_band"] < 0.1] or [0.0]
        ),
    }
    smoothing = []
    reference_df = (center * cfg["source"]["center_wavelength"]) / (0.95 * 20e-9 * 25000)
    for cutoff in [0.025, 0.05, 0.1]:
        sx, sy, sm, settings = smooth_spectrum(f, r, trusted, (lo, hi), reference_df, cutoff)
        residual = np.interp(ff, sx, sy - sm)
        metrics[f"RMS_smoothing_{cutoff}"] = float(
            np.sqrt(np.trapezoid(residual**2, ff) / (hi - lo))
        )
        smoothing.append(dict(reference_Wn=cutoff, **settings))
    curve = [
        {"threshold": float(x), "fraction_below": fraction_below(ff, rr, x)}
        for x in np.linspace(0, 1, 101)
    ]
    return metrics, {"features": features, "coverage_curve": curve, "smoothing": smoothing}
