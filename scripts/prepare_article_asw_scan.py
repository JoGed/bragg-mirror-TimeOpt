"""Recover the first ASW broadband scan and verify its archived injected pulse.

Run with the 1D solver environment and one BLAS thread. The archive
contains the selected frequencies and the injected waveform, but not the design
trace at the first rescan. Replay just the 50 preceding broadband updates.
"""

import argparse
import hashlib
import json
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from grating.asw_single_policy import SingleSourcePolicy
from grating.asw_single_source import combined_source
from grating.comparison import gaussian_component, incident_half_power_band, minimum_frequency
from grating.config import load_config
from grating.constraints import compute_autocorrelation_terms
from grating.design import initialize_density
from grating.fdtd import run_empty_reference, run_fdtd
from grating.io import git_metadata
from grating.objectives import energy_fractions
from grating.optimize import optimize_density
from grating.source import build_source_waveform


def asw_settings(method):
    """Read the recorded pulse schedule from either acquisition or release metadata."""
    if method.get("method") == "asw":
        return {
            "initial_broadband": method["initial_B"],
            "total_updates": method["evaluations"],
            "refresh": method["refresh_evaluations"],
            "width": method["gaussian_power_fwhm_fraction"],
            "source_commit": method["code_commit"],
        }
    if method.get("mode") == "power_memory":
        return method
    raise ValueError("Expected the single-pulse ASW method")


def capture(run, dest, reference=None):
    if dest.exists():
        raise FileExistsError(f"Choose a new output directory: {dest}")
    if reference is not None and not reference.is_file():
        raise FileNotFoundError(reference)
    cfg = load_config(run / "config.yaml")
    protocol = asw_settings(json.loads((run / "method.json").read_text()))
    event = json.loads((run / "source-events.json").read_text())[0]
    iteration = event["iteration"]
    source_file = run / "sources" / f"update-{iteration:03d}.npz"
    with source_file.open("rb") as stream, np.load(stream, allow_pickle=False) as z:
        injected_e, injected_h = z["e"], z["h"]
    archive = [json.loads(line) for line in (run / "progress.jsonl").read_text().splitlines()]
    if iteration != 51 or protocol["initial_broadband"] != iteration - 1:
        raise ValueError("Expected the first pulse after 50 broadband updates")
    if archive[iteration - 1]["source_sha256"] != event["sha256"]:
        raise ValueError("The event and the optimizer history identify different pulses")

    ref = run_empty_reference(cfg)
    warmup = replace(
        cfg,
        optimizer=replace(cfg.optimizer, maxeval=iteration - 1, polish_maxeval=0),
        outputs=replace(cfg.outputs, evaluate_thresholded=False),
    )
    with TemporaryDirectory(prefix="tap-asw-scan-") as tmp:
        policy = SingleSourcePolicy(
            Path(tmp),
            total=protocol["total_updates"],
            block=protocol["refresh"],
            width=protocol["width"],
        )
        prefix = optimize_density(warmup, initialize_density(cfg), ref, verbose=False, evaluator_factory=policy)
    # The returned physical density is the updated, still-filtered design used
    # at the next evaluation, hence the geometry seen by the archived B scan.
    for field in ("objective", "broadband_eta_r", "broadband_T_AC"):
        np.testing.assert_allclose(
            [r[field] for r in prefix.metrics],
            [r[field] for r in archive[: iteration - 1]],
            rtol=1e-10,
            atol=1e-12,
        )
    scan = run_fdtd(cfg, density=prefix.pre_threshold_density, reference_refl_monitor=ref.refl_monitor)
    eta = energy_fractions(scan, ref)["eta_r"]
    ac = compute_autocorrelation_terms(cfg, scan, ref, compute_gradient=False).metric
    saved = archive[iteration - 1]
    np.testing.assert_allclose([eta, ac], [saved["broadband_eta_r"], saved["broadband_T_AC"]], rtol=1e-10, atol=1e-12)
    edges = np.linspace(*incident_half_power_band(ref), 3)
    centers = [minimum_frequency(scan, ref, pair) for pair in pairwise(edges)]
    np.testing.assert_array_equal(centers, event["candidates_hz"])
    np.testing.assert_array_equal(event["weights"], [0.5, 0.25, 0.25])
    np.testing.assert_array_equal(event["ledger"], [[f, 1] for f in centers])

    components = [cfg, *(gaussian_component(cfg, f, protocol["width"]) for f in centers)]
    references = [ref, *(run_empty_reference(c) for c in components[1:])]
    (e, h), info = combined_source(components, references, event["weights"])
    np.testing.assert_array_equal(e, injected_e)
    np.testing.assert_array_equal(h, injected_h)
    if info["sha256"] != event["sha256"]:
        raise ValueError("Reconstructed and archived E/H source hashes differ")

    # All pulse curves use the injected electric waveform. Component scales in
    # combined_source use their matched empty-reference monitor energies.
    incident_energy = np.array([r.inc_monitor @ r.inc_monitor for r in references])
    power = np.array([abs(np.fft.rfft(build_source_waveform(c)[1])) ** 2 for c in components])
    power *= (incident_energy[0] / incident_energy)[:, None]
    scale = power[0].max()
    power /= scale
    adapted_power = abs(np.fft.rfft(injected_e)) ** 2 / scale
    gaussian_terms = np.asarray(event["weights"][1:])[:, None] * power[1:]
    target_power = 0.5 * power[0] + gaussian_terms.sum(axis=0)
    frequency = np.fft.rfftfreq(len(injected_e), ref.dt)
    # Use original FFT samples only. The display range extends just beyond the
    # incident half-maximum edges, as in the article's long-grating spectrum.
    lo, hi = 242.2e12, 357.4e12
    use = (frequency >= lo - frequency[1]) & (frequency <= hi + frequency[1])
    inc = abs(np.fft.rfft(ref.inc_monitor)) ** 2
    if inc[use].min() < 1e-12 * inc.max():
        raise ValueError("Display range extends outside the supported incident spectrum")
    reflectance = abs(np.fft.rfft(scan.e_refl_monitor)[use]) ** 2 / inc[use]
    dest.mkdir(parents=True, exist_ok=False)
    curves = dict(
        frequency_hz=frequency[use],
        reflectance=reflectance,
        broadband_power=power[0, use],
        adapted_power=adapted_power[use],
        gaussian_terms=gaussian_terms[:, use],
        centers_hz=centers,
        band_divisions_hz=edges,
        xlim_hz=[lo, hi],
    )
    np.savez_compressed(dest / "scan-and-pulse.npz", **curves)
    if reference is not None:
        with np.load(reference, allow_pickle=False) as expected:
            if set(expected.files) != set(curves):
                raise ValueError("Archived and regenerated curves have different names")
            for name, values in curves.items():
                np.testing.assert_allclose(values, expected[name], rtol=1e-10, atol=1e-12, err_msg=name)
    version = git_metadata()
    paths = [run / f for f in ("config.yaml", "method.json", "source-events.json", "progress.jsonl")]
    inputs = {str(p.relative_to(run)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [*paths, source_file]}
    report = {
        "seed": cfg.design.random_seed,
        "evaluation": iteration,
        "source_evaluations": [iteration, iteration + protocol["refresh"] - 1],
        "as_run_commit": protocol["source_commit"],
        "replay_commit": version["commit"],
        "working_tree_modified": version["working_tree_modified"],
        "input_sha256": inputs,
        "capture_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "native_time_steps": cfg.grid.t_steps,
        "native_spacing_hz": float(frequency[1]),
        "verified_prefix_evaluations": len(prefix.metrics),
        "all_curves_compared": reference is not None,
        "scan_broadband_eta_r": eta,
        "scan_broadband_t_ac": ac,
        "centers_hz": centers,
        "reflectance_at_centers": np.interp(centers, frequency[use], reflectance).tolist(),
        "band_divisions_hz": edges.tolist(),
        "component_incident_energy_weights": event["weights"],
        "gaussian_relative_power_fwhm": protocol["width"],
        "injected_eh_sha256": info["sha256"],
        "power_scale": "Peak of the original injected electric source power; same for every power curve",
        "finite_record_mixture_max_abs_error_on_display_scale": float(
            np.max(abs(adapted_power[use] - target_power[use]))
        ),
        "omitted_synthesis_energy_fraction": info["omitted_source_energy_fraction"],
        "scan_origin": "Verified replay after 50 saved broadband MMA updates; purple curve from archived injected E",
    }
    (dest / "scan-verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Check all plotted arrays against this saved scan-and-pulse.npz")
    args = parser.parse_args()
    capture(args.run_dir.resolve(), args.output_dir.resolve(), args.reference)
