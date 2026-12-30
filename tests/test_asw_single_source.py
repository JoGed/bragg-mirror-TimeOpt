"""Source staggering and opt-in compatibility; no tracked artifact output."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from grating.asw_single_source import combined_source
from grating.config import load_config
from grating.fdtd import run_empty_reference
from grating.source import build_source_waveform


def test_explicit_original_samples_are_identical_to_default_solver():
    cfg = load_config("configs/statistics_reflection.yaml")
    cfg = replace(cfg, grid=replace(cfg.grid, t_steps=4000, store_every=0))
    e = build_source_waveform(cfg)[1]
    h = build_source_waveform(cfg, half_step=True)[1]
    original = run_empty_reference(cfg)
    sampled = run_empty_reference(cfg, source_samples=(e, h))
    for key in ["inc_monitor", "refl_monitor", "trans_monitor"]:
        np.testing.assert_array_equal(getattr(original, key), getattr(sampled, key))


def test_gaussian_power_synthesis_preserves_known_half_step_sign():
    cfg = load_config("configs/statistics_reflection.yaml")
    cfg = replace(cfg, source=replace(cfg.source, waveform="gaussian", fwhm_fraction=0.025))
    e = build_source_waveform(cfg)[1]
    h = build_source_waveform(cfg, half_step=True)[1]
    samples, info = combined_source([cfg], [SimpleNamespace(inc_monitor=e)], [1.0])
    # The historical Gaussian is cut at six sigma: its missing amplitude
    # is exp(-18)=1.52e-8. Do not demand impossible bitwise identity to it.
    np.testing.assert_allclose(samples[0], e, atol=5e-8, rtol=0)
    np.testing.assert_allclose(samples[1], h, atol=5e-8, rtol=0)
    assert info["omitted_source_energy_fraction"] < 1e-12


def test_component_reference_cache_does_not_thrash_after_sixteen_targets(tmp_path, monkeypatch):
    import grating.asw_single_policy as module
    from grating.asw_single_policy import SingleSourcePolicy

    cfg = load_config("configs/statistics_reflection.yaml")
    calls = []
    monkeypatch.setattr(module, "run_empty_reference", lambda c: calls.append(c.source) or object())
    policy = SingleSourcePolicy(tmp_path)
    configs = [
        replace(cfg, source=replace(cfg.source, waveform="gaussian", center_wavelength=(0.8 + 0.01 * j) * 1e-6))
        for j in range(25)
    ]
    first = [policy.reference(c, cfg, None) for c in configs]
    again = [policy.reference(c, cfg, None) for c in configs]
    assert len(calls) == 25
    assert all(x is y for x, y in zip(first, again, strict=True))
