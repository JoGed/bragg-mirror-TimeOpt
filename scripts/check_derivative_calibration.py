"""Recompute the derivative weight from the fifteen archived calibration runs."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

SEEDS = (95, 92, 29)
BETAS = (0.0001, 0.0003, 0.001, 0.003, 0.01)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def eta_r(result):
    summary = read(result / "summary.json")
    return summary["evaluations"]["pre_threshold"]["metrics"]["eta_r"]


def check(root):
    rows = read(root / "index/short-runs.json")
    controls = {r["seed"]: r for r in rows if r["arm"] == "energy" and r["seed"] in SEEDS}
    calibration = root / "output/publication/comparison/derivative-penalty/jobs/calibration"
    norm = read(calibration / "normalization/attempt-0001/normalization.json")
    saved = read(calibration / "select/attempt-0001/selection.json")
    starts = {s["seed"]: s for s in norm["starts"]}
    if set(starts) != set(SEEDS) or len(norm["starts"]) != 3:
        raise ValueError("Calibration seeds differ from the three reported starts")
    scale = median(s["D_R"] for s in starts.values())
    if not np.isfinite(scale) or scale <= 0 or scale != norm["scale"]:
        raise ValueError("Inconsistent scale at the filtered initial designs")
    if len(saved["all_candidates"]) != len(BETAS) or saved["target"] != 0.01:
        raise ValueError("Unexpected calibration grid or loss target")

    rows = []
    for level, beta in enumerate(BETAS):
        kappa = beta / scale
        losses = []
        for seed in SEEDS:
            case = f"seed-{seed:03d}/attempt-0001"
            control = controls[seed]
            trial = calibration / f"derivative-{level}" / case
            pairing = read(trial / "pairing.json")
            expected = starts[seed]["initial_density_sha256"]
            if pairing["seed"] != seed or not (
                pairing["raw_density_sha256"] == control["initial_raw_density_sha256"] == expected
            ):
                raise ValueError(f"Unmatched calibration start in {trial}")
            with (trial / "run/progress.jsonl").open(encoding="utf-8") as history:
                first = json.loads(next(history))
            if first["iteration"] != 1 or first["filter_radius_cells"] != 2.001:
                raise ValueError("Missing filtered initial evaluation")
            np.testing.assert_equal(first["comparison_band_hz"], norm["band_hz"])
            np.testing.assert_equal(first["D_R"], starts[seed]["D_R"])
            np.testing.assert_equal(read(trial / "run/method.json")["coefficient"], kappa)
            losses.append(eta_r(root / control["raw_result"]) - eta_r(trial / "run/result"))
        mean = float(np.mean(losses))
        rows.append(
            dict(
                level=level, beta=beta, kappa=kappa, costs=losses, mean_cost=mean, distance_from_target=abs(mean - 0.01)
            )
        )
        np.testing.assert_equal(rows[-1], saved["all_candidates"][level])
    chosen = min(rows, key=lambda row: (row["distance_from_target"], row["kappa"]))
    np.testing.assert_equal(chosen, saved["selected"])
    return {"seeds": SEEDS, "scale": scale, "all_candidates": rows, "selected": chosen}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.data_dir), indent=2))
