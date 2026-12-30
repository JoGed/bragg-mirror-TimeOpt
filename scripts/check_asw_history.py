"""Replay the clean source-selection rule against all 100 archived ASW histories."""

import argparse
import json
from pathlib import Path

import numpy as np

from grating.asw_single_policy import update_targets


def read(path):
    return json.loads(path.read_text())


def check(root):
    rows = [r for r in read(root / "index/short-runs.json") if r["arm"] == "park"]
    if len(rows) != 100 or {r["seed"] for r in rows} != set(range(100)):
        raise ValueError("Expected all 100 ASW starts")
    limits = root / "results/r1-2-target-band-audit-2026-11-22/verification.json"
    band = read(limits)["short_target_band_hz"]
    middle = sum(band) / 2
    refreshes = 0
    history_rows = 0
    for row in rows:
        run = (root / row["raw_result"]).parent
        events = read(run / "source-events.json")
        if [event["iteration"] for event in events] != list(range(51, 411, 20)):
            raise ValueError(f"Refresh schedule differs at seed {row['seed']}")
        ledger = []
        for event in events:
            low, high = event["candidates_hz"]
            if not band[0] <= low <= middle <= high <= band[1]:
                raise ValueError(f"Selection outside the two half-bands at {run}")
            ledger = update_targets(ledger, [low, high], band=band, width_fraction=0.025)
            if ledger != [tuple(entry) for entry in event["ledger"]]:
                raise ValueError(f"Source ledger differs at {run}, evaluation {event['iteration']}")
            counts = np.asarray([count for _, count in ledger])
            np.testing.assert_array_equal(event["weights"], np.r_[0.5, 0.5 * counts / counts.sum()])
        refreshes += len(events)

        with (root / row["history"]).open() as stream:
            history = [json.loads(line) for line in stream if line.strip()]
        if len(history) != 460:
            raise ValueError(f"Incomplete history at {run}")
        for i, h in enumerate(history, 1):
            adaptive = 51 <= i <= 410
            expected = (
                i,
                "single_adapted" if adaptive else "broadband",
                "filtered" if i <= 160 else "polish",
                not adaptive or (i - 51) % 20 == 0,
                1,
            )
            actual = (h["iteration"], h["pulse"], h["stage"], h["broadband_scan_measured"], h["optimized_source_count"])
            if actual != expected:
                raise ValueError(f"Stored source or optimizer stage differs at {run}, evaluation {i}")
        history_rows += len(history)
    return {
        "starts": len(rows),
        "ledger_refreshes": refreshes,
        "weak_frequency_selections": 2 * refreshes,
        "expected_pulse_and_filter_stage_rows": history_rows,
        "checked": [
            "measured band and both halves",
            "clean ledger and mixture weights",
            "18 refreshes across two MMA stages",
            "one optimized pulse and B50/W360/B50 schedule",
            "common broadband detection rows",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = check(args.data_dir.resolve())
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Checked {receipt['ledger_refreshes']:,} refreshes across {receipt['starts']} starts.")
