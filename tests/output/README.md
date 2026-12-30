# Scientific validation figures

`uv run --no-sync pytest` regenerates these figures in temporary directories
and checks the numerical acceptance criteria. To replace the tracked references
explicitly, use `uv run --no-sync pytest --write-validation-artifacts`.
The PNG figures and their compact
NPZ/JSON data artifacts are retained so that the visual evidence can be
inspected independently. They cover:

- an independent transfer-matrix comparison for the periodic FDTD model;
- a 20 nm versus 10 nm spatial-resolution rerun;
- analytical source versus propagated incident-monitor traces and spectra;
- geometric extraction, fitting, density reconstruction, and fresh FDTD
  evaluation for linear-period and linear-`G` analytical chirps.
