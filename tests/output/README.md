# Scientific validation figures

The figures compare FDTD with the transfer-matrix method, 20 and 10 nm
meshes, incident pulses and reconstructed chirped gratings. The corresponding
data are stored in NPZ and JSON files.

With the [test dependencies](../../REPRODUCING.md#running-the-1d-simulations) installed,
`uv run --no-sync pytest` writes to temporary directories. Use
`--write-validation-artifacts` only to replace these references.
