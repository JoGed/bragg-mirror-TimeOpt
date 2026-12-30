"""Plot helpers used in the TAP revision, extracted verbatim from render_compact_review.py."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


class Inputs:
    def __init__(self):
        self.hashes = {}

    def path(self, path):
        path = Path(path).resolve()
        self.hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    def json(self, path):
        return json.loads(self.path(path).read_text())

    def csv(self, path):
        return pd.read_csv(self.path(path))

    def npz(self, path):
        with np.load(self.path(path), allow_pickle=False) as d:
            return {k: d[k] for k in d.files}
