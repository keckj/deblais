"""The lazy exact solver of POT with its default limit of pivots.

    python default_limit.py WRITER > default_limit.jsonl

WRITER is the program built from instance.cpp. Solves instance 0 of each
family at each size of run.py with ot.solve_sample(..., lazy=True) and no
max_iter, and prints one JSON record per instance: the status that POT
returns and the cost that it reports. No time is measured.
"""
import json
import os
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import ot

writer = sys.argv[1]
for n in (1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000):
    for family in ('shared', 'distinct'):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'instance.bin')
            written = subprocess.run([writer, str(n), '0', family, path], check=True, capture_output=True, text=True).stdout
            data = np.fromfile(path, dtype=np.float64)
        assert data.size == 6 * n, written
        x = np.ascontiguousarray(data[:2 * n].reshape(n, 2))
        y = np.ascontiguousarray(data[2 * n:4 * n].reshape(n, 2))
        a, b = data[4 * n:5 * n].copy(), data[5 * n:].copy()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = ot.solve_sample(x, y, a, b, metric='sqeuclidean', lazy=True)
        print(json.dumps(dict(pot=ot.__version__, family=family, n=n, seed=0, instance=written.split('instance=')[1].split()[0],
                              pot_status=str(result.status), cost=float(result.value),
                              warnings=sorted({str(w.message) for w in caught}))), flush=True)
