"""Freeze the deblais rows of the DOTmark CPU campaign for the paper.

Run: python reports/deblais/reproduction/snapshot_dotmark_121.py RESULTS MACHINES
RESULTS holds the per-case JSON files and MACHINES the machine-JOB.txt files
written by reports/benchmarks-1.2.1/dotmark-cpu. The deblais cases ran with
release 1.2.2; the machine files of the earlier 1.2.1 jobs only give CPU models.
Writes dotmark_121_cpu.jsonl,
updates the DOTmark fields of snapshot-121.json and the checksums in
sha256-121.txt. Host names are dropped: each row keeps the CPU model.
"""
import datetime
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
results, machines = map(Path, sys.argv[1:3])
RELEASE = '1.2.2'
models, wheels, versions = {}, set(), set()
for path in sorted(machines.glob('machine-*.txt')):
    text = path.read_text()
    host = re.search(r'^host (\S+)$', text, re.M)
    model = re.search(r'^Model name:\s+(.+)$', text, re.M)
    sockets = re.search(r'^Socket\(s\):\s+(\d+)$', text, re.M)
    wheel = re.search(r'^([0-9a-f]{64})  wheel/(\S+\.whl)$', text, re.M)
    version = re.search(r'^(\d+\.\d+\.\d+) (\d+\.\d+\.\d+)$', text, re.M)
    if host and model and sockets and wheel and version:
        models[host[1]] = model[1].strip(), int(sockets[1])
        if version[1] == RELEASE:
            wheels.add(wheel.groups())
            versions.add(version.groups())
assert len(wheels) == 1 and len(versions) == 1, (wheels, versions)
(wheel_sha256, wheel_name), (release, numpy_version) = wheels.pop(), versions.pop()

rows, other = [], []
for path in sorted(results.glob('deblais-*.json')):
    r = json.loads(path.read_text())
    model, sockets = models[r['host']]
    assert r.get('version') == RELEASE, path
    assert 'EPYC 9655' in model and sockets == 2 and len(r['cpus']) == r['threads']
    if r['status'] != 'returned' or r['solver_status'] != 'optimal':
        other.append(path.stem)
        continue
    rows.append({
        'class': r['group'], 'n': r['n'], 'first': r['first'], 'second': r['second'],
        'threads': r['threads'], 'cpu': f'2 x {model}', 'cpus': r['cpus'],
        'status': r['solver_status'], 'wall_seconds': r['seconds'], 'cpu_seconds': r['cpu_seconds'],
        'peak_memory_mb': r['peak_rss_kib'] / 1024, 'cost': r['cost'], 'reported_cost': r['reported_cost'],
        'arcs': r['arcs'], 'marginal_l1': r['marginal_l1'], 'marginal_error_max': r['marginal_inf'],
        'negative_mass': r['negative_mass'], 'usable': bool(
            r['marginal_inf'] <= 5e-14 and r['negative_mass'] == 0
            and math.isclose(r['cost'], r['reported_cost'], rel_tol=1e-10, abs_tol=1e-15)),
        'timestamp': r['started'],
    })
rows.sort(key=lambda r: (r['n'], r['class'], r['first'], r['second'], r['threads']))
(ROOT / 'dotmark_121_cpu.jsonl').write_text(''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows))

meta_path = ROOT / 'snapshot-121.json'
meta = json.loads(meta_path.read_text())
meta.pop('wheel_checksum_verified_on_workstation', None)
meta.update({
    'source': 'per-case result files of the DOTmark and point-cloud runs on dual-socket AMD EPYC 9655 nodes',
    'cpu_rows': len(rows),
    'dotmark_complete': len(rows) == 4500,
    'dotmark_not_returned': other,
    'dotmark_snapshot_utc': datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat(),
    'dotmark_release': release,
    'dotmark_wheel': wheel_name,
    'dotmark_wheel_sha256': wheel_sha256,
    'numpy': numpy_version,
})
meta_path.write_text(json.dumps(meta, indent=2) + '\n')

sums = ROOT / 'sha256-121.txt'
lines = []
for line in sums.read_text().splitlines():
    name = line.split('  ', 1)[1]
    lines.append(f'{hashlib.sha256((ROOT / name).read_bytes()).hexdigest()}  {name}')
sums.write_text('\n'.join(lines) + '\n')
print(f'Froze {len(rows)} deblais rows ({len(other)} without an optimal return) from {len(models)} nodes.')
