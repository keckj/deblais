"""Freeze the DOTmark CPU campaign for the paper.

Run: python reports/deblais/reproduction/snapshot_dotmark.py RESULTS MACHINES REVISIONS
RESULTS holds the per-case JSON files of the campaign (dotmark-cpu/campaign.py),
MACHINES the machine-JOB.txt files of its jobs and REVISIONS the
bin/revisions.txt written by dotmark-cpu/build.sh. One job per DOTmark class ran
every program on the pairs of that class. Writes dotmark_cpu.jsonl (deblais) and
dotmark_solvers.jsonl (the other CPU solvers, every outcome), updates the
DOTmark fields of snapshot.json and the checksums in sha256.txt. Every scheduled case
must have exactly one result, and all four files are prepared in memory before any
of them is replaced; performance.py then checks statuses and usability. Each machine
log recorded the SHA-256 of its wheel and the result of comparing each installed member
under deblais/ byte for byte with the wheel; a log is accepted only if at least one
member was compared and all matched. Result records identify the execution node, not
the job. Host names are shortened to node-cNN or node-fNN: the cluster name is removed
and the node index kept, one label per physical node; each row also gives the CPU
model. The checks use assert statements, so the script refuses to run under python -O.
"""
import datetime
import hashlib
import json
import math
import re
import sys
from pathlib import Path

if not __debug__:
    sys.exit('snapshot_dotmark.py validates the campaign with assert statements: run it without -O')
ROOT = Path(__file__).resolve().parent
results, machines, revisions = map(Path, sys.argv[1:4])
RELEASE = '1.2.3'
# The SHA-256 that PyPI lists for the deblais 1.2.3 wheel for CPython 3.13 on manylinux x86-64.
PYPI_SHA256 = 'ac33b835288cbf96b710deadb588544699b116df651b71af49d2695065e02c5e'
models, wheels, versions, jobs = {}, set(), set(), {}
# The scheduled cases: deblais on the 45 pairs of every class at every side, the other
# programs on those pairs at side 32 and on pair 1001-1002 at the larger sides.
CLASSES = ('CauchyDensity', 'ClassicImages', 'GRFmoderate', 'GRFrough', 'GRFsmooth',
           'LogGRF', 'LogitGRF', 'MicroscopyImages', 'Shapes', 'WhiteNoise')
PAIRS = [(a, b) for a in range(1001, 1011) for b in range(a + 1, 1011)]
SIDES = (32, 64, 128, 256, 512)
SCHEDULED = {c + (t,) for c in ((g, n, a, b) for g in CLASSES for n in SIDES for a, b in PAIRS) for t in (1, 16)}
OTHERS = {k for k in SCHEDULED if k[1] == 32 or k[2:4] == (1001, 1002)}


def node(host):
    # node-cNN or node-fNN: the cluster name removed, the node index kept.
    match = re.fullmatch(r'[a-z0-9]+-([cf])(\d{1,2})', host)
    assert match, 'unexpected host name'
    return f'node-{match[1]}{int(match[2]):02d}'


for path in sorted(machines.glob('machine-*.txt')):
    text = path.read_text()
    host = re.search(r'^host (\S+)$', text, re.M)
    model = re.search(r'^Model name:\s+(.+)$', text, re.M)
    sockets = re.search(r'^Socket\(s\):\s+(\d+)$', text, re.M)
    wheel = re.search(r'^([0-9a-f]{64})  wheel/(\S+\.whl)$', text, re.M)
    version = re.search(r'^(\d+\.\d+\.\d+) (\d+\.\d+\.\d+)$', text, re.M)
    installed = re.search(r'^installed (\d+) files identical to the wheel: True$', text, re.M)
    assert host and model and sockets and wheel and version and installed, path.name
    assert int(installed[1]) > 0, f'{path.name}: no wheel member was compared'
    models[host[1]] = model[1].strip(), int(sockets[1])
    wheels.add(wheel.groups())
    versions.add(version.groups())
    jobs[path.stem.split('-', 1)[1]] = node(host[1])
assert len(wheels) == 1 and len(versions) == 1 and next(iter(versions))[0] == RELEASE, (wheels, versions)
(wheel_sha256, wheel_name), (release, numpy_version) = wheels.pop(), versions.pop()
assert wheel_sha256 == PYPI_SHA256, 'the installed wheel is not the published one'
assert len({node(h) for h in models}) == len(models), 'two hosts share a node label'


def common(r):
    model, sockets = models[r['host']]
    assert 'EPYC 9655' in model and sockets == 2
    return {'class': r['group'], 'n': r['n'], 'first': r['first'], 'second': r['second'],
            'threads': r['threads'], 'cpu': f'2 x {model}', 'node': node(r['host']), 'cpus': r.get('cpus'),
            'timestamp': r.get('started')}


def case(r):
    return r['group'], r['n'], r['first'], r['second'], r['threads']


def complete(found, expected, label):
    # Exactly one result for every scheduled case, and nothing else.
    assert len(found) == len(set(found)), f'{label}: duplicate results'
    assert set(found) == expected, f'{label}: {len(expected - set(found))} missing, {len(set(found) - expected)} unexpected'


rows, other, seen = [], [], []
for path in sorted(results.glob('deblais-*.json')):
    r = json.loads(path.read_text())
    assert r.get('version') == RELEASE, path
    seen.append(case(r))
    if r['status'] != 'returned' or r['solver_status'] != 'optimal':
        other.append(path.stem)
        continue
    assert len(r['cpus']) == r['threads']
    row = common(r)
    row.update({
        'status': r['solver_status'], 'wall_seconds': r['seconds'], 'cpu_seconds': r['cpu_seconds'],
        'peak_memory_mb': r['peak_rss_kib'] / 1024, 'cost': r['cost'], 'reported_cost': r['reported_cost'],
        'arcs': r['arcs'], 'marginal_l1': r['marginal_l1'], 'marginal_error_max': r['marginal_inf'],
        'negative_mass': r['negative_mass'], 'usable': bool(
            r['marginal_inf'] <= 5e-14 and r['negative_mass'] == 0
            and math.isclose(r['cost'], r['reported_cost'], rel_tol=1e-10, abs_tol=1e-15)),
    })
    rows.append(row)
complete(seen, SCHEDULED, 'deblais')
rows.sort(key=lambda r: (r['n'], r['class'], r['first'], r['second'], r['threads']))
staged = {'dotmark_cpu.jsonl': ''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows)}

# The other solvers: every case of the campaign, including errors, timeouts and skips.
external = []
for method in ('gridot', 'network_simplex', 'matryoshka', 'bspot', 'shielding'):
    found = []
    for path in sorted(results.glob(f'{method}-*.json')):
        r = json.loads(path.read_text())
        assert r['method'] == method
        found.append(case(r))
        row = dict(common(r), method=method, status=r['status'])
        if r['status'] == 'returned':
            assert len(r['cpus']) == r['threads']
            row.update({'wall_seconds': r['seconds'], 'cpu_seconds': r['cpu_seconds'],
                        'peak_memory_mb': r['peak_rss_kib'] / 1024, 'cost': r['cost'], 'arcs': r['arcs'],
                        'marginal_l1': r['marginal_l1'], 'marginal_error_max': r['marginal_inf'],
                        'negative_mass': r['negative_mass']})
        elif r['status'] in ('error', 'memory_limit') and 'exit' in r:
            # one.py reports the solver's exit; an error of the campaign wrapper has no timer or bound.
            lines = [s for s in r.get('error', '').splitlines() if s.strip()]
            row.update({'wall_seconds': r.get('seconds'), 'exit_code': r['exit'], 'limit_bytes': r.get('limit_bytes'),
                        'peak_memory_mb': r['peak_rss_kib'] / 1024 if r.get('peak_rss_kib') else None,
                        'message': lines[-1].strip() if lines else ''})
        elif r['status'] == 'memory_limit':
            # Refused before the call: the dense cost matrix alone exceeds the bound.
            row.update({'min_cost_bytes': r['min_cost_bytes'], 'limit_bytes': r['limit_bytes']})
        elif r['status'] == 'timeout':
            row['limit_seconds'] = r['limit_seconds']
        else:
            assert r['status'] == 'skipped', path
            row['reason'] = r['reason']
        external.append(row)
    complete(found, OTHERS, method)
external.sort(key=lambda r: (r['method'], r['n'], r['class'], r['first'], r['second'], r['threads']))
assert len(external) == 5 * 2 * (450 + 4 * 10), len(external)
staged['dotmark_solvers.jsonl'] = ''.join(json.dumps(r, sort_keys=True) + '\n' for r in external)

pinned = dict(line.split(' ', 1) for line in revisions.read_text().splitlines() if ' ' in line and not line.startswith('g++'))
meta_path = ROOT / 'snapshot.json'
meta = json.loads(meta_path.read_text())
meta['dotmark'] = {
    'source': 'per-case result files of the DOTmark CPU campaign on dual-socket AMD EPYC 9655 nodes',
    'release': release,
    'snapshot_utc': datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat(),
    'wheel': wheel_name,
    'wheel_sha256': wheel_sha256,
    'numpy': numpy_version,
    'jobs': len(jobs),
    'nodes': sorted(set(jobs.values())),
    'cpu_rows': len(rows),
    'complete': len(rows) == 4500,
    'not_returned': other,
    'external_rows': len(external),
    'external_revisions': {k: v for k, v in pinned.items() if k in ('BSP-OT', 'GridOT', 'MatryoshkaIIO', 'network_simplex', 'LEMON')},
    'external_builds': {'MatryoshkaIIO-512': 'build with MYEPS 1.0e-12 for side 512'},
    'external_compiler': next(line for line in revisions.read_text().splitlines() if line.startswith('g++')),
    # Checked on the campaign nodes (tools/r-env); revisions.txt does not record R.
    'r_transport': 'R 4.4.3, transport 0.15-4',
}
staged['snapshot.json'] = json.dumps(meta, indent=2) + '\n'

sums = ROOT / 'sha256.txt'
names = [line.split('  ', 1)[1] for line in sums.read_text().splitlines()]
assert all(name in names for name in staged), names
data = lambda name: staged[name].encode() if name in staged else (ROOT / name).read_bytes()
staged['sha256.txt'] = ''.join(f'{hashlib.sha256(data(name)).hexdigest()}  {name}\n' for name in names)
# Publish only after every file of the snapshot has been prepared.
for name, content in staged.items():
    (ROOT / f'{name}.tmp').write_text(content)
for name in staged:
    (ROOT / f'{name}.tmp').replace(ROOT / name)
print(f'Froze {len(external)} external rows and {len(rows)} deblais rows ({len(other)} without an optimal return) '
      f'from {len(jobs)} jobs on {len(set(jobs.values()))} nodes.')
