"""Build the paper supplement from an explicit input list and the tagged headers.

Run from a git checkout after regenerating the figures and compiling article.pdf.
The archive holds the headers and license files of release 1.2.3 at its root,
the programs and records of the comparison with Bonneel's solver in reproduction/bonneel,
those of the comparison with the lazy solver of POT in reproduction/pot, of the memory
pass in reproduction/memory and of the large point clouds in reproduction/clouds,
the paper sources, the data, and the drivers. No working-tree library headers or
unrelated experiment results are included. The archive is written to a staging
file and replaces supplement.zip only after its extracted copy is checked: every
file is byte-identical, the checksums of sha256.txt hold, and performance.py run
in it writes the same performance.tex. Before publication the archive contents,
including the text of its PDF files, are checked against a privately supplied list
of host and project identifiers: one regular expression per line, in the file named
by DEBLAIS_PRIVATE_NAMES or ~/.config/deblais/private-names.txt, outside the checkout.
A line "allow: EXPRESSION" of that list exempts the matches of the expression in
article.tex and article.pdf, for a name that the acknowledgments of the paper state.
The script stops if that list is absent or inside the checkout. The checks use assert
statements, so the script refuses to run under python -O.
"""
import hashlib
import os
import io
import json
import re
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import zipfile

if not __debug__:
    sys.exit('package.py checks the archive with assert statements: run it without -O')
ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / 'reports/deblais'
RELEASE = 'a7afa606'  # v1.2.3, the release described by the paper
release = subprocess.check_output(['git', 'rev-parse', 'v1.2.3^{commit}'], cwd=ROOT, text=True).strip()
assert release.startswith(RELEASE), release
# Every campaign was compiled against the headers of the release.
for campaign in ('clouds', 'bonneel', 'pot', 'memory'):
    assert (PAPER / f'reproduction/{campaign}/revision').read_text().strip() == release, campaign

FILES = [
    'article.tex', 'article.pdf', 'figures.tex', 'performance.tex',
    'bonneel.pdf', 'dotmark.pdf', 'cpusolvers.pdf', 'clouds.pdf', 'memory.pdf',
    'reproduction/README.txt', 'reproduction/snapshot.json', 'reproduction/sha256.txt',
    'reproduction/performance.py', 'reproduction/package.py', 'reproduction/snapshot_dotmark.py',
    'reproduction/dotmark_cpu.jsonl', 'reproduction/dotmark_solvers.jsonl',
    'reproduction/process_start.csv', 'reproduction/dotmark_gpu.csv', 'reproduction/halo-build.patch',
]
FILES += [f'reproduction/{name}{ext}' for name in (
    'grid_certificate', 'certificate_scale', 'marginal_repair', 'weighted_cell'
) for ext in ('.cpp', '.csv')]
FILES += [f'reproduction/gpu/{name}.py' for name in ('gpu_campaign', 'grid_bench', 'grid_recover')]
FILES += [f'reproduction/clouds/{name}' for name in (
    'bench.cpp', 'same.cpp', 'totals.cpp', 'peak.c', 'run.py', 'job.sh', 'figure.py', 'revision', 'reference.id',
    'submission.json', 'measurements.jsonl'
)]
FILES += [str(p.relative_to(PAPER)) for p in sorted((PAPER / 'reproduction/clouds/reference').glob('*')) if p.is_file()]
FILES += [f'reproduction/bonneel/{name}' for name in (
    'instance.h', 'deblais.cpp', 'bonneel.cpp', 'run.py', 'job.sh', 'revision', 'submission.json', 'measurements.jsonl'
)]
FILES += [f'reproduction/memory/{name}' for name in ('peak.c', 'resident.c', 'run.py', 'job.sh', 'revision', 'submission.json', 'measurements.jsonl')]
FILES += [f'reproduction/pot/{name}' for name in (
    'instance.cpp', 'pot.py', 'run.py', 'job.sh', 'revision', 'requirements.txt', 'default_limit.py', 'default_limit.jsonl',
    'submission.json', 'measurements.jsonl'
)]
# The authors and licenses of the adapted reference sources travel with them.
assert {f'reproduction/clouds/reference/{name}' for name in ('NOTICE.txt', 'LICENSE-LEMON.txt')} <= set(FILES)
entries = {f'reports/deblais/{name}': (PAPER / name).read_bytes() for name in FILES}
compiled = (PAPER / 'article.pdf').stat().st_mtime
stale = [name for name in ('article.tex', 'figures.tex', 'performance.tex', 'bonneel.pdf', 'dotmark.pdf', 'cpusolvers.pdf', 'clouds.pdf', 'memory.pdf')
         if (PAPER / name).stat().st_mtime > compiled]
assert not stale, f'article.pdf is older than {stale}: compile the paper first'

# The DOTmark CPU campaign drivers live with the documentation benchmarks; the
# supplement places them in reproduction/dotmark-cpu. The scheduler project of
# job.sh is replaced by a placeholder.
CAMPAIGN, = ROOT.glob('reports/benchmarks-*/dotmark-cpu')
for name in ('job.sh', 'campaign.py', 'one.py', 'build.sh', 'wrapper.cpp', 'iio_export.py', 'shield.R', 'overhead.py'):
    data = (CAMPAIGN / name).read_bytes()
    if name == 'job.sh':
        lines = [line for line in data.split(b'\n') if line.startswith(b'#OAR --project ')]
        assert len(lines) == 1, lines
        data = data.replace(lines[0], b'#OAR --project PROJECT')
    entries[f'reports/deblais/reproduction/dotmark-cpu/{name}'] = data


def tree(revision, paths, prefix=''):
    archive = subprocess.check_output(['git', 'archive', revision, *paths], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        for entry in files:
            if entry.isfile():
                entries[prefix + entry.name] = files.extractfile(entry).read()


tree(release, ['include', 'LICENSE-MIT', 'LICENSE-APACHE', 'THIRD_PARTY.md'])
# clouds/run.py writes into every record one digest of the header tree it compiled against:
# the SHA-256 of the lines "path NUL sha256-of-the-file", in the order of sorted pathlib paths.
headers = hashlib.sha256()
for name in sorted((n for n in entries if n.startswith('include/')), key=lambda n: Path(n).parts):
    headers.update(f'{name}\0{hashlib.sha256(entries[name]).hexdigest()}\n'.encode())
records = [json.loads(line) for line in entries['reports/deblais/reproduction/clouds/measurements.jsonl'].decode().splitlines()]
assert records and {r['headers_sha256'] for r in records} == {headers.hexdigest()}
# bonneel/run.py names each binary after a SHA-256 of the revision, the compiler version, the flags and the sources,
# and writes that name into the field benchmark_id; pot/run.py and memory/run.py name the deblais program the same way.
def binary(kind, sources):
    payload = (release + '14.2.0' + '-std=c++17 -O3 -march=native -fopenmp').encode()
    payload += b''.join(entries[f'reports/deblais/reproduction/bonneel/{name}'] for name in (f'{kind}.cpp', 'instance.h'))
    return f'{kind}-' + hashlib.sha256(payload + b''.join(sources)).hexdigest()[:16]
names = dict(deblais=binary('deblais', [entries[n] for n in sorted((n for n in entries if n.startswith('include/')), key=lambda n: Path(n).parts)]),
             bonneel=binary('bonneel', [entries[f'reports/deblais/reproduction/clouds/reference/{name}']
                                        for name in ('full_bipartitegraph.h', 'network_simplex_simple.h')]))
for campaign in ('bonneel', 'pot', 'memory'):
    records = [json.loads(line) for line in entries[f'reports/deblais/reproduction/{campaign}/measurements.jsonl'].decode().splitlines()]
    assert {r['benchmark_id'] for r in records if r['kind'] in names} == {names[kind] for kind in {r['kind'] for r in records} & set(names)}, campaign

# Identifiers that must not appear in the archive, kept outside it.
private = Path(os.environ.get('DEBLAIS_PRIVATE_NAMES', Path.home() / '.config/deblais/private-names.txt'))
assert private.is_file(), f'{private} is missing: supply the private list of identifiers'
assert not private.resolve().is_relative_to(ROOT), f'{private} must be kept outside the checkout'
listed = [line.strip() for line in private.read_text().splitlines() if line.strip()]
PATTERNS = [re.compile(line, re.I) for line in listed if not line.startswith('allow:')]
ALLOWED = [re.compile(line[len('allow:'):].strip()) for line in listed if line.startswith('allow:')]
assert PATTERNS, f'{private} is empty'


def readable(name, data):
    # The text and metadata streams of a PDF are compressed: check their extracted text too.
    if not name.endswith('.pdf'):
        return data.decode('latin-1')
    with tempfile.NamedTemporaryFile(suffix='.pdf') as pdf:
        pdf.write(data)
        pdf.flush()
        extracted = [subprocess.check_output([tool, pdf.name, *args], text=True, errors='replace')
                     for tool, args in (('pdftotext', ['-']), ('pdfinfo', []))]
    return data.decode('latin-1') + '\n'.join(extracted)


for name, data in entries.items():
    text = readable(name, data)
    if name in ('reports/deblais/article.tex', 'reports/deblais/article.pdf'):
        for allowed in ALLOWED:
            text = allowed.sub('', text)
    assert not any(pattern.search(text) or pattern.search(name) for pattern in PATTERNS), name

target = PAPER / 'supplement.zip'
staged = target.with_suffix('.tmp')
with zipfile.ZipFile(staged, 'w', compression=zipfile.ZIP_DEFLATED) as out:
    for name in sorted(entries):
        info = zipfile.ZipInfo(name, date_time=(2026, 12, 6, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = (0o755 if name.endswith(('.sh', '.py')) else 0o644) << 16
        out.writestr(info, entries[name])

# The staged archive replaces supplement.zip only after its extracted copy passed every check.
with zipfile.ZipFile(staged) as archive, tempfile.TemporaryDirectory() as tmp:
    assert archive.testzip() is None
    archive.extractall(tmp)
    count = len(archive.namelist())
    tmp = Path(tmp)
    for name, data in entries.items():
        assert (tmp / name).read_bytes() == data, name
    sums = tmp / 'reports/deblais/reproduction'
    for line in (sums / 'sha256.txt').read_text().splitlines():
        digest, name = line.split('  ', 1)
        assert hashlib.sha256((sums / name).read_bytes()).hexdigest() == digest, name
    subprocess.run([sys.executable, str(sums / 'performance.py')], check=True, stdout=subprocess.DEVNULL)
    assert (tmp / 'reports/deblais/performance.tex').read_bytes() == (PAPER / 'performance.tex').read_bytes()
staged.replace(target)
print(f'Wrote {target} with {count} files; the extracted copy matches and regenerates performance.tex.')
