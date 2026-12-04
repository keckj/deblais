"""Build the paper supplement from an explicit 1.2.1 input list and tagged headers.

Run from a git checkout after regenerating the figures and compiling article.pdf.
No working-tree library headers or unrelated experiment results are included.
"""
import io
from pathlib import Path
import subprocess
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / 'reports/deblais'
FILES = [
    'article.tex', 'article.pdf', 'figures.tex', 'performance-121.tex',
    'deblais.bib', 'dotmark-121.pdf', 'clouds-121.pdf',
    'reproduction/README.txt', 'reproduction/snapshot-121.json',
    'reproduction/sha256-121.txt', 'reproduction/performance_121.py',
    'reproduction/package_121.py', 'reproduction/snapshot_dotmark_121.py',
    'reproduction/dotmark_121.py', 'reproduction/dotmark_121_cpu.jsonl',
    'reproduction/dotmark_121_gpu.csv', 'reproduction/halo-build.patch',
]
FILES += [f'reproduction/{name}{ext}' for name in (
    'grid_certificate', 'certificate_scale', 'marginal_repair', 'weighted_cell'
) for ext in ('.cpp', '_121.csv')]
FILES += [f'reproduction/gpu/{name}.py' for name in ('gpu_campaign', 'grid_bench', 'grid_recover')]
FILES += [f'reproduction/clouds_121/{name}' for name in (
    'bench.cpp', 'same.cpp', 'run.py', 'figure.py', 'revision', 'reference.id',
    'submission.json', 'measurements.jsonl'
)]
# The DOTmark CPU campaign drivers live with the documentation benchmarks.
CAMPAIGN = [f'reports/benchmarks-1.2.1/dotmark-cpu/{name}' for name in (
    'job.sh', 'campaign.py', 'one.py', 'build.sh', 'wrapper.cpp', 'iio_export.py', 'shield.R'
)]
FILES += [str(p.relative_to(PAPER)) for p in sorted((PAPER / 'reproduction/clouds_121/reference').glob('*')) if p.is_file()]
revision = (PAPER / 'reproduction/clouds_121/revision').read_text().strip()
assert revision == 'b0820fa84d9f7ad77c17b9ac593027879cb7520a'
headers = subprocess.check_output(['git', 'archive', revision, 'include'], cwd=ROOT)
# Release 1.2.2, used for the DOTmark CPU calls, is 1.2.1 plus this patch of the headers.
FILES.append('reproduction/release-122.patch')
target = PAPER / 'supplement.zip'
with zipfile.ZipFile(target.with_suffix('.tmp'), 'w', compression=zipfile.ZIP_DEFLATED) as out:
    for path in [PAPER / name for name in FILES] + [ROOT / name for name in CAMPAIGN]:
        out.write(path, str(path.relative_to(ROOT)))
    with tarfile.open(fileobj=io.BytesIO(headers)) as archive:
        for entry in archive:
            if entry.isfile():
                out.writestr(entry.name, archive.extractfile(entry).read())
target.with_suffix('.tmp').replace(target)
with zipfile.ZipFile(target) as archive:
    assert archive.testzip() is None
print(f'Wrote {target} with {len(archive.namelist())} files.')
