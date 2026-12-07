"""Validate the frozen measurements and regenerate the paper's tables/figures.

Every measurement of the solver uses release 1.2.3: the DOTmark CPU calls, the
comparisons with Bonneel's network simplex (bonneel/) and with the lazy solver
of POT (pot/), the memory pass (memory/) and the large point clouds (clouds/).

Run: python reports/deblais/reproduction/performance.py
Requires numpy and matplotlib. Inputs are resolved relative to this script.
Only completed seed sets enter cloud medians; only paired grid calls enter
speedups; incomplete DOTmark resolutions do not enter population summaries.
"""
import collections
import csv
import hashlib
from decimal import ROUND_CEILING, Decimal
import itertools
import json
import math
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

if not __debug__:
    sys.exit('performance.py validates the data with assert statements: run it without -O')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
PAPER = ROOT.parent
META = json.loads((ROOT / 'snapshot.json').read_text())
CPU = [json.loads(s) for s in (ROOT / 'dotmark_cpu.jsonl').read_text().splitlines()]
RAW = [json.loads(s) for s in (ROOT / 'clouds/measurements.jsonl').read_text().splitlines()]
GPU = list(csv.DictReader((ROOT / 'dotmark_gpu.csv').open()))
DOT, CLOUDS = META['dotmark'], META['clouds']
assert DOT['release'] == '1.2.3' and DOT['complete']
# The point clouds were solved with the headers of the tagged release.
assert CLOUDS['revision'] == (ROOT / 'clouds/revision').read_text().strip() and CLOUDS['revision'].startswith('a7afa606')
assert len(CPU) == DOT['cpu_rows'] and len(RAW) == CLOUDS['rows']
# Host names shortened as for the DOTmark nodes.
assert all(re.fullmatch(r'node-[cf]\d\d', r['host']) for r in RAW)
assert {r['host'] for r in RAW} == set(CLOUDS['nodes']) and {int(r['job']) for r in RAW} == set(CLOUDS['jobs'])
# clouds/run.py stops a call that has not returned after this time and records it with status timeout.
CLOUD_LIMIT = CLOUDS['limit_seconds']
assert CLOUD_LIMIT == 30 * 3600
SIDES = (32, 64, 128, 256, 512)
MANY = 16  # the multi-core allocation of the DOTmark campaign
MASSES = ('uniform', 'integer', 'random')
LABELS = ('Equal masses', 'Integer inputs', 'Real masses')
COLORS = ('#155d55', '#9b421e', '#315a9e')
# The hue of deblais in every figure that also shows another program or another thread count.
DEBLAIS = '#008574'
MARKERS = ('o', '^', 's')
DASHES = ('-', (0, (5, 1.5)), (0, (1.2, 1.2)))
classes = sorted({r['class'] for r in CPU})
assert len(classes) == 10
cpu = {}
for r in CPU:
    key = r['class'], r['n'], r['first'], r['second'], r['threads']
    assert key not in cpu and r['cpu'] == '2 x AMD EPYC 9655 96-Core Processor' and r['threads'] in (1, MANY)
    assert len(r['cpus']) == r['threads']
    assert r['status'] == 'optimal' and r['usable'] is True
    assert r['negative_mass'] == 0 and 0 <= r['marginal_error_max'] <= 5e-14
    assert math.isclose(r['cost'], r['reported_cost'], rel_tol=1e-10, abs_tol=1e-15)
    assert math.isfinite(r['wall_seconds']) and r['wall_seconds'] > 0
    cpu[key] = r
cloud = defaultdict(dict)
other = {}
seen = set()
late = {}
for r in RAW:
    key = r['kind'], r['dimension'], r['masses'], r['n'], r['threads'], r['seed']
    assert key not in seen and r['revision'] == CLOUDS['revision'] and r['library'] == DOT['release'] and 'EPYC 9655' in r['cpu']
    assert r['limit_seconds'] == CLOUD_LIMIT and r['cpus_allowed'] == 192 and r['compiler'] == '14.2.0'
    # clouds/peak.c starts each program and reports its peak resident memory. The peak of an empty program is what the launcher adds
    # to that measure: nothing that the kernel of these nodes counts (see the memory pass).
    assert 0 <= r['floor_maxrss_kb'] <= 4096 and r['floor_maxrss_kb'] < r['maxrss_kb']
    seen.add(key)
    if r['kind'] == 'reference':
        other[r['kind'], r['n'], r['threads']] = r
        continue
    if r['status'] == 'timeout':
        assert r['returncode'] is None and r['wall'] >= CLOUD_LIMIT and 'seconds' not in r, key
        late[key] = r
        continue
    assert r['status'] == 'ok', key
    assert r['returncode'] == 0
    assert r['output'].strip().endswith(' optimal')
    assert math.isfinite(r['seconds']) and r['seconds'] > 0 and math.isfinite(r['cost'])
    if r['kind'] == 'cloud':
        assert r['threads'] == 192
        cloud[r['dimension'], r['masses'], r['n']][r['seed']] = r['seconds']
    else:
        other[r['kind'], r['n'], r['threads']] = r
def seed_count(n):
    return 3 if n <= 300000 else 2 if n <= 3000000 else 1


def stopped_case(d, mass, n):
    # Every scheduled seed without a time was stopped at the limit.
    missing = set(range(1, seed_count(n) + 1)) - set(cloud.get((d, mass, n), {}))
    return bool(missing) and all(('cloud', d, mass, n, 192, s) in late for s in missing)


medians = {}
for key, seeds in cloud.items():
    assert set(seeds) <= set(range(1, seed_count(key[-1]) + 1)), key
    if len(seeds) == seed_count(key[-1]):
        medians[key] = st.median(seeds.values())
CLOUD_SIZES = tuple(f * 10**k for k in range(3, 9) for f in (1, 3))[:-1]
for d in (2, 3, 4):
    for mass in MASSES:
        for n in CLOUD_SIZES:
            assert (d, mass, n) in medians or stopped_case(d, mass, n), (d, mass, n)
assert {k for k in cloud if k[0] >= 2} <= {(d, m, n) for d in (2, 3, 4) for m in MASSES for n in CLOUD_SIZES}
# The rest of the schedule of clouds/run.py: complete 1D seed sets at every size, and the
# shared-site calls at 1, 2 and 5 times each power of ten up to 100 million sites on 1 and 16
# threads, with the reference program up to 100 000 sites.
assert all(set(cloud.get((1, m, n), {})) == set(range(1, seed_count(n) + 1)) for m in MASSES for n in CLOUD_SIZES)
SHARED = [k * 10**p for p in range(3, 9) for k in (1, 2, 5) if k * 10**p <= 10**8]
# The complete key set: every scheduled case has one record, and the calls stopped at the limit are among the largest.
SCHEDULE = {('cloud', d, m, n, 192, s) for d in (1, 2, 3, 4) for m in MASSES for n in CLOUD_SIZES for s in range(1, seed_count(n) + 1)}
SCHEDULE |= {(k, 2, 'random', n, t, 0) for n in SHARED for t in (1, 16) for k in ('same', 'reference') if k == 'same' or n <= 100000}
assert seen == SCHEDULE and all(k[3] == 10**8 for k in late)
for n in SHARED:
    for t in (1, 16):
        assert (('same', n, t) in other) != (('same', 2, 'random', n, t, 0) in late), (n, t)
        assert (('reference', n, t) in other) == (n <= 100000), (n, t)
assert set(other) <= {(k, n, t) for k in ('same', 'reference') for n in SHARED for t in (1, 16)}
HOURS = CLOUD_LIMIT // 3600
OVER = rf'$>${HOURS}\,h'  # the table entry of a call stopped at the limit

def counters(dim, mass, n):
    rows = [r for r in RAW if (r['kind'], r['dimension'], r['masses'], r['n']) == ('cloud', dim, mass, n)]
    values = [tuple(map(float, re.search(r'\(start ([\d.]+) s\)  pivots (\d+)  bids (\d+)', r['output']).groups())) for r in rows]
    return [st.median(v) for v in zip(*values)]

# The qualitative statements of the point-cloud text; its numbers are computed below.
assert all(medians[3, m, 10**6] < medians[2, m, 10**6] for m in ('uniform', 'random'))
assert seed_count(10**6) == 2 and counters(2, 'random', 10**6)[1] < counters(3, 'random', 10**6)[1]
assert all(counters(3, 'random', 10**6)[k] < counters(4, 'random', 10**6)[k] for k in (0, 1))
assert abs(counters(4, 'random', 10**6)[0] / medians[4, 'random', 10**6] - 2 / 3) < .02  # about two thirds
for d in (2, 3):
    big = [r for r in RAW if (r['kind'], r['dimension'], r['masses'], r['n'], r['status']) == ('cloud', d, 'integer', 10**8, 'ok')]
    assert big and all(' real flows ' in r['output'] for r in big)

def fmt(value):
    # Three significant digits, trailing zeros kept: 0.0800, 23.0.
    return integer(round(value)) if value >= 1000 else f'{value:#.3g}'.rstrip('.')

def integer(value):
    return f'{value:,}'.replace(',', r'\,')

def scientific(value, signed=False, pad=False):
    mantissa, exp = f'{abs(value):.2e}'.split('e')
    sign = ('-' if value < 0 else '+') if signed else ''
    # pad: keep mantissas aligned in a right-aligned column.
    filler = r'\phantom{{}\times10^{-0}}' if pad else ''
    return rf'${sign}{mantissa}{filler}$' if int(exp) == 0 else rf'${sign}{mantissa}\times10^{{{int(exp)}}}$'

def ceiling(value, digits=2):
    # An upper bound on |value| with the given significant digits, rounded outward.
    d = Decimal(repr(abs(value)))
    e = d.adjusted()
    m = d.scaleb(-e).quantize(Decimal(1).scaleb(1 - digits), rounding=ROUND_CEILING)
    if m >= 10:
        m, e = m / 10, e + 1
    return rf'{m}\times10^{{{e}}}' if e else f'{m}'

def grouped(rows, width):
    # Print a repeated leading key once per group, with space between groups.
    out, last = [], None
    for r in rows:
        if last is not None and r[0] != last:
            out.append(r'\addlinespace')
        out.append(([r[0]] if r[0] != last else ['']) + r[1:width])
        last = r[0]
    return out

def table(headers, rows, caption, label, align=None, place='tbp'):
    # headers: a list of column titles, or a string holding complete header rows.
    head = headers if isinstance(headers, str) else ' & '.join(headers) + r'\\'
    align = align or 'r' * len(headers)
    body = '\n'.join(row if isinstance(row, str) else ' & '.join(map(str, row)) + r'\\' for row in rows)
    return (r'\begin{table}[' + place + r']\centering\small' + '\n' +
            rf'\begin{{tabular}}{{{align}}}\toprule' + '\n' +
            head + r'\midrule' + '\n' + body + '\n' +
            r'\bottomrule\end{tabular}' + '\n' +
            rf'\caption{{{caption}}}\label{{{label}}}' + '\n' + r'\end{table}' + '\n')

import glob
from matplotlib import font_manager
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
for f in glob.glob('/usr/share/texmf/fonts/opentype/public/lm/lmroman10-*.otf'):
    font_manager.fontManager.addfont(f)
# One design size only: for small text matplotlib would otherwise embed another optical size of the family.
font_manager.fontManager.ttflist = [e for e in font_manager.fontManager.ttflist
                                    if e.name != 'Latin Modern Roman' or 'lmroman10-' in e.fname]
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Latin Modern Roman', 'DejaVu Serif'],
                     'mathtext.fontset': 'cm', 'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.linewidth': .6})

def style(ax):
    ax.spines[['right', 'top']].set_visible(False)
    ax.grid(axis='y', alpha=.2)

# Every pair at every side, on both allocations; paired speedups.
summary = []
for n in SIDES:
    expected = {(c, n, a, b, t) for c in classes for a, b in itertools.combinations(range(1001, 1011), 2) for t in (1, MANY)}
    assert {k for k in cpu if k[1] == n} == expected, n
    one = [cpu[k]['wall_seconds'] for k in sorted(expected) if k[-1] == 1]
    many = [cpu[k]['wall_seconds'] for k in sorted(expected) if k[-1] == MANY]
    ratios = [a / b for a, b in zip(one, many)]
    summary.append([n, 450, fmt(st.median(one)), fmt(st.median(many)), f'{st.median(ratios):.2f}'])
assert len(cpu) == 4500
last_side = SIDES[-1]
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.55), gridspec_kw={'width_ratios': (1, 1.05)})
ax = axes[0]
# Filled markers on one core, open markers and dashes on sixteen, as in the figures of the point clouds.
for t, color, face, dash, label in [(1, DEBLAIS, DEBLAIS, '-', '1 core'), (MANY, DEBLAIS, 'white', '--', f'{MANY} cores')]:
    times = [[cpu[k]['wall_seconds'] for k in cpu if k[1] == n and k[-1] == t] for n in SIDES]
    x = np.array(SIDES, float)**2
    ax.fill_between(x, [np.percentile(v, 10) for v in times], [np.percentile(v, 90) for v in times], color=color, alpha=.15, lw=0)
    ax.plot(x, [st.median(v) for v in times], linestyle=dash, marker='o', color=color, mfc=face, mec=color, mew=.9, label=label,
            markersize=3.5, lw=1.2)
x0 = np.array([32., 512.])**2
# The slope guide starts at one third of the one-core median at side 32.
base = st.median(cpu[k]['wall_seconds'] for k in cpu if k[1] == 32 and k[-1] == 1) / 3
ax.plot(x0, base * (x0 / x0[0]), color='0.55', lw=.7, ls='--')
ax.text(181.**2, base * (181 / 32)**2 * .72, r'$t\propto n^2$', color='0.4', fontsize=7, rotation=27, ha='center', va='top')
ax.set(xscale='log', yscale='log', ylabel='Solver time (s)', xlabel='Image side (pixels per image = side$^2$)')
ax.set_xticks(np.array(SIDES, float)**2, [str(n) for n in SIDES]); ax.xaxis.set_minor_locator(NullLocator()); ax.set_xlim(26.**2, 640.**2)
ax.legend(frameon=False, loc='upper left')
ax.set_title('(a) Median and 10th to 90th percentiles', loc='left')
ax.yaxis.set_major_formatter(lambda v, _: f'{v:g}'); ax.yaxis.set_minor_formatter(NullFormatter())
ax = axes[1]
for t, color, face, dy in [(1, DEBLAIS, DEBLAIS, .17), (MANY, DEBLAIS, 'white', -.17)]:
    for i, c in enumerate(classes):
        y = len(classes) - 1 - i + dy
        times = [r['wall_seconds'] for r in CPU if r['class'] == c and r['n'] == last_side and r['threads'] == t]
        ax.plot(np.percentile(times, [10, 90]), [y, y], color=color, lw=1)
        ax.plot(st.median(times), y, 'o', color=color, mfc=face, mec=color, mew=.9, ms=3.5, zorder=3)
ax.set_yticks(range(len(classes))[::-1], classes)
ax.set_xscale('log')
span = [r['wall_seconds'] for r in CPU if r['n'] == last_side]
low, high = np.percentile(span, 1), np.percentile(span, 99)
ax.xaxis.set_major_locator(FixedLocator([v for v in (.01, .02, .05, .1, .2, .5, 1, 2, 5, 10, 20, 50, 100, 200, 500) if low <= v <= high * 1.5]))
ax.xaxis.set_major_formatter(lambda v, _: f'{v:g}'); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel(f'Time at side {last_side} (s)')
ax.set_title(f'(b) Per class, 45 pairs each', loc='left')
for a in axes: style(a)
axes[1].grid(axis='x', alpha=.2); axes[1].tick_params(axis='y', length=0); axes[1].set_xlim(left=low * .9)
fig.tight_layout(w_pad=1.2)
fig.savefig(PAPER / 'dotmark.pdf', metadata={'CreationDate': None, 'ModDate': None})
plt.close(fig)

text = r'''\FloatBarrier
\section{Cartesian grids: the DOTmark images}\label{sec:dotmark}
DOTmark~\cite{dotmark} supplies ten image classes with ten images each. The 45 unordered pairs in each class give 450 instances at each of five resolutions. We normalize both images to mass one and use squared Euclidean distances on the grid $(i/n,j/n)$, where $n$ is the image side. Zero pixels remain inactive sites.

\textbf{Protocol and coverage.}
The CPU measurements use the published \lib{} 1.2.3 wheel for CPython 3.13 on nodes with two AMD EPYC 9655 processors (96 cores each). Each class ran in one job that held a whole node, together with the other programs of Section~\ref{sec:cpusolvers}; the ten jobs ran on @NODES@ nodes. A job ran one solve at a time, pinned to one physical core or to @MANYWORD@ physical cores of one NUMA domain. Each measurement is the first call in a fresh process, so the @MANYWORD@-core times include the start of the thread pool. The timer surrounds \texttt{solve\_grid}, after imports and input conversion, and includes return of the sparse plan. Each instance was solved once at each allocation; ratios compare the same image pair on the same node. The data set contains @COUNT@ calls (Table~\ref{tab:dot-full}, Figure~\ref{fig:dotmark}). @COVERAGE@

All recorded calls reported \texttt{optimal}, had zero negative mass and passed two checks: the cost recomputed from the plan equals the reported cost (relative tolerance $10^{-10}$, absolute tolerance $10^{-15}$), and the largest marginal error at a single site is at most $5\times10^{-14}$. Define
\[
 e_1(P)=\max\{\|P\one-a\|_1,\|P^\mathsf{T}\one-b\|_1\}.
\]
The largest measured $e_1$ was @ERR@. These checks do not include an independent all-pairs dual audit of every returned plan.
'''
text = text.replace('@COVERAGE@', 'All 450 pairs were measured at both allocations at every resolution. Pairs share images and are not independent replicates.')
WORDS = ('no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten')
# One job per class: every call of a class, of every program, ran on the node of that job.
NODE = {c: {r['node'] for r in CPU if r['class'] == c} for c in classes}
assert DOT['jobs'] == len(classes) and all(len(v) == 1 for v in NODE.values()), NODE
NODE = {c: v.pop() for c, v in NODE.items()}
# Host names shortened to node-cNN or node-fNN: cluster name removed, node index kept.
assert all(re.fullmatch(r'node-[cf]\d\d', v) for v in NODE.values())
assert set(NODE.values()) == set(DOT['nodes'])
text = text.replace('@NODES@', 'ten different' if len(DOT['nodes']) == 10 else WORDS[len(DOT['nodes'])])
text = text.replace('@COUNT@', integer(len(CPU))).replace('@MANYWORD@', 'sixteen').replace('@ERR@', scientific(max(r['marginal_l1'] for r in CPU)))
text += table(r' & & \multicolumn{2}{c}{Median time (s)} & \\\cmidrule(lr){3-4}' + '\n' + r'Side & Pairs & 1 core & ' + f'{MANY} cores' + r' & Speedup\\', summary,
    r'DOTmark with \lib{} on dual-socket AMD EPYC 9655 nodes. Times are medians over the listed pairs; speedup is the median of within-pair ratios $t_1/t_{' + str(MANY) + '}$.', 'tab:dot-full', 'rrrrr', 'htbp')
text += r'''
\fig{\includegraphics[width=\linewidth]{dotmark.pdf}}{DOTmark solve times of \lib{} on dual-socket AMD EPYC 9655 nodes. (a) Medians with 10th to 90th percentile bands over all 450 pairs; the gray dashed line is proportional to the number of pixels $n^2$. (b) Class medians at side @LASTSIDE@ on one core (filled circles) and @MANYWORD@ (open circles), with the same percentile ranges over 45 pairs per class.}{fig:dotmark}
The median paired speedup is @SPEEDFIRST@ at side 32 and @SPEEDLAST@ at side @LASTSIDE@. Small instances do not amortize the parallel overhead; @MANYWORD@ available cores do not imply a @MANYWORD@fold speedup. The complete solve includes initialization, sequential basis changes and output work as well as parallel searches. The records do not separate those costs. A fixed side length also hides variation in active support and image structure, visible in the class distributions.
'''
# Peak resident memory of the fresh process of each call, interpreter and modules included.
# The field peak_memory_mb holds mebibytes (kibibytes of ru_maxrss / 1024); the paper prints megabytes of 10^6 bytes.
peak = {(n, t): st.median(r['peak_memory_mb'] for r in CPU if r['n'] == n and r['threads'] == t) * 2**20 / 1e6 for n in SIDES for t in (1, MANY)}
assert all(r.get('peak_memory_mb') for r in CPU)
text += (r'''
\textbf{Memory.}
The records give the peak resident memory of the process of each call, which also holds the Python interpreter, its modules and the two images. Its median is '''
    + ', '.join(f'{peak[n, 1]:.0f}' for n in SIDES[2:-1]) + f' and {peak[last_side, 1]:.0f}\\,MB on one core at sides '
    + ', '.join(str(n) for n in SIDES[2:-1]) + f' and {last_side}, and {peak[last_side, MANY]:.0f}\\,MB on @MANYWORD@ cores at side {last_side}. '
    + f'A table of the binary64 costs of all pairs would take {8 * last_side ** 4 / 1e9:.0f}\\,GB at side {last_side}.\n')
text = text.replace('@MANYWORD@', 'sixteen').replace('@LASTSIDE@', str(last_side)).replace('@SPEEDFIRST@', summary[0][-1]).replace('@SPEEDLAST@', summary[-1][-1])

# Other CPU solvers on the same instances: every outcome is frozen, including errors, timeouts and skips.
EXT = [json.loads(s) for s in (ROOT / 'dotmark_solvers.jsonl').read_text().splitlines()]
START = {(r['command'], int(r['threads'])): r for r in csv.DictReader((ROOT / 'process_start.csv').open())}
METHODS = ('gridot', 'matryoshka', 'network_simplex', 'shielding', 'bspot')
EXACT = METHODS[:3]
NAMES = {'deblais': r'\lib{}', 'gridot': 'GridOT', 'matryoshka': 'MatryoshkaIIO',
         'network_simplex': 'Bonneel', 'shielding': 'R shielding', 'bspot': 'BSP-OT'}
LEGEND = dict(NAMES, deblais='deblais', network_simplex='Bonneel')
# The names in running text.
PROSE = dict(NAMES, network_simplex="Bonneel's solver")
say = lambda k: WORDS[k] if k <= 10 else str(k)
STYLE = {'deblais': (DEBLAIS, 'o'), 'gridot': ('#315a9e', 's'), 'matryoshka': ('#b5891b', 'D'),
         'network_simplex': ('#9b421e', '^'), 'shielding': ('#d0608f', 'v'), 'bspot': ('#7b4f9e', 'P'), 'pot': ('#e08a00', 'X')}
PAIRS = list(itertools.combinations(range(1001, 1011), 2))
CPUNAME = '2 x AMD EPYC 9655 96-Core Processor'
assert len(EXT) == DOT['external_rows'] == len(METHODS) * 2 * (450 + 4 * len(classes))
ext = {m: {} for m in METHODS}
for r in EXT:
    key = r['class'], r['n'], r['first'], r['second'], r['threads']
    assert key not in ext[r['method']] and r['cpu'] == CPUNAME and r['node'] == NODE[r['class']]
    assert r['status'] in ('returned', 'error', 'memory_limit', 'timeout', 'skipped')
    if r['status'] == 'returned':
        assert len(r['cpus']) == r['threads'] and r['negative_mass'] == 0
        assert r['cpus'] == cpu[key]['cpus']
        assert math.isfinite(r['wall_seconds']) and r['wall_seconds'] > 0 and math.isfinite(r['cost'])
    ext[r['method']][key] = r
layout = {(c, 32, a, b, t) for c in classes for a, b in PAIRS for t in (1, MANY)} | \
         {(c, n, 1001, 1002, t) for c in classes for n in SIDES[1:] for t in (1, MANY)}
assert all(set(ext[m]) == layout for m in METHODS)
runs = dict(ext, deblais=cpu)

def keys(n, t):
    return [(c, n, a, b, t) for c in classes for a, b in (PAIRS if n == 32 else [(1001, 1002)])]

def fixed(n, t):
    # Pair 1001-1002 of each class: the cases scheduled at every side.
    return [(c, n, 1001, 1002, t) for c in classes]

def ok(m, k):
    return m == 'deblais' or runs[m][k]['status'] == 'returned'

def rel(m, k):
    ref = cpu[k[:4] + (1,)]['cost']
    return (runs[m][k]['cost'] - ref) / ref

def wall(m, n, t, cases=keys):
    return [runs[m][k]['wall_seconds'] for k in cases(n, t) if ok(m, k)]

def med(m, n, t, cases=keys):
    return st.median(wall(m, n, t, cases))

def wins(m, n, t):
    # Cases on which the deblais call was faster than solver m.
    return sum(cpu[k]['wall_seconds'] < runs[m][k]['wall_seconds'] for k in keys(n, t) if ok(m, k))

def beats(m, n, t):
    # Cases on which solver m returned and was faster than the deblais call.
    return sum(runs[m][k]['wall_seconds'] < cpu[k]['wall_seconds'] for k in keys(n, t) if ok(m, k))

def cpu_beats(m, n):
    # One-core cases on which solver m returned and used less CPU time than the deblais call.
    return sum(runs[m][k]['cpu_seconds'] < cpu[k]['cpu_seconds'] for k in keys(n, 1) if ok(m, k))

def paired(m, t):
    return st.median(runs[m][k]['wall_seconds'] / cpu[k]['wall_seconds'] for k in keys(32, t))

def matched(m, n, t):
    # Medians of deblais and of solver m on the cases where m returned.
    got = [k for k in keys(n, t) if ok(m, k)]
    return st.median(cpu[k]['wall_seconds'] for k in got), st.median(runs[m][k]['wall_seconds'] for k in got)

assert all(ok(m, k) for m in METHODS for k in keys(32, 1) + keys(32, MANY))
partial = sorted((m, n, t) for m in METHODS for n in SIDES for t in (1, MANY) if 0 < len(wall(m, n, t)) < len(keys(n, t)))

def listing(items):
    items = list(items)
    return items[0] if len(items) == 1 else ', '.join(items[:-1]) + ' and ' + items[-1]

def missing(m, n, t):
    return [k[0] for k in keys(n, t) if not ok(m, k)]

notes = []
SYMBOLS, mark = (r'\ast', r'\dagger', r'\ddagger', r'\S', r'\P'), {}

def returned_text(m, n, t, where):
    # Name the classes that returned or those that did not, whichever list is shorter.
    got = [k[0] for k in keys(n, t) if ok(m, k)]
    miss = missing(m, n, t)
    if not got:
        return f'no plan {where[0]}'
    if not miss:
        return f'a plan for every class {where[1]}'
    if len(miss) < len(got):
        return f'no plan for {listing(miss)} {where[0]}'
    return f'a plan only for {listing(got)} {where[1]}'

for m, n in sorted({(m, n) for m, n, t in partial}, key=lambda x: (x[1], METHODS.index(x[0]))):
    assert n > 32  # one pair per class
    mark[m, n] = SYMBOLS[len(mark)]
    if missing(m, n, 1) == missing(m, n, MANY):
        said = returned_text(m, n, 1, ('on either allocation', 'on both allocations'))
    else:
        said = returned_text(m, n, 1, ('on one core',) * 2) + ' and ' + returned_text(m, n, MANY, ('on sixteen cores',) * 2)
    notes.append(f'$^{mark[m, n]}$At side {n} {PROSE[m]} returned {said}.')
PARTIAL = (' ' + ' '.join(notes)) if notes else ''
rows = []
for t, title in ((1, 'One core'), (MANY, 'Sixteen cores')):
    if rows:
        rows.append(r'\addlinespace')
    rows.append(rf'\multicolumn{{7}}{{@{{}}l}}{{\itshape {title}}}\\')
    for m in ('deblais',) + METHODS:
        cells = []
        for n in SIDES:
            v = wall(m, n, t)
            cells.append('---' if not v else fmt(st.median(v)) + (r'\rlap{$^' + mark[m, n] + '$}' if (m, n, t) in partial else ''))
        rows.append([NAMES[m]] + cells + ['' if m == 'deblais' else fmt(paired(m, t))])
# Median over the calls of the share of CPU time in the recorded time of a call, side 32, one core.
cpu_share = {m: 100 * st.median(runs[m][k]['cpu_seconds'] / runs[m][k]['wall_seconds'] for k in keys(32, 1) if ok(m, k)) for m in ('bspot', 'gridot')}
assert cpu_share['bspot'] < 50
cpusolvers_table = table(r' & \multicolumn{5}{c}{Median time (s) at side} & Ratio\\\cmidrule(lr){2-6}' + '\n' + r'Solver & 32 & 64 & 128 & 256 & 512 & at 32\\', rows,
    r'Median times over the 450 pairs at side 32 and over pair 1001--1002 of each class, ten pairs, at larger sides. The programs scheduled for a pair shared its job and node. The times of the other solvers include process start and input and output; the \lib{} times cover \texttt{solve\_grid} only. The last column is the median over the 450 pairs at side 32 of the time ratio to \lib{} on the same allocation. A dash marks a side where no pair returned. At side 32 the recorded times of BSP-OT and GridOT include time off the CPU; the text gives their CPU times.' + PARTIAL,
    'tab:cpusolvers', 'lrrrrrr')
rows = []
deb = [(cpu[k]['cost'] - cpu[k[:4] + (1,)]['cost']) / cpu[k[:4] + (1,)]['cost'] for k in cpu if k[-1] == MANY]
rows.append([r'\lib{}, 16 cores', integer(len(deb)), 0, 0, scientific(min(deb), True), scientific(max(deb), True),
             scientific(max(r['marginal_l1'] for r in CPU if r['threads'] == MANY))])
quality = {}
outcome = lambda m, s: sum(r['status'] in s for r in ext[m].values())
for m in METHODS:
    got = [k for k in ext[m] if ok(m, k)]
    d = [rel(m, k) for k in got]
    quality[m] = dict(n=len(got), low=min(d), high=max(d), e1=max(ext[m][k]['marginal_l1'] for k in got),
                      sides=sorted({k[1] for k in got}))
    rows.append([NAMES[m], len(got), outcome(m, ('error', 'memory_limit', 'timeout')), outcome(m, ('skipped',)),
                 scientific(min(d), True, True), scientific(max(d), True, True), scientific(quality[m]['e1'])])
# No case was refused before launch by the memory limit: every memory-limit case ran.
assert all(r['wall_seconds'] > 1 for m in METHODS for r in ext[m].values() if r['status'] == 'memory_limit')
quality_table = table(r' & \multicolumn{3}{c}{Cases} & \multicolumn{2}{c}{Relative cost difference} & Largest\\\cmidrule(lr){2-4}\cmidrule(lr){5-6}' + '\n' + r'Solver & Returned & Failed & Skipped & Smallest & Largest & $e_1(P)$\\', rows,
    r'Outcomes and returned plans, evaluated by the same code. Each of the other solvers had 980 scheduled cases: 450 pairs at side 32 and ten at each larger side, on both allocations. A failed case ended with an error, allocation failures under the address-space limit included, or at the time limit; a skipped case was not started. The relative cost difference is taken from the cost $C_1$ of the one-core \lib{} plan of the same pair. The first row compares the sixteen-core \lib{} plans with the one-core plans on all 2\,250 instances.',
    'tab:cpuquality', '@{}lrrrrrr@{}', 'htbp')

fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.85), gridspec_kw={'width_ratios': (1, 1)})
ax = axes[0]
for m in ('deblais',) + METHODS:
    color, marker = STYLE[m]
    ns = [n for n in SIDES if wall(m, n, 1, fixed)]
    x = np.array(ns, float)**2
    ax.plot(x, [med(m, n, 1, fixed) for n in ns], '-', marker=marker, color=color, ms=4, lw=1.1, label=LEGEND[m], zorder=3)
    for n in ns:
        if (m, n, 1) in partial:
            ax.plot(n**2, med(m, n, 1, fixed), marker, mfc='white', mec=color, ms=4, mew=1, zorder=4)
color, marker = STYLE['deblais']
ax.plot(np.array(SIDES, float)**2, [med('deblais', n, MANY, fixed) for n in SIDES], '--', marker=marker, mfc='white', mec=color, color=color,
        ms=3.5, lw=1, label=f'deblais, {MANY} cores', zorder=3)
ax.set(xscale='log', yscale='log', ylabel='Median time (s)', xlabel='Image side')
ax.set_xticks(np.array(SIDES, float)**2, [str(n) for n in SIDES]); ax.xaxis.set_minor_locator(NullLocator()); ax.set_xlim(26.**2, 640.**2)
ax.yaxis.set_major_locator(FixedLocator([1e-3, 1e-2, .1, 1, 10, 100, 1000])); ax.yaxis.set_major_formatter(lambda v, _: f'{v:g}')
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_title('(a) Images 1001 and 1002 of each class', loc='left')
ax = axes[1]
FLOOR = 1e-16
lo, hi = (np.percentile(wall('deblais', 32, 1), q) for q in (10, 90))
ax.axvspan(lo, hi, color=STYLE['deblais'][0], alpha=.12, lw=0)
ax.axvline(med('deblais', 32, 1), color=STYLE['deblais'][0], lw=1.1)
ax.text(hi * 1.12, 1e-10, 'deblais\n(cost reference)', color='0.2', fontsize=7, va='center', ha='left', linespacing=1.15)
SHORT = dict(LEGEND, network_simplex='Bonneel', shielding='R shielding')
for m in METHODS:
    color, marker = STYLE[m]
    t = wall(m, 32, 1)
    d = np.maximum(np.abs([rel(m, k) for k in keys(32, 1)]), FLOOR)
    x, y = st.median(t), np.median(d)
    ax.plot([np.percentile(t, 10), np.percentile(t, 90)], [y, y], color=color, lw=1)
    ax.plot([x, x], [np.percentile(d, 10), np.percentile(d, 90)], color=color, lw=1)
    ax.plot(x, y, marker, color=color, ms=4.5, mec='white', mew=.6, zorder=3)
    dx, ha = {'gridot': (-5, 'right'), 'shielding': (-5, 'right'), 'bspot': (6, 'left')}.get(m, (5, 'left'))
    ax.annotate(SHORT[m], (x, y), xytext=(dx, 3 if m != 'bspot' else -9), textcoords='offset points', fontsize=7, color='0.2', ha=ha, va='bottom')
ax.set(xscale='log', yscale='log', xlim=(.002, 1.2), ylim=(FLOOR / 3, 30), xlabel='Time (s)',
       ylabel='Relative difference\nfrom the deblais cost')
ax.xaxis.set_major_locator(FixedLocator([.003, .01, .03, .1, .3, 1])); ax.xaxis.set_major_formatter(lambda v, _: f'{v:g}')
ax.xaxis.set_minor_formatter(NullFormatter()); ax.xaxis.set_minor_locator(NullLocator())
ax.yaxis.set_major_locator(FixedLocator([1e-16, 1e-12, 1e-8, 1e-4, 1]))
ax.yaxis.set_minor_locator(NullLocator())
ax.set_title('(b) Side 32, one core, 450 pairs', loc='left')
for a in axes: style(a)
axes[1].grid(axis='x', alpha=.2)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(.5, 1.0), columnspacing=1.4, handlelength=2.4)
fig.tight_layout(w_pad=1.6, rect=(0, 0, 1, .82))
fig.savefig(PAPER / 'cpusolvers.pdf', metadata={'CreationDate': None, 'ModDate': None})
plt.close(fig)

# Outcomes other than a returned plan, by program, cause and side.
def cause(r):
    if r['status'] == 'timeout':
        return 'reached the time limit'
    if r['status'] == 'memory_limit' and 'exit_code' not in r:
        return 'was not started: its dense cost matrix alone exceeds the memory bound'
    message = r.get('message', '')
    if r['status'] == 'memory_limit' or message.endswith('std::bad_alloc'):
        return 'reported an allocation failure'
    if r['exit_code'] == -11:
        return 'stopped with a segmentation fault'
    if r['exit_code'] == -6:
        return 'aborted with a glibc heap-consistency error' if re.search(r'corrupt|malloc|free\(\)', message) else 'aborted'
    return f"stopped with exit code {r['exit_code']}"

# Every memory-limit case ran and reported std::bad_alloc; none was refused before launch.
assert all(r['wall_seconds'] > 1 and r.get('message', '').endswith('std::bad_alloc') for r in EXT if r['status'] == 'memory_limit')
failed = defaultdict(list)
for r in EXT:
    if r['status'] in ('error', 'memory_limit', 'timeout'):
        failed[r['method'], cause(r), r['n']].append(r)
# The bound is 90% of the memory of the node that ran the call; the nodes have one of a few sizes.
limits = defaultdict(set)
for r in EXT:
    if r.get('limit_bytes'):
        limits[round(r['limit_bytes'] / 2**30, -1)].add(r['limit_bytes'])
assert all(max(v) / min(v) < 1.001 for v in limits.values())

def failure_text(m, why, n, rs):
    def where(cls):
        return 'every class' if len(cls) == len(classes) else (listing(cls) if len(cls) <= 3 else f'{WORDS[len(cls)]} classes')
    cases = {t: {(r['class'], r['first'], r['second']) for r in rs if r['threads'] == t} for t in (1, MANY)}
    if cases[1] == cases[MANY]:
        place = f'{where(sorted({c for c, _, _ in cases[1]}))} at side {n} on both allocations'
    else:
        place = ' and '.join(f"{where(sorted({c for c, _, _ in cases[t]}))} at side {n} on {'one core' if t == 1 else 'sixteen cores'}"
                             for t in (1, MANY) if cases[t])
    times = [r['wall_seconds'] for r in rs if r.get('wall_seconds')]
    after = '' if not times or any(r['status'] == 'timeout' for r in rs) else (
        f' after {fmt(min(times))}\\,s' if fmt(min(times)) == fmt(max(times)) else f' after {fmt(min(times))} to {fmt(max(times))}\\,s')
    return f'{why} on {place}{after}'

# One sentence per program: its outcomes by cause and side, joined.
failure_parts = defaultdict(list)
for (m, why, n), rs in sorted(failed.items(), key=lambda x: (METHODS.index(x[0][0]), x[0][2])):
    failure_parts[m].append(failure_text(m, why, n, rs))
assert all(len(parts) <= 2 for parts in failure_parts.values())
failures = [f'{PROSE[m]} ' + ', and '.join(parts) for m, parts in failure_parts.items()]
skipped = collections.Counter(r['method'] for r in EXT if r['status'] == 'skipped')
assert all(round(min(v) / 1e9) == round(max(v) / 1e9) for v in limits.values())
sizes = [integer(round(min(limits[k]) / 1e9)) for k in sorted(limits)]
memory_limit = f'Each call ran under an address-space limit of 90\\% of the memory of its node, {" or ".join(sizes)}\\,GB. ' if limits else ''
default = META['matryoshka_512_default_build']['records']
assert len(default) == 2 * len(classes) and all(r['status'] == 'error' and 'ERT value too large' in r['message'] for r in default)
matry512 = [r for r in EXT if r['method'] == 'matryoshka' and r['n'] == 512 and r['status'] != 'returned']
default_text = (f" At side 512 MatryoshkaIIO uses the build with the prescribed tolerance. Separate jobs on {WORDS[len({r['node'] for r in default})]} nodes of the same model ran the default build on the same twenty cases; "
                f"it stopped after {min(r['wall_seconds'] for r in default):.0f} to {max(r['wall_seconds'] for r in default):.0f}\\,s with the message "
                r"``ERT value too large \dots\ set a smaller Eps.\ value''.") if matry512 else ''

exact = max(max(abs(quality[m]['low']), abs(quality[m]['high'])) for m in EXACT)
# Instances, as distinct pairs and sides, on which at least one exact solver, and all three, returned.
inst = sorted({k[:4] for k in layout})
anyexact = sum(any(ok(m, k + (t,)) for m in EXACT for t in (1, MANY)) for k in inst)
allexact = sum(all(ok(m, k + (t,)) for m in EXACT for t in (1, MANY)) for k in inst)
# The BSP-OT sentences assume a returned coupling at every side and allocation.
assert all(any(ok('bspot', k) for k in keys(n, t)) for n in SIDES for t in (1, MANY)), 'a BSP-OT group returned nothing'
bsp = {t: {n: st.median(rel('bspot', k) for k in keys(n, t) if ok('bspot', k)) for n in SIDES} for t in (1, MANY)}
bsp_returned = sum(ok('bspot', k) for n in SIDES for t in (1, MANY) for k in keys(n, t))
sh_rel = max(abs(quality['shielding']['low']), abs(quality['shielding']['high']))
# From side 128: the comparisons with an exact solver that returned, and those deblais did not win.
compared = [(m, k) for m in EXACT for n in SIDES[2:] for t in (1, MANY) for k in keys(n, t) if ok(m, k)]
losses = [(m, k) for m, k in compared if cpu[k]['wall_seconds'] >= runs[m][k]['wall_seconds']]
def tally(t):
    # The comparisons on one allocation that the deblais call won, as 'all 60' or '58 of the 59'.
    group = [c for c in compared if c[1][-1] == t]
    won = len(group) - sum(c in losses for c in group)
    return f'all {len(group)}' if won == len(group) else f'{won} of the {len(group)}'

# GridOT and MatryoshkaIIO are sequential: the sentence below says so of the sixteen-core comparisons.
assert all(k[-1] in (1, MANY) for m, k in compared)
loss_text = (f'From side 128, the \\lib{{}} call had the shorter recorded time in {tally(1)} one-core comparisons with a returned plan from an exact solver, '
             f'and in {tally(MANY)} on sixteen cores, where GridOT and MatryoshkaIIO remain sequential.')
if losses:
    loss_text = (loss_text + ' '
                 + ('The exceptions are ' if len(losses) > 1 else 'The exception is ')
                 + listing([f"{k[0]} 1001--1002 at side {k[1]} on {'one core' if k[-1] == 1 else 'sixteen cores'}, {fmt(cpu[k]['wall_seconds'])}\\,s against {fmt(runs[m][k]['wall_seconds'])}\\,s for {NAMES[m]}" for m, k in losses]) + '.')
below = [k for k in ext['shielding'] if ok('shielding', k) and rel('shielding', k) < 0]
below_inst = len({k[:4] for k in below})
# The smallest complete call at side 32, against the medians from side 128.
floor = {m: min(wall(m, 32, 1)) for m in METHODS}
small = [(m, n, t) for m in METHODS if m != 'bspot' for n in SIDES[2:] for t in (1, MANY) if wall(m, n, t)]
assert max(floor[m] / med(m, n, t) for m, n, t in small) < .01
# Sequential programs: the two allocations of one pair repeat the same computation.
noise = {m: [ext[m][k[:4] + (MANY,)]['wall_seconds'] / ext[m][k]['wall_seconds'] for k in keys(32, 1)] for m in ('gridot', 'matryoshka')}
noise_text = ' and '.join(f"{st.median(v):.2f} for {NAMES[m]} (10th to 90th percentiles {np.percentile(v, 10):.2f} to {np.percentile(v, 90):.2f})" for m, v in noise.items())
ctl = lambda c, f: float(START[c, 1][f])
outcome_total = lambda *s: sum(r['status'] in s for r in EXT)
assert outcome_total('returned', 'error', 'memory_limit', 'timeout', 'skipped') == len(EXT)
COMPILED = ('gridot', 'network_simplex', 'bspot', 'matryoshka')
# The jobs overlapped in time when the first one ended after the last one started.
spans = {c: (min(r['timestamp'] for r in CPU if r['class'] == c), max(r['timestamp'] for r in CPU if r['class'] == c)) for c in classes}
concurrent = min(e for _, e in spans.values()) > max(b for b, _ in spans.values())
text += r'''
\subsection{Other CPU solvers on the same instances}\label{sec:cpusolvers}
Five other programs ran on these instances with the same pinning and allocations: Bonneel's network simplex~\cite{bonneel} on the complete bipartite graph between active pixels; GridOT~\cite{gridot}, which runs a network simplex on the shielding neighborhoods of the grid; MatryoshkaIIO~\cite{iio,matryoshkapaper,matryoshka}, its authors' implementation of the Iterated Inside Out method for DOTmark; the shielding method~\cite{schmitzer} of the R package \texttt{transport}~\cite{rtransport}; and BSP-OT~\cite{bspot}. We call the first three the exact solvers: they solve the unregularized problem on the given masses, Bonneel's solver and GridOT in 64-bit integer arithmetic and MatryoshkaIIO in floating point with a tolerance. Each program had 980 scheduled cases: the 450 pairs at side 32 and pair 1001--1002 of each class at sides 64 to 512, on one core and on sixteen. They ran in the job of their class, on the node of the \lib{} calls: for each pair and side scheduled for all six programs, the job took \lib{} and then each of the five programs in turn, on one core and then on sixteen. A case was skipped when the same pair and allocation returned no plan at a smaller side, or when the program had already timed out on two other classes at the same side and allocation@ORDER@. Each call had a limit of 3\,600\,s, which covers the Python process that launches the program and checks its plan. Every returned plan was normalized and evaluated by the code that evaluates the plans of \lib{}. We write $C_1$ for the cost of the one-core \lib{} plan of the same pair, so evaluated; $V$ remains the optimal value of~\eqref{eq:lp}.

\textbf{Problems solved.}
Bonneel's solver and GridOT receive the integer DOTmark masses and integer squared distances in grid units. MatryoshkaIIO reads the same integer masses from a text file and writes the positive flows of its plan as text through a local patch. R shielding normalizes each image. When the smallest pixel of either image is below $10^{-9}$ of the total mass, as a zero pixel is, version 0.15-4 adds the shortfall to every pixel of both images. It then rounds the masses to integers of total $10^9$, adjusting the rounding by randomly placed units; our wrapper fixes the seed to 1. R shielding then applies an exact transport method to these perturbed integer marginals. BSP-OT is an approximate method. Our wrapper calls its function \texttt{computeBSPOTCoupling} once, which builds one coupling by a sequential recursion with random pivots and no fixed seed; the merging of several couplings that lowers the cost in~\cite{bspot} is not used.

\textbf{Builds and threads.}
GridOT and MatryoshkaIIO are sequential programs, and R shielding ignores its thread argument, which applies only to another method of the package. For these three programs the two allocations differ only in the cores allowed. Bonneel's solver uses OpenMP. \mbox{BSP-OT} is compiled with OpenMP, and its coupling function recurses sequentially@BSPEXTRA@. With g++ 14.2 and \texttt{-DNDEBUG}, GridOT and BSP-OT are compiled at \texttt{-O3 -march=native}, GridOT against LEMON, and Bonneel's solver with the flags of its Makefile, \texttt{-Ofast} among them, and \texttt{-march=native}. MatryoshkaIIO is built by its own Makefile, at \texttt{-O3} without \texttt{-march}. Its instructions prescribe a tolerance \texttt{MYEPS} of $10^{-12}$ instead of the default $10^{-9}$ for the side-512 instances, and side 512 uses a second build with that value. The \lib{} wheel targets \texttt{x86-64-v3} rather than the native instruction set. The references give the revisions.

\textbf{Timers.}
For \lib{} the timer is that of Section~\ref{sec:dotmark}. For the other programs it surrounds the whole child process: its start, reading the images, the solve and writing the plan to a file. The work outside the solve depends on the interface. Our wrapper of Bonneel's solver sets the cost of every arc of the complete bipartite graph and reads the flow of every arc to extract the plan. MatryoshkaIIO reads its text input, written before the timer starts, and writes its plan as text. R starts its interpreter and loads the package. The fastest complete call at side 32 on one core took @FLOORS@. From side 128, on either allocation, this fastest call is below 1\% of each returned median of each program except BSP-OT, whose solves remain short. The measurements do not separate the solve from the input, set-up and output work, which grows with the size. A control job, run after the campaign on a whole node of the same model, timed each program on a $2\times2$ pair (\path{reproduction/process_start.csv}). On one core, the fastest of its 20 runs took @CTLLOW@ to @CTLHIGH@\,ms for the compiled programs, and starting R and loading \texttt{transport} took at least @CTLR@\,s@RCOMPARE@. Measured at another time, on another node, these costs give only an order of magnitude of the fixed part of a call. The same job timed 100 interleaved one-core calls each of BSP-OT and GridOT on CauchyDensity 1001--1002 at side 32, with the program, both images and the plan either on the network file system that held the campaign directory, as in the campaign, or copied to a file system in node memory. @FILES@
'''
# Cases skipped on one allocation that returned on the other.
crossed = sorted((m, k) for m in METHODS for k, r in ext[m].items() if r['status'] == 'skipped' and ext[m][k[:4] + (MANY if k[4] == 1 else 1,)]['status'] == 'returned')
ALLOC = {1: ('one core', 'sixteen'), MANY: ('sixteen cores', 'one')}
crossed_text = (f': {PROSE[crossed[0][0]]} was skipped on {crossed[0][1][0]} at side {crossed[0][1][1]} on {ALLOC[crossed[0][1][4]][0]} but ran on {ALLOC[crossed[0][1][4]][1]}' if len(crossed) == 1
                else f': {len(crossed)} cases were skipped on one allocation but ran on the other' if crossed else '')
# The rule depends on the order of the jobs whenever a skipped case returned on the other allocation.
order_text = ('; the ten jobs ran at the same time, so this second rule depends on the order in which they reached a side' if concurrent
              else '; this second rule depends on the order in which the jobs reached a side' if crossed else '')
text = text.replace('@ORDER@', order_text + crossed_text)
extra = [1000 * (med('bspot', n, MANY) - med('bspot', n, 1)) for n in SIDES]
text = text.replace('@BSPEXTRA@', f'; its sixteen-core medians are nevertheless {min(extra):.0f} to {max(extra):.0f}\\,ms longer than its one-core medians at every side, which the records do not explain' if min(extra) > 0 else '')
text = text.replace('@FLOORS@', ', '.join(f'{fmt(floor[m] * 1000)}\\,ms for {PROSE[m]}' for m in ('bspot', 'gridot', 'network_simplex', 'matryoshka'))
                    + f" and {fmt(floor['shielding'])}\\,s for R shielding")
text = text.replace('@CTLLOW@', f"{min(ctl(c, 'min_seconds') for c in COMPILED) * 1000:.1f}").replace('@CTLHIGH@', f"{max(ctl(c, 'min_seconds') for c in COMPILED) * 1000:.1f}")
rload = int(ctl('rscript_transport', 'min_seconds') * 100) / 100
text = text.replace('@CTLR@', f'{rload:.2f}').replace('@RCOMPARE@', ', more than the fastest complete R call of the campaign' if rload > floor['shielding'] else '')
# The same side-32 calls with their files on the network file system or in node memory.
fs = {(m, p): {f: 1000 * float(v) for f, v in START[f'{m}_side32_{p}', 1].items() if f.endswith('seconds')}
      for m in ('bspot', 'gridot') for p in ('home', 'tmp')}
# The waits are not computation: the CPU time of a call does not depend on where its files are.
cpu_shift = max(abs(fs[m, 'home']['median_cpu_seconds'] - fs[m, 'tmp']['median_cpu_seconds']) for m in ('bspot', 'gridot'))
assert cpu_shift < .5
# The control establishes the effect of file placement on the latency of a call; the campaign
# did not measure waiting, only elapsed and CPU time, so its excess is reported as such.
waited = {m: sum(runs[m][k]['wall_seconds'] - runs[m][k]['cpu_seconds'] > .005 for k in keys(32, 1)) for m in ('bspot', 'gridot')}
excess = {m: 1000 * st.median(runs[m][k]['wall_seconds'] - runs[m][k]['cpu_seconds'] for k in keys(32, 1)) for m in ('bspot', 'gridot')}
gain = {m: fs[m, 'home']['median_seconds'] - fs[m, 'tmp']['median_seconds'] for m in ('bspot', 'gridot')}
assert all(ok(m, k) for m in waited for k in keys(32, 1)) and min(gain.values()) > 10 * cpu_shift and min(waited.values()) > len(keys(32, 1)) / 2
ms = lambda f, p: ' and '.join(f"{fs[m, p][f]:.1f}" for m in ('bspot', 'gridot'))
text = text.replace('@FILES@', f"The median elapsed times were {ms('median_seconds', 'home')}\\,ms for BSP-OT and GridOT with the files on the network file system, against {ms('median_seconds', 'tmp')}\\,ms in memory, and the 90th percentiles {ms('p90_seconds', 'home')}\\,ms against {ms('p90_seconds', 'tmp')}\\,ms. The median CPU times of the calls differ by about {cpu_shift:.1f}\\,ms between the two places, so on this pair the network file system increased the median elapsed time by about {gain['bspot']:.1f} and {gain['gridot']:.1f}\\,ms without a matching increase in CPU time. "
                    f"The campaign did not measure waiting directly. At side 32 on one core, the elapsed time of a call exceeded its CPU time by {excess['bspot']:.1f} and {excess['gridot']:.1f}\\,ms in the median for BSP-OT and GridOT, and by more than 5\\,ms on {waited['bspot']} and {waited['gridot']} of their {len(keys(32, 1))} calls. The latency added in the control is {100 * gain['bspot'] / excess['bspot']:.0f} and {100 * gain['gridot'] / excess['gridot']:.0f}\\% of these median excesses; the campaign ran on other nodes under other loads, and the measurements do not identify the rest. "
                    "The CPU time of a campaign call also includes that of the launching process, which can only reduce this excess; in the control it is that of the child process alone.")
text += cpusolvers_table
text += r'''
\fig{\includegraphics[width=\linewidth]{cpusolvers.pdf}}{The six CPU solvers on the same instances. (a) Median times over pair 1001--1002 of each class, the pairs scheduled at every side, on one core, and for \lib{} also on sixteen cores (dashed). A curve ends at the last side where a pair returned@OPEN@. The times of the other solvers include process start and input and output. (b) Median absolute relative difference between the cost of a solver and the cost $C_1$ of the one-core \lib{} plan of the same pair, against the median time, with 10th to 90th percentile bars in both directions, over the 450 pairs at side 32 on one core. Differences below $10^{-16}$, including zero, are drawn at $10^{-16}$. \lib{} is the reference of this difference and has no ordinate: the vertical line and the band are the median and the 10th to 90th percentiles of its times.}{fig:cpusolvers}
'''
text = text.replace('@OPEN@', '; on the solid curves, an open marker is a median over fewer than ten pairs' if any(t == 1 for _, _, t in partial) else '')
def versus_gridot(n):
    # One-core medians of deblais and GridOT over the pairs of side n on which GridOT returned.
    got = [k for k in keys(n, 1) if ok('gridot', k)]
    if not got:
        return f'At side {n} GridOT returned on no pair on one core, so no paired median is available'
    where = f'At side {n}' if len(got) == len(keys(n, 1)) else f'On the {WORDS[len(got)]} pairs where GridOT returned at side {n}'
    mine, theirs = matched('gridot', n, 1)
    return f'{where} the one-core medians are {fmt(mine)}\\,s for \\lib{{}} and {fmt(theirs)}\\,s for GridOT'

set512 = [k for k in keys(512, 1) if ok('gridot', k)]
s512 = versus_gridot(512) + (f", and \\lib{{}} took {fmt(st.median(cpu[k[:4] + (MANY,)]['wall_seconds'] for k in set512))}\\,s on the same pairs on sixteen cores" if set512 else '')
slower = sorted(('matryoshka', 'network_simplex', 'shielding'), key=lambda m: (-beats(m, 32, 1), METHODS.index(m)))
faster_on = lambda k: 'none' if k == 0 else say(k)
if not any(beats(m, 32, 1) for m in slower):
    slower_text = f'None of the other three programs, {PROSE[slower[0]]}, {PROSE[slower[1]]} and {PROSE[slower[2]]}, was faster on any pair. '
else:
    slower_text = (f'Of the other programs, {PROSE[slower[0]]} was faster on {faster_on(beats(slower[0], 32, 1))}, '
                   + ' and '.join(f'{PROSE[m]} on {faster_on(beats(m, 32, 1))}' for m in slower[1:]) + '. ')
# CPU times on one core leave out the waits for the network file system.
cpu_ms = lambda m, n: 1000 * st.median(runs[m][k]['cpu_seconds'] for k in keys(n, 1) if ok(m, k))
bsp_cpu = [cpu_ms('bspot', n) for n in SIDES[:3]]
assert bsp_cpu == sorted(bsp_cpu) and med('bspot', 32, 1) > med('bspot', 64, 1)
assert all(cpu_ms(m, 32) < 500 * med(m, 32, 1) for m in ('bspot', 'gridot'))
all_of = lambda k: f'all {k}' if k == len(keys(32, 1)) else str(k)
bsp_text = (f"BSP-OT took {fmt(med('bspot', 32, 1))}\\,s and was faster on {beats('bspot', 32, 1)}; its CPU time was below that of \\lib{{}} on {all_of(cpu_beats('bspot', 32))} pairs, with a median of {cpu_ms('bspot', 32):.1f}\\,ms. "
            f"Its median CPU time grows with the side, {bsp_cpu[0]:.1f}, {bsp_cpu[1]:.1f} and {bsp_cpu[2]:.1f}\\,ms at sides 32, 64 and 128, whereas its median recorded time is longer at side 32 than at side 64: "
            f"at side 32 on one core, the median share of CPU time in the recorded time of a call is {cpu_share['bspot']:.0f}\\% for BSP-OT and {cpu_share['gridot']:.0f}\\% for GridOT. The rest is time off the CPU, part of which the control described under Timers attributes to the network file system. ")
text += rf'''
\textbf{{Times.}}
Table~\ref{{tab:cpusolvers}} gives the medians; Figure~\ref{{fig:cpusolvers}}(a) plots those of the ten pairs scheduled at every side. On one core at side 32, GridOT took {fmt(med('gridot', 32, 1))}\,s per pair against {fmt(med('deblais', 32, 1))}\,s for \lib{{}}, and was faster on {beats('gridot', 32, 1)} of the 450 pairs. Its CPU time, which leaves out waiting but includes process start and file input and output, was below that of \lib{{}} on {cpu_beats('gridot', 32)} of them; the median CPU times are {cpu_ms('gridot', 32):.1f}\,ms for GridOT and {cpu_ms('deblais', 32):.1f}\,ms for \lib{{}}. {bsp_text}{slower_text}At side 64 \lib{{}} was faster than GridOT on {WORDS[wins('gridot', 64, 1)]} of the ten pairs. On sixteen cores at side 32, GridOT was faster than \lib{{}} on {faster_on(beats('gridot', 32, MANY))} pairs and MatryoshkaIIO on {faster_on(beats('matryoshka', 32, MANY))}; at side 64 \lib{{}} was faster than GridOT on {WORDS[wins('gridot', 64, MANY)]} of the ten pairs.

{loss_text} {versus_gridot(256)}. {s512}. MatryoshkaIIO took {fmt(med('matryoshka', 256, 1))}\,s at side 256 and Bonneel's solver {fmt(med('network_simplex', 128, 1))}\,s at side 128. At side 32 Bonneel's solver took {fmt(med('network_simplex', 32, MANY))}\,s on sixteen cores against {fmt(med('network_simplex', 32, 1))}\,s on one; at side 128 it was {med('network_simplex', 128, 1) / med('network_simplex', 128, MANY):.1f} times faster on sixteen. The largest median BSP-OT time is {fmt(max(med('bspot', n, t) for n in SIDES for t in (1, MANY)))}\,s, and its slowest returned call took {fmt(max(r['wall_seconds'] for r in ext['bspot'].values() if r['status'] == 'returned'))}\,s.

Each launched case was timed once, so an individual comparison has no repeated timing. The sequential programs give a measure of the noise: at side 32 the ratio of their sixteen-core to one-core times on the same pair has median {noise_text}.

\textbf{{Costs.}}
On every case where they returned, the costs of the three exact solvers agree with $C_1$ {f'to within ${ceiling(exact)}$, relatively' if exact else 'at the recorded precision'} (Table~\ref{{tab:cpuquality}}). At least one of them returned a plan, on one allocation or both, on {anyexact} of the {len(inst)} instances on which they were scheduled, and all three returned on both allocations on {allexact}. This is agreement of evaluated floating-point costs: the records keep no exact integer objective or independent dual bound. The sixteen-core \lib{{}} costs differ from the one-core costs by at most ${ceiling(max(map(abs, deb)))}$, relatively. The R shielding costs differ from $C_1$ by at most ${ceiling(sh_rel)}$, relatively, and lie below it on {below_inst} of {len({k[:4] for k in ext['shielding'] if ok('shielding', k)})} instances, {len(below)} of {quality['shielding']['n']} calls, with $e_1$ up to ${ceiling(quality['shielding']['e1'])}$. The R shielding plan has the marginals of the perturbed problem, so its cost need not be an upper bound on $V$. The single BSP-OT couplings have $e_1$ up to ${ceiling(quality['bspot']['e1'])}$. Their median excess over $C_1$ at each side, over the {integer(bsp_returned)} returned couplings, ranges from {100 * min(bsp[1].values()):.1f} to {100 * max(bsp[1].values()):.1f}\% on one core and from {100 * min(bsp[MANY].values()):.1f} to {100 * max(bsp[MANY].values()):.1f}\% on sixteen. Each case is a single unseeded draw. The largest BSP-OT cost is {quality['bspot']['high'] + 1:.2f} times $C_1$.

\textbf{{Failures.}}
{memory_limit}{'. '.join(failures)}.{default_text} In all, the {integer(len(EXT))} scheduled cases gave {integer(outcome_total('returned'))} returned plans, {outcome_total('error', 'memory_limit')} errors, {outcome_total('memory_limit')} of them allocation failures under the address-space limit, {WORDS[outcome_total('timeout')] if outcome_total('timeout') <= 10 else outcome_total('timeout')} timeouts and {outcome_total('skipped')} skipped cases.

These measurements give the elapsed time of each program through the interface and output path described above, in one configuration. They do not compare the algorithms at equal implementation effort, and above side 32 they cover one pair per class.
'''
text += quality_table
selected = [r for r in GPU if r['class']=='WhiteNoise' and (r['first'],r['second'])==('1001','1002')]
gpu = {(r['method'],int(r['n'])):r for r in selected}
# One returned observation per method and side, with nonnegative plans, before the repair bound applies.
assert set(gpu) == {('halo', n) for n in SIDES} | {('hot', n) for n in (32, 64, 128)}
assert len(gpu) == len(selected) and all(r['status'] == 'returned' and r['usable'] == 'True' and float(r['negative_mass']) == 0 for r in selected)
hot = sorted(n for (m, n), r in gpu.items() if m == 'hot')
assert all(gpu['hot', n]['status'] == 'returned' and gpu['hot', n]['recovery'] == 'dense' for n in hot)
text += r'''
\subsection{CPU and GPU returns on a common image pair}\label{sec:pair}
The GPU comparison uses one image pair, images 1001 and 1002 of WhiteNoise, at all five sides and both CPU allocations. The HALO~\cite{halo,cupdlpx} and HOT~\cite{hot} observations come from a separate campaign on a workstation with an NVIDIA GeForce RTX 5090 and an eight-core Intel i7-9700K, so CPU and GPU times are taken on different machines. GPU elapsed times include return of the coupling. HALO runs with its cuPDLPx backend and default settings, and HOT with tolerance $10^{-6}$. The HOT revision was not recorded with these observations. The calls ran in separate sessions, and each entry below is one observation. The GPU processes had eight CPU threads available. HOT completed at sides @HOT@ only; each of its couplings is recovered with the dense routine of its authors. These runs stopped after @HOTRUNS@, below the tolerance. Table~\ref{tab:pair} gives the times and Table~\ref{tab:gpu-quality} the costs of the returned couplings.
'''
# The stopping residual and the iteration count that HOT reported at each of its sides.
hot_kkt = [float(gpu['hot', n]['kkt']) for n in hot]
hot_iterations = [int(float(gpu['hot', n]['iterations'])) for n in hot]
assert 0 < min(hot_kkt) and max(hot_kkt) < 1e-6 and len(hot) > 1
assert text.count('@HOT@') == text.count('@HOTRUNS@') == 1
text = text.replace('@HOT@', listing(map(str, hot))).replace(
    '@HOTRUNS@', f'{listing(map(integer, hot_iterations))} iterations, with reported KKT residuals between {scientific(min(hot_kkt))} and {scientific(max(hot_kkt))}')
white = lambda n,t: cpu['WhiteNoise',n,1001,1002,t]
rows=[]
for n in SIDES:
    rows.append([n,fmt(white(n,1)['wall_seconds']),fmt(white(n,MANY)['wall_seconds'])]+[fmt(float(gpu[m,n]['wall_seconds'])) if (m,n) in gpu else '---' for m in ['halo','hot']])
text += table(r' & \multicolumn{2}{c}{\lib{} (s)} & \multicolumn{2}{c}{GPU (s)}\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}' + '\n' + r'Side & 1 core & ' + f'{MANY} cores' + r' & HALO & HOT\\',rows,
    r'WhiteNoise 1001--1002: \lib{} on an AMD EPYC 9655 node, HALO and HOT on the RTX 5090. A dash marks a side with no completed HOT observation.', 'tab:pair', 'rrrrr')
rows=[]
quality={}
for (m,n),r in sorted(gpu.items(),key=lambda x:(x[0][1],x[0][0])):
    cost=float(r['cost']); ref=white(n,1)['cost']; e1=float(r['marginal_l1'])
    reported=(float(r['reported_cost'])-ref)/ref if r['reported_cost'] else None
    allowance=2*(1-1/n)**2*e1/ref
    quality[m,n]=dict(returned=(cost-ref)/ref,reported=reported,e1=e1,allowance=allowance,
                      seconds=float(r['wall_seconds']),recovery=float(r['recovery_seconds'] or 0))
    rows.append([n,m.upper(),scientific(reported,True,True) if reported is not None else '---',scientific((cost-ref)/ref,True,True),scientific(e1),fmt(allowance)])
text += table(['Side', 'GPU solver', 'Reported objective', 'Coupling cost', '$e_1(P)$', r'$C_{\max}e_1/C_1$'],rows,
    r'Signed cost differences relative to the matching one-core \lib{} cost $C_1$, on normalized masses: the objective reported by the solver, where one was recorded, and the cost of the returned coupling. The last column is the repair allowance of the bound given in the text, relative to $C_1$.', 'tab:gpu-quality', 'rlrrrr')
halo, hot = quality['halo',512], quality['hot',128]
below = [n for (m,n),q in sorted(quality.items()) if m=='halo' and q['returned']<0]
assert all(quality['halo', n]['e1'] > 0 for n in below)
# The three other solvers that target the unregularized optimum, on the case where HALO costs less than C_1.
# Their agreement with C_1 is not a lower bound on V, so the cause of the deficit stays conditional.
EXACT = ('gridot', 'matryoshka', 'network_simplex')
assert len(below) <= 1 and all(ok(m, ('WhiteNoise', n, 1001, 1002, 1)) for n in below for m in EXACT)
agree = max((abs(rel(m, ('WhiteNoise', n, 1001, 1002, 1))) for n in below for m in EXACT), default=0)
assert all(100 * agree < -quality['halo', n]['returned'] for n in below)
below_text = ''.join(f"At side {n} its evaluated coupling cost is {scientific(-quality['halo', n]['returned'])} below $C_1$, relatively, and its measured marginal residual is $e_1={scientific(quality['halo', n]['e1'])[1:-1]}$. "
                     f"GridOT, MatryoshkaIIO and Bonneel's solver, which target the unregularized optimum, returned costs within ${ceiling(agree, 1)}$ of $C_1$, relatively, on the same instance. "
                     r"If $V$ is within that distance of $C_1$, the HALO cost is below $V$, which no exactly feasible coupling can reach, and the deficit comes from the marginal residual; the records contain no lower bound on $V$ that would establish this. " for n in below)
text += rf'''
At side 512 HALO returned in {fmt(halo['seconds'])}\,s, compared with {fmt(white(512,1)['wall_seconds'])}\,s for \lib{{}} on one CPU core and {fmt(white(512,MANY)['wall_seconds'])}\,s on sixteen, on different hardware. These are achieved operating points, not timings at equal accuracy. A returned coupling has marginal residuals, so its cost need not be an upper bound on the optimal value $V$: for nonnegative costs, nonnegative plans and unit total mass, trimming excesses, which does not increase a nonnegative cost, and filling the remaining deficits as in~\cite{{rounding}} gives, with $n$ the image side, the bound
\[
 V\le\cost(P)+C_{{\max}} e_1(P),\qquad C_{{\max}}=2(1-1/n)^2.
\]
After trimming, the missing mass is at most $\tfrac12(\|P\one-a\|_1+\|P^\mathsf{{T}}\one-b\|_1)\le e_1(P)$, and each unit filled costs at most $C_{{\max}}$. For HALO at side 512 the relative cost difference is~{scientific(halo['returned'],True)}, but the allowance $C_{{\max}}e_1(P)$ of this bound is {fmt(halo['allowance'])} times $C_1$: the difference does not measure accuracy. {below_text}For HOT at side 128 the reported objective has relative difference {scientific(hot['reported'],True)} from $C_1$, and the coupling recovered from its output {scientific(hot['returned'],True)}. Recovery and coupling extraction together occupied {100*hot['recovery']/hot['seconds']:.0f}\% of the {fmt(hot['seconds'])}\,s; the records do not show how much of the cost difference arises in the recovery.
'''
text += r'''
An informative lower bound on $V$, for example from feasible dual prices, would bound the repaired plan's suboptimality. The recorded CPU costs supply a comparison value, not such a bound.

\section{Large point clouds: size, dimension and mass regime}\label{sec:clouds}
This section returns to point clouds and takes \lib{} alone to larger sizes, up to $10^8$ sites per cloud, in two to four dimensions and three mass regimes. Source and target sites are independently uniform in the unit cube. For each size, dimension and seed, the same coordinates are used for three regimes, named as in Figure~\ref{fig:clouds} and Tables~\ref{tab:dimensions} and~\ref{tab:exponents}: \emph{equal masses}, the uniform probabilities $1/n$; \emph{integer inputs}, integer weights from 1 to 10 with target weights adjusted to balance supply; and \emph{real masses}, independent weights $0.1+U(0,1)$ normalized on each side. All solves use release @RELEASE@ and squared distances, on nodes with two AMD EPYC 9655 processors and @NODEGB@\,GB of memory. The program is compiled by g++ 14.2 with \texttt{-O3 -march=native -fopenmp} and runs on 192 OpenMP threads with \texttt{OMP\_PLACES=cores} and \texttt{OMP\_PROC\_BIND=spread}; each call ran alone on its node, and each instance was solved once. The timer covers the complete C++ solve and excludes input generation. A call that had not returned after @HOURS@ hours was stopped. The shared-site series of Section~\ref{sec:threads} uses other sites and thread counts, given there.

Each size plotted in Figure~\ref{fig:clouds} includes its complete seed set: three seeds through 300\,000 sites, two at one and three million, and one thereafter. The measurements cover dimensions 1--4; here we analyze 2--4, which use the geometric simplex and decomposition. One-dimensional transport has a separate ordered solver and is not included in the dimensional ratios.
'''
fig, axes=plt.subplots(1,3,figsize=(6.3,2.3),sharex=True,sharey=True)
for dim,ax in zip((2,3,4),axes):
    for mass,label,color,marker,dash in zip(MASSES,LABELS,COLORS,MARKERS,DASHES):
        points=sorted((n,t) for (d,m,n),t in medians.items() if (d,m)==(dim,mass))
        x,y=zip(*points)
        y=np.array(y);x=np.array(x,float)
        ax.plot(x,y/x*1e6,label=label,color=color,marker=marker,markersize=3.5,linewidth=1.1,mfc='white',mew=.9,linestyle=dash)
        lo=np.array([min(cloud[dim,mass,n].values()) for n in x]);hi=np.array([max(cloud[dim,mass,n].values()) for n in x])
        ax.vlines(x,lo/x*1e6,hi/x*1e6,color=color,linewidth=1.6,alpha=.6,zorder=1.5)
    ax.set(title=f'{dim}D',xlabel='Sites per cloud',xscale='log',yscale='log',xlim=(6e2,1.8e8))
    ax.set_xticks([1e3,1e5,1e7,1e8]);style(ax)
axes[0].set_ylabel('Time per site (µs)')
# The range of the plotted times, seeds included, with a margin.
span = [t / n * 1e6 for (d, m, n), seeds in cloud.items() if d >= 2 for t in seeds.values()]
axes[0].set_ylim(min(span) / 1.6, max(span) * 1.6)
for a in axes: a.xaxis.set_minor_formatter(NullFormatter())
axes[0].yaxis.set_major_locator(FixedLocator([10,20,50,100,200,500,1000]));axes[0].yaxis.set_major_formatter(lambda v,_:f'{v:g}');axes[0].yaxis.set_minor_locator(NullLocator())
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.55,1.0),handlelength=3.2)
fig.subplots_adjust(left=.10,right=.985,bottom=.19,top=.80,wspace=.10)
fig.savefig(PAPER/'clouds.pdf',metadata={'CreationDate':None,'ModDate':None});plt.close(fig)
text += r'''
\fig{\includegraphics[width=\linewidth]{clouds.pdf}}{Solve time divided by the number of sites per cloud, at 192 allocated threads. Markers are medians; bars, where visible, give the seed range. A flat curve is linear scaling. @ENDS@A single seed at the largest sizes provides no estimate of timing variability.}{fig:clouds}
'''
count=sum(len(seeds) for (d,m,n),seeds in cloud.items() if d>=2)
ADJECTIVES = ('equal-mass', 'integer-input', 'real-mass')
# The series without a time at the largest size: their call there was stopped at the limit.
missing_cloud = [(d, mass, label) for d in (2, 3, 4) for mass, label in zip(MASSES, ADJECTIVES) if (d, mass, 100000000) not in medians]
assert all(stopped_case(d, mass, 100000000) and (d, mass, 30000000) in medians for d, mass, _ in missing_cloud)
listing = lambda items: items[0] if len(items) == 1 else ', '.join(items[:-1]) + ' and ' + items[-1]
several = len(missing_cloud) > 1
missing_names = listing([f'{d}D {label}' for d, _, label in missing_cloud]) if missing_cloud else ''
ends_text = (rf"The {missing_names} series end{'' if several else 's'} at $3\times10^7$ sites: {'their solves' if several else 'its solve'} at $10^8$ "
             rf"{'were' if several else 'was'} stopped at the limit of {HOURS} hours. ") if missing_cloud else ''
assert text.count('@ENDS@') == text.count('@RELEASE@') == text.count('@HOURS@') == text.count('@NODEGB@') == 1
# The memory of the nodes of the campaign, and one record per instance and thread count.
cloud_nodes = {round(r['node_memory_bytes'] / 1e9) for r in RAW}
assert len(cloud_nodes) == 1 and len({(r['kind'], r['dimension'], r['masses'], r['n'], r['seed'], r['threads']) for r in RAW}) == len(RAW)
text = text.replace('@ENDS@', ends_text).replace('@RELEASE@', DOT['release']).replace('@HOURS@', str(HOURS)).replace('@NODEGB@', str(cloud_nodes.pop()))
missing_cloud_text = (f"The {missing_names} call{'s' if several else ''} at 100 million sites had not returned after {HOURS} hours and {'were' if several else 'was'} stopped; "
                      f"at 30 million sites {'these series' if several else 'that series'} took "
                      + listing([fmt(medians[d, mass, 30000000]) for d, mass, _ in missing_cloud]) + '\\,s. '
                      'The limit applies to the whole process, which also generates its input.') if missing_cloud else ''
# Peak resident memory of the completed independent-cloud solves at the largest size; clouds/run.py starts every program through peak.c.
cloud_peaks = sorted(1024 * r['maxrss_kb'] for r in RAW if r['kind'] == 'cloud' and r['n'] == 10**8 and r['dimension'] in (2, 3, 4) and r['status'] == 'ok')
assert len(cloud_peaks) == 9 - len(missing_cloud)
cloud_low, cloud_high = fmt(cloud_peaks[0] / 1e9), fmt(cloud_peaks[-1] / 1e9)
cloud_memory_text = ('The processes of the completed solves in two to four dimensions at 100 million sites, which hold the generated clouds and the returned plan, peaked ' +
                     (f'at {cloud_high}' if cloud_low == cloud_high else f'between {cloud_low} and {cloud_high}') + r'\,GB of resident memory.')
# The longest of all completed solves in the cloud records, independent or shared-site.
overall = max((r['seconds'], r['kind']) for r in RAW if r['kind'] != 'reference' and r['status'] == 'ok')
slowest = max((r['seconds'], r['kind'], r['dimension'], r['masses'], r['n']) for r in RAW if r['kind'] == 'cloud' and r['status'] == 'ok')
assert slowest[4] == 100000000 and seed_count(slowest[4]) == 1 and slowest[2] in (2, 3, 4)
slowest_text = (f"The longest completed {'solve' if overall[1] == 'cloud' else 'independent-cloud solve'} is the {slowest[2]}D {ADJECTIVES[MASSES.index(slowest[3])]} "
                f'case at 100 million sites, {slowest[0] / 3600:.2f} hours.')
rows=[]
for n in (1000000,10000000,100000000):
    for mass,label in zip(MASSES,LABELS):
        rows.append([integer(n),label]+[fmt(medians[d,mass,n]) if (d,mass,n) in medians else OVER if stopped_case(d,mass,n) else '---' for d in (2,3,4)])
assert all('---' not in row for row in rows)
text += table(r' & & \multicolumn{3}{c}{Median time (s)}\\\cmidrule(lr){3-5}' + '\n' + r'Sites per cloud & Masses & 2D & 3D & 4D\\',grouped(rows,5),
    r'Median solve times at selected sizes. Integer inputs use automatic flow selection, which can change arithmetic regime with total mass.' + (f" {'Entries' if several else 'The entry'} {OVER} mark{'' if several else 's'} {'calls' if several else 'a call'} stopped at that limit." if missing_cloud else ''), 'tab:dimensions','rlrrr')

big = {d: medians[d, 'random', 10**8] for d in (2, 3, 4)}
mid = {d: medians[d, 'random', 10**6] for d in (2, 3, 4)}
up = {m: medians[4, m, 10**6] / medians[3, m, 10**6] for m in MASSES}
init = {d: counters(d, 'random', 10**6)[0] for d in (3, 4)}
pivots = {d: counters(d, 'random', 10**6)[1] for d in (3, 4)}
init8, pivots8 = counters(4, 'random', 10**8)[:2]
text += rf'''
Table~\ref{{tab:dimensions}} lists medians at three sizes. The {count} completed independent-cloud solves in dimensions 2--4 reported \texttt{{optimal}}. At 100 million sites, real masses took {big[2] / 60:.1f} minutes in 2D, {big[3] / 60:.1f} minutes in 3D and {big[4] / 3600:.2f} hours in 4D. {slowest_text} {missing_cloud_text} {cloud_memory_text} Status \texttt{{optimal}} is the solver's own report. On the ordinary termination path its final pricing pass finds no eligible arc (Section~\ref{{sec:simplex}}). A call can also report \texttt{{optimal}} after a recovery path or after the checks that follow the simplex. The records give the reported status, not the path each run took, and the plans of these large solves were not kept for an independent check.

\subsection{{What changes when the dimension rises}}\label{{sec:dimension}}
At one million sites, real-mass medians are {mid[2]:.2f}, {mid[3]:.2f} and {mid[4]:.2f}\,s in 2D, 3D and 4D. The 4D/3D ratio is {up['random']:.2f}, although each distance has only one additional coordinate. Integer inputs show a ratio of {up['integer']:.2f}; equal masses show {up['uniform']:.2f}. Conversely, the 3D runs were faster than the 2D runs in the equal-mass and real-mass regimes at that size: on these instances elapsed time is not monotone in the dimension. These are medians of two seeds, and the instances differ between dimensions. The internal counters below separate initialization from subsequent work without isolating the cost of each geometric operation.

Several mechanisms may contribute to the cost of additional coordinates beyond the extra arithmetic. Each evaluated squared distance and box bound uses $d$ coordinates. A bounding box can contain much empty space, so its distance lower bound may be weak even when all stored targets are far from the source. When more blocks survive screening, a pricing pass approaches an $O(dnm)$ full search. The hierarchy also depends on grouping sites that remain close in the full cost geometry, while its staggered cells use only the first $\min(d,3)$ coordinates. Coordinates beyond the third affect every transport cost but do not refine that cell partition. These are mechanisms visible in the implementation; the records give pivot counts and initialization times, but no block-visit counts with which to measure pruning efficiency directly.

\textbf{{Initialization and final pivots.}}
For real masses at one million sites, the median initialization time increases from {init[3]:.2f}\,s in 3D to {init[4]:.2f}\,s in 4D, and the median count of final pivots from about {integer(int(round(pivots[3], -3)))} to about {integer(int(round(pivots[4], -3)))}. In 4D the initialization accounts for about two thirds of the {mid[4]:.2f}\,s total. At 100 million sites in 4D, initialization took {integer(round(init8))}\,s of the {integer(round(big[4]))}\,s solve, while the final simplex made {pivots8 / 1e6:.1f} million pivots. Thus the growth is not confined to computing longer distances: both preparing the support and correcting it become substantial. The single largest run has no repeated timing. Fewer pivots also do not guarantee a shorter solve: the million-site 2D real-mass runs made fewer final pivots than the 3D runs but took longer overall.

\textbf{{Beyond the measured dimensions.}}
The Hilbert key allocates $\min(21,\lfloor63/d\rfloor)$ bits per coordinate: 15 in 4D, 7 in 8D and only one in 32D. For $32\le d\le63$ the key therefore orders binary orthants by their coordinate bits, without a Hilbert curve. At $d\ge64$, all keys coincide and ties retain input-index order. This removes spatial ordering from the coarse groups and target blocks, although the final cost still uses every coordinate. A C++ instantiation can exceed the Python wheel's default limit of eight dimensions; compilation support is not evidence of efficient high-dimensional transport. The automatic policy selects decomposition from 2\,000 active sites on the larger side in dimension three or more. Comparing it with a forced direct simplex on the same inputs is therefore a useful high-dimensional control. No timing above 4D is reported here.

For Cartesian grids the envelope computations of the separable pricing transform instead take $O(d|X|)$ on two grids of the same shape with $|X|$ sites each (Section~\ref{{sec:grid}}). Holding $q$ sites per axis gives $|X|=q^d$: linear cost in the number of sites does not remove exponential growth with dimension. Similarly, storing the coordinates of two point clouds requires $O((n+m)d)$ values even when the returned support has only $O(n+m)$ arcs.

\subsection{{Empirical size exponents and changes of regime}}
A log--log slope describes this finite benchmark range; it is not a complexity guarantee. We fit $\log t=\alpha\log n+\beta$ to the median at each size, with equal weight per size. Table~\ref{{tab:exponents}} compares the common interval from $10^5$ through $10^7$ sites with the interval from $10^5$ through the largest size at which each series completed.
'''
rows=[]
for d in (2,3,4):
    for mass,label in zip(MASSES,LABELS):
        points=sorted((n,t) for (dd,m,n),t in medians.items() if (dd,m)==(d,mass) and n>=100000)
        def slope(pts):
            x,y=zip(*pts);return np.polyfit(np.log(x),np.log(y),1)[0]
        rows.append([d,label,f'{slope([p for p in points if p[0]<=10000000]):.2f}',f'{slope(points):.2f}',integer(points[-1][0])])
local = {}
for d in (2,3,4):
    for mass in MASSES:
        pts=sorted((n,t) for (dd,m,n),t in medians.items() if (dd,m)==(d,mass) and n>=100000)
        local[d,mass]=[(b[0],math.log(b[1]/a[1])/math.log(b[0]/a[0])) for a,b in zip(pts,pts[1:])]
every=[v for values in local.values() for _,v in values]
ends=[(k,v[-1][1],v[-2][1]) for k,v in sorted(local.items()) if v[-1][0]==100000000 and k[1]!='integer']
steeper=sum(last>before for _,last,before in ends)
short = {(d, LABELS[MASSES.index(mass)]) for d, mass, _ in missing_cloud}
# A stopped solve ran for the limit less its input generation, which took under a minute on the completed calls of that size.
assert all(r['wall'] - r['seconds'] < 60 for r in RAW if r['kind'] == 'cloud' and r['n'] == 10**8 and r['status'] == 'ok')
def censored(d, mass):
    # The full-range fit of a stopped series with its stopped solve counted at the limit: a lower bound on its exponent.
    pts = sorted((n, t) for (dd, m, n), t in medians.items() if (dd, m) == (d, mass) and n >= 100000)
    assert pts[-1][0] == 30000000
    x, y = zip(*pts + [(100000000, 3600 * HOURS - 60)])
    fit = np.polyfit(np.log(x), np.log(y), 1)[0]
    assert fit > np.polyfit(np.log(x[:-1]), np.log(y[:-1]), 1)[0]
    return fit
dagger_one = (rf' $^\dagger$This series ends at $3\times10^7$: its solve at $10^8$ was stopped after {HOURS} hours. Counted at that limit, it would raise the fit to '
              rf'at least {math.floor(100 * censored(*missing_cloud[0][:2])) / 100:.2f}, so this exponent understates the growth of the series and is not comparable '
              'with the others.') if len(missing_cloud) == 1 else ''
assert all((r[4] == integer(30000000)) == ((r[0], r[1]) in short) and r[4] in (integer(30000000), integer(100000000)) for r in rows)
rows=[r if (r[0],r[1]) not in short else r[:3]+[r[3]+r'\rlap{$^\dagger$}']+r[4:] for r in rows]
text += table(r' & & \multicolumn{2}{c}{Exponent $\alpha$}\\\cmidrule(lr){3-4}' + '\n' + r'$d$ & Masses & to $10^7$ & full range\\',grouped(rows,4),
    r'Least-squares slopes of log time against log size. Different endpoints, changing seeds and automatic policies limit comparisons between the full-range fits. The full range ends at $10^8$ sites.' + ((r' $^\dagger$These series end at $3\times10^7$: their solves at $10^8$ were stopped, so their exponents are not comparable with the others.' if several else dagger_one) if missing_cloud else ''), 'tab:exponents','rlrr')
text += rf'''
A single exponent hides irregular growth. Between consecutive sizes from $10^5$ sites, the local slopes of these nine series range from {min(every):.2f} to {max(every):.2f}, and each fit mixes medians of three, two and one seeds.
'''
reach = '' if len(ends) == 6 else ' that reach 100 million sites'
steepen = (f'Of the {WORDS[len(ends)]} equal-mass and real-mass series{reach}, {WORDS[steeper]} are steeper on their last step, from 30 to 100 million sites, '
           f'than on the step before; the local slopes of that last step range from {min(l for _,l,_ in ends):.2f} to {max(l for _,l,_ in ends):.2f}. '
           'The perturbation limit therefore cannot explain every change of slope.')
assert all((d, 'integer', 10**8) in medians for d in (2, 3))
jumps = [medians[d, 'integer', 10**8] / medians[d, 'integer', 3 * 10**7] for d in (2, 3)]
text += r'''
The integer-input curves have an explicit policy boundary. At 100 million sites the completed 2D and 3D integer totals are 549\,957\,899 and 550\,022\,583, above the 536\,870\,911-unit perturbation limit (Section~\ref{sec:integer}); the automatic policy then uses real flows. From 30 to 100 million sites, the times of these two series increased by factors of @JUMPS@ while the size increased by a factor of @RATIO@. This is not a controlled ablation of perturbation, since both size and policy change. @STEEPEN@ The counters establish growth in pivot counts, but do not separate the time per pivot, pricing work, memory traffic and other hardware effects.

'''.replace('@STEEPEN@', steepen).replace('@JUMPS@', f'{jumps[0]:.1f} and {jumps[1]:.1f}').replace('@RATIO@', f'{10 / 3:.2f}')
text += r'''
\subsection{Thread scaling on shared sites}\label{sec:threads}
A separate series uses identical source and target sites in $[0,100]^2$, drawn with seed zero, and two separately normalized random mass vectors. Each entry is one \lib{} call in a job that held a whole node of the same model, with \texttt{OMP\_PLACES=cores} and \texttt{OMP\_PROC\_BIND} set to \texttt{close} for sixteen threads and \texttt{spread} otherwise (Table~\ref{tab:threads}).
'''
matched_costs = [abs(other['same', n, t]['cost'] - r['cost']) for (kind, n, t), r in other.items() if kind == 'reference' and r['status'] == 'ok']
infeasible = sorted({n for (kind, n, t), r in other.items() if kind == 'reference' and r['status'] != 'ok'})
# LEMON's ProblemType lists INFEASIBLE first: status=0.
assert len(matched_costs) == 6 and infeasible and all(re.search(r'\bstatus=0\b', other['reference', n, t]['output']) for n in infeasible for t in (1, 16))
listed = lambda sizes: ', '.join(integer(n) for n in sizes[:-1]) + ' and ' + integer(sizes[-1])
shared_sizes = sorted({n for kind, n, t in other if kind == 'reference'} - set(infeasible))
assert len(shared_sizes) == 3 and max(shared_sizes + infeasible) == 100000
reference_text = rf'''
\textbf{{Bonneel's solver on these masses.}}
Bonneel's network simplex was also run on these instances up to 100\,000 sites, with arc mixing and its timer on \texttt{{run()}}. These calls did not use the program and driver of Section~\ref{{sec:bonneel}} but \path{{reproduction/clouds/reference/bench.cpp}}, whose executable was built before the campaign by a command that was not recorded. The reference reported optimal status at {listed(shared_sizes)} sites, where its costs at both thread counts agree with those of \lib{{}} within ${ceiling(max(matched_costs), 3)}$ in absolute units, and \texttt{{INFEASIBLE}} at both thread counts at {listed(infeasible)} sites. Exact unit totals admit the feasible coupling $P_{{ij}}=a_ib_j$, but independent binary64 normalization can leave unequal totals. The reference tests residual artificial flow against zero, while \lib{{}} can rescale the target marginal. The records do not establish the cause of those statuses; with the exactly balanced masses of Section~\ref{{sec:bonneel}} the reference reported optimal status at every size.
'''
rows=[]
ratios={}
for n in [n for n in SHARED if n>=100000]:
    a=other.get(('same',n,1));b=other.get(('same',n,16))
    if a and b: ratios[n]=a['seconds']/b['seconds']
    else:
        # A call stopped at the limit has no time; only the largest size has such calls.
        assert n == 100000000
        rows.append([integer(n), fmt(a['seconds']) if a else OVER, fmt(b['seconds']) if b else OVER, '---'])
        continue
    rows.append([integer(n),fmt(a['seconds']),fmt(b['seconds']),f"{ratios[n]:.2f}"])
assert min(ratios)==100000
top = {t: other.get(('same', 100000000, t)) for t in (1, 16)}
if top[1] and top[16]:
    top_caption = ''
    top_grown = top[1]['seconds'] / other['same', 50000000, 1]['seconds']
    top_text = (f"At 100 million sites the ratio is {ratios[100000000]:.2f}: the one-thread solve took {top[1]['seconds'] / 3600:.2f} hours, "
                f"{top_grown:.1f} times its time at 50 million sites, and the sixteen-thread solve {top[16]['seconds'] / 3600:.2f} hours")
elif top[16]:
    top_caption = f' The one-thread call at 100 million sites was stopped at the limit of {HOURS} hours.'
    top_text = (f"At 100 million sites the one-thread call had not returned after {HOURS} hours and was stopped; "
                f"the sixteen-thread solve took {fmt(top[16]['seconds'])}\\,s")
else:
    assert not top[1]
    top_caption = f' Both calls at 100 million sites were stopped at the limit of {HOURS} hours.'
    top_text = f"At 100 million sites neither call had returned after {HOURS} hours, and both were stopped"
rest=[v for n,v in ratios.items() if n>100000]
mid = [v for n, v in ratios.items() if 100000 < n < 100000000]
assert max(n for n in ratios if n < 100000000) == 50000000
range_text = (f'At the larger sizes up to 50 million sites it ranges from {min(mid):.2f} to {max(mid):.2f}' if top[1] and top[16]
              else f'At every larger size where both solves returned it ranges from {min(rest):.2f} to {max(rest):.2f}')
jump={t: other['same',200000,t]['seconds']/other['same',100000,t]['seconds'] for t in (1,16)}
shared_host = lambda n, t: (other.get(('same', n, t)) or late['same', 2, 'random', n, t, 0])['host']
thread_sizes = [n for n in SHARED if n >= 100000]
split=[n for n in thread_sizes if shared_host(n, 1) != shared_host(n, 16)]
split_text=' At every size the two thread counts ran on different nodes of the same model.' if split == thread_sizes else (' At ' + ', '.join(integer(n) for n in split[:-1]) + (' and ' if len(split) > 1 else '') + integer(split[-1]) + ' sites the two thread counts ran on different nodes of the same model.') if split else ''
threads_table = table(r' & \multicolumn{2}{c}{Time (s)} & \\\cmidrule(lr){2-3}' + '\n' + r'Sites & 1 thread & 16 threads & Ratio\\',rows,
    r'Shared sites, one thread against sixteen, on the same instance at each measured size from 100\,000 sites.' + top_caption + split_text, 'tab:threads', 'rrrr', 'htbp')
text += threads_table
text += rf'''
At 100\,000 sites the observed ratio is {ratios[100000]:.2f}@SHARED123@, and at 50\,000 sites, below the range of Table~\ref{{tab:threads}}, it is {other['same', 50000, 1]['seconds'] / other['same', 50000, 16]['seconds']:.2f}. {range_text}: from 100\,000 to 200\,000 sites the sixteen-thread time grew by a factor of {jump[16]:.0f} and the one-thread time by a factor of {jump[1]:.0f}. The records do not identify the cause of this change. {top_text} (Table~\ref{{tab:threads}}). '''
text += r'''These single observations do not establish parallel efficiency across geometries. In particular, the times of the 192-thread independent-cloud campaign cannot be set against the shared-site times to infer a thread speedup: coordinates, geometry and mass realizations differ.
'''
text += reference_text
# deblais 1.2.3 against Bonneel's network simplex on exactly balanced planar clouds:
# the schedule of bonneel/run.py, complete, on whole nodes of one model.
BN = [json.loads(s) for s in (ROOT / 'bonneel/measurements.jsonl').read_text().splitlines()]
BN_SIZES = (1000, 2000, 5000, 10000, 20000, 50000, 100000)
BN_FAMILIES = ('shared', 'distinct')
BN_SEEDS = (0, 1, 2)
BN_KINDS = ('deblais', 'bonneel')
bn_revision = (ROOT / 'bonneel/revision').read_text().strip()
assert bn_revision.startswith('a7afa60') and DOT['release'] == '1.2.3'
assert len(BN) == META['bonneel']['rows'] and META['bonneel']['revision'] == bn_revision
# The reference is compiled from the two headers of the cited revision of Bonneel's repository, unmodified.
REFERENCE = META['bonneel']['reference']
assert REFERENCE['revision'] == META['dotmark']['external_revisions']['network_simplex'] and len(REFERENCE['sha256']) == 2
for name, digest in REFERENCE['sha256'].items():
    assert hashlib.sha256((ROOT / 'clouds/reference' / name).read_bytes()).hexdigest() == digest, name
bn = {}
for r in BN:
    key = r['kind'], r['family'], r['n'], r['seed'], r['threads']
    assert key not in bn and r['status'] == 'ok' and r['returncode'] == 0 and r['solver_status'] == 'optimal', key
    assert r['revision'] == bn_revision and r['compiler'] == '14.2.0' and r['flags'] == '-std=c++17 -O3 -march=native -fopenmp'
    assert r['cpu'] == 'AMD EPYC 9655 96-Core Processor' and r['cpus_allowed'] == 192 and r['reported_threads'] == r['threads']
    assert re.fullmatch(r'node-c\d\d', r['host']) and math.isfinite(r['cost']) and math.isfinite(r['seconds']) and r['seconds'] > 0
    assert (r['kind'] == 'bonneel') == ('setup_seconds' in r) and (r['kind'] == 'bonneel' or f" version={DOT['release']} " in r['output'])
    bn[key] = r
assert set(bn) == set(itertools.product(BN_KINDS, BN_FAMILIES, BN_SIZES, BN_SEEDS, (1, 16)))
# Both programs print a hash of the arrays they built: one per instance, the same in its four calls.
bn_spread, bn_prints = [], set()
for f, n, s in itertools.product(BN_FAMILIES, BN_SIZES, BN_SEEDS):
    calls = [bn[k, f, n, s, t] for k in BN_KINDS for t in (1, 16)]
    assert len({r['instance'] for r in calls}) == 1
    bn_prints.add(calls[0]['instance'])
    costs = [r['cost'] for r in calls]
    bn_spread.append((max(costs) - min(costs)) / min(costs))
    assert all(bn['deblais', f, n, s, t]['seconds'] < bn['bonneel', f, n, s, t]['seconds'] for t in (1, 16))
assert len(bn_prints) == len(bn_spread) == len(BN) // 4
bn_memory = {r['node_memory_bytes'] for r in BN}
bn_nodes = {r['host'] for r in BN}
# Peak resident memory of deblais on the same instances, measured by memory/run.py. Linux carries the peak of a
# process across exec, so the programs that the Python drivers of the timing jobs start never report less than
# the driver occupied; memory/run.py starts the same program through the launcher peak.c instead.
MEM = [json.loads(s) for s in (ROOT / 'memory/measurements.jsonl').read_text().splitlines()]
assert (ROOT / 'memory/revision').read_text().strip() == bn_revision == META['memory']['revision'] and len(MEM) == META['memory']['rows']
assert {r['host'] for r in MEM} == set(META['memory']['nodes']) and {int(r['job']) for r in MEM} == set(META['memory']['jobs'])
mem = {}
for r in MEM:
    key = r['family'], r['n'], r['seed'], r['threads']
    assert key not in mem and r['kind'] == 'deblais' and r['status'] == 'ok' and r['returncode'] == 0 and r['solver_status'] == 'optimal', key
    assert r['revision'] == bn_revision and r['compiler'] == '14.2.0' and r['flags'] == '-std=c++17 -O3 -march=native -fopenmp'
    assert r['cpu'] == 'AMD EPYC 9655 96-Core Processor' and r['cpus_allowed'] == 192 and r['reported_threads'] == r['threads']
    assert re.fullmatch(r'node-[cf]\d\d', r['host']) and f" version={DOT['release']} " in r['output']
    # The same program on the same instance as in the timing campaign: same binary name, same hash of the arrays, same cost.
    twin = bn[('deblais',) + key]
    assert r['benchmark_id'] == twin['benchmark_id'] and r['instance'] == twin['instance'] and abs(r['cost'] - twin['cost']) <= 1e-12 * twin['cost'], key
    # The program read its own peak before it ended. The peak of an empty program is what the launcher adds to the measure.
    assert 0 <= r['floor_maxrss_kb'] <= 4096 and r['floor_maxrss_kb'] < r['reported_maxrss_kb'] <= r['maxrss_kb'], key
    # The second run of the call, with resident.c preloaded: its peak and, when its solve has returned, the resident memory that
    # the page tables of the process hold. VmRSS of /proc/self/status, for which this kernel sums the counts of all processors,
    # agrees with the page tables.
    assert r['check_maxrss_kb'] > 0 and 0 < r['check_mapped_rss_kb'] == r['check_counted_rss_kb'] <= r['check_counted_hwm_kb'], key
    mem[key] = r
assert set(mem) == set(itertools.product(BN_FAMILIES, BN_SIZES, BN_SEEDS, (1, 16)))
# Since Linux 6.2 the kernel counts the resident pages of a process per processor and folds these counts into a total by
# batches of max(32, twice the online processors) pages (lib/percpu_counter.c). The peak is taken from that total: it is
# approximate, and an empty program, which stays below one batch, reads as zero.
mem_kernel, = {r['kernel'] for r in MEM}
mem_linux = tuple(int(v) for v in mem_kernel.split('.')[:2])
(mem_online, mem_page), = {(r['online_cpus'], r['page_bytes']) for r in MEM}
mem_batch = max(32, 2 * mem_online)
assert mem_linux >= (6, 2) and (mem_online, mem_page) == (192, 4096) and {r['floor_maxrss_kb'] for r in MEM} == {0}
# The second runs whose page tables, when the solve returned, held more than the peak that the kernel then reported for
# that same run: that peak is too low by at least the difference, in bytes. One batch per processor on which the process
# ran and per kind of page (file, anonymous, shared) can be missing from the total.
mem_low = {t: [(1024 * (r['check_mapped_rss_kb'] - r['check_maxrss_kb']), r['n']) for r in MEM
               if r['threads'] == t and r['check_mapped_rss_kb'] > r['check_maxrss_kb']] for t in (1, 16)}
assert all(mem_low.values()) and max(mem_low[1])[0] < 3 * mem_batch * mem_page and max(mem_low[16])[0] < 48 * mem_batch * mem_page, mem_low
# The smallest size on one thread: the largest reading of the page tables against the largest peak, which the table gives.
mem_small = max(1024 * r['check_mapped_rss_kb'] for r in MEM if (r['n'], r['threads']) == (BN_SIZES[0], 1))
# What the Python driver of the timing jobs occupied: the least peak that they recorded, which many deblais calls share.
bn_driver = min(r['maxrss_kb'] for r in BN)
# The reference always peaked above the driver; deblais did not at the small sizes.
assert all(r['maxrss_kb'] > bn_driver + 1024 for r in BN if r['kind'] == 'bonneel')
bn_floored = [k for k, r in bn.items() if k[0] == 'deblais' and r['maxrss_kb'] <= bn_driver + 64]
assert len(bn_floored) > 12 and all(mem[k[1:]]['maxrss_kb'] < bn[k]['maxrss_kb'] for k in bn_floored) and max(k[2] for k in bn_floored) < BN_SIZES[-1]
# Elsewhere the timing campaign recorded the program's own peak, which the memory pass reproduces.
mem_gap = max(abs(mem[k[1:]]['maxrss_kb'] / bn[k]['maxrss_kb'] - 1) for k in bn if k[0] == 'deblais' and k not in bn_floored)
assert mem_gap < .5, mem_gap


def bmed(kind, family, n, t, field='seconds'):
    return st.median(bn[kind, family, n, s, t][field] for s in BN_SEEDS)


def bratio(family, n, t):
    return bmed('bonneel', family, n, t) / bmed('deblais', family, n, t)


def bpeak(kind, n, t=None, family=None):
    # Peak resident set of the process, in bytes (ru_maxrss counts kibibytes).
    return 1024 * max(r['maxrss_kb'] for (k, f, m, s, u), r in bn.items() if (k, m) == (kind, n) and t in (None, u) and family in (None, f))


def mpeak(n, t=None, family=None):
    # Peak resident set of the deblais process in the memory pass, in bytes.
    return 1024 * max(r['maxrss_kb'] for (f, m, s, u), r in mem.items() if m == n and t in (None, u) and family in (None, f))


def bsetup(n):
    return st.median(r['setup_seconds'] for (k, f, m, s, t), r in bn.items() if (k, m) == ('bonneel', n))


fold = lambda v: integer(round(v)) if v >= 9.95 else f'{v:.1f}'
BIG = BN_SIZES[-1]
bn_ratios = {(f, t): [bratio(f, n, t) for n in BN_SIZES] for f in BN_FAMILIES for t in (1, 16)}
# The ratio of the medians grows with the size in each family at each thread count.
assert all(a < b for v in bn_ratios.values() for a, b in zip(v, v[1:]))
bn_gain = lambda kind, family, n=BIG: bmed(kind, family, n, 1) / bmed(kind, family, n, 16)
# The reference gains from sixteen threads only from some size on; deblais gains at the largest size.
bn_turn = min(n for n in BN_SIZES if all(bn_gain('bonneel', f, m) > 1 for f in BN_FAMILIES for m in BN_SIZES if m >= n))
assert BN_SIZES[0] < bn_turn < BIG and all(bn_gain('bonneel', f, m) < 1 for f in BN_FAMILIES for m in BN_SIZES if m < bn_turn)
bn_small = [integer(n) for n in BN_SIZES if n < bn_turn]
bn_small = ', '.join(bn_small[:-1]) + ' and ' + bn_small[-1]
bn_g = {(k, f): f'{bn_gain(k, f):.1f}' for k in BN_KINDS for f in BN_FAMILIES}
bn_same = lambda kind: bn_g[kind, 'shared'] == bn_g[kind, 'distinct']
bn_threads = (rf"Sixteen threads shortened the median \lib{{}} solve at {integer(BIG)} sites by a factor of "
              + (f"{bn_g['deblais', 'shared']} in both families" if bn_same('deblais') else f"{bn_g['deblais', 'shared']} on shared sites and {bn_g['deblais', 'distinct']} on distinct clouds")
              + ", and the simplex phase of the reference by "
              + (f"{bn_g['bonneel', 'shared']} in both" if bn_same('bonneel') else f"{bn_g['bonneel', 'shared']} and {bn_g['bonneel', 'distinct']}")
              + rf"; at {bn_small} sites the reference was slower on sixteen threads than on one in both families.")
bn_slope = {(k, f): math.log(bmed(k, f, BIG, 1) / bmed(k, f, 20000, 1)) / math.log(BIG / 20000) for k in BN_KINDS for f in BN_FAMILIES}
def bn_power(kind):
    a, b = (f"{bn_slope[kind, f]:.2f}" for f in BN_FAMILIES)
    return f'{a} in both families' if a == b else f'{a} on shared sites and {b} on distinct clouds'

rows = []
for f, title in zip(BN_FAMILIES, ('Shared sites', 'Distinct clouds')):
    if rows:
        rows.append(r'\addlinespace')
    rows.append(rf'\multicolumn{{7}}{{@{{}}l}}{{\emph{{{title}}}}}\\')
    for n in BN_SIZES:
        rows.append([integer(n)] + [c for t in (1, 16) for c in (fmt(bmed('deblais', f, n, t)), fmt(bmed('bonneel', f, n, t)), fold(bratio(f, n, t)))])
bn_table = table(r' & \multicolumn{3}{c}{1 thread} & \multicolumn{3}{c}{16 threads}\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}' + '\n' +
                 r'Sites & \lib{} (s) & Bonneel (s) & Ratio & \lib{} (s) & Bonneel (s) & Ratio\\', rows,
                 r"Complete \lib{} solve against the simplex phase of Bonneel's network simplex on the same instances: medians over three instances, and the ratio of the two medians.",
                 'tab:bonneel', 'rrrrrrr', 'htbp')
giga = lambda b: fmt(b / 1e9)
mega = lambda b: fmt(b / 1e6)
rows = [[integer(n), fmt(bsetup(n)), giga(bpeak('bonneel', n)), mega(mpeak(n, 1)), mega(mpeak(n, 16))] for n in BN_SIZES]
bn_memory_table = table(r' & \multicolumn{2}{c}{Bonneel} & \multicolumn{2}{c}{\lib{} peak (MB)}\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}' + '\n' +
                        r'Sites & Set-up (s) & Peak (GB) & 1 thread & 16 threads\\', rows,
                        r"Set-up time of the reference before its simplex phase (median of its twelve calls at each size) and largest peak resident memory of each process over the calls at each size. The peaks of the reference are in GB, those of \lib{} in MB; the latter come from the separate memory pass on the same instances, and the smallest are low by a few megabytes (see the text).",
                        'tab:bonneelmemory', 'rrrrr', 'htbp')
# 17 bytes per pair: a binary64 cost, two 32-bit endpoints and one byte of state.
bn_bytes = bpeak('bonneel', BIG) / BIG**2
bn_setups = sum(1 for (k, f, m, s, t) in bn if (k, m) == ('bonneel', BIG))
bn_setups = WORDS[bn_setups] if bn_setups < len(WORDS) else {12: 'twelve'}[bn_setups]
assert 17 <= bn_bytes < 17.05 and all(bpeak('bonneel', n) > 17 * n * n for n in BN_SIZES)
# deblais 1.2.3 against the lazy exact solver of POT on the instances of the comparison above:
# the schedule of pot/run.py, complete, on whole nodes of the same model.
PT = [json.loads(s) for s in (ROOT / 'pot/measurements.jsonl').read_text().splitlines()]
PT_CASES = (('deblais', 1), ('deblais', 16), ('pot', 1))
assert (ROOT / 'pot/revision').read_text().strip() == bn_revision == META['pot']['revision'] and len(PT) == META['pot']['rows']
# requirements.txt pins the three wheels of the campaign by hash.
pins = dict(re.fullmatch(r'(\w+)==(\S+) --hash=sha256:[0-9a-f]{64}', line).groups()
            for line in (ROOT / 'pot/requirements.txt').read_text().splitlines() if not line.startswith('#'))
assert pins == META['pot']['packages'] and set(pins) == {'numpy', 'pot', 'scipy'}
pt = {}
for r in PT:
    key = r['kind'], r['family'], r['n'], r['seed'], r['threads']
    assert key not in pt and r['status'] == 'ok' and r['returncode'] == 0 and r['solver_status'] == 'optimal', key
    assert r['revision'] == bn_revision and r['compiler'] == '14.2.0' and r['flags'] == '-std=c++17 -O3 -march=native -fopenmp'
    assert r['cpu'] == 'AMD EPYC 9655 96-Core Processor' and r['cpus_allowed'] == 192 and r['reported_threads'] == r['threads']
    assert re.fullmatch(r'node-c\d\d', r['host']) and math.isfinite(r['cost']) and math.isfinite(r['seconds']) and r['seconds'] > 0
    if r['kind'] == 'pot':
        # The plan that POT returns: both marginals reproduced, no negative entry, the support of a basic solution.
        assert {k: r[k] for k in pins} == pins and r['python'] == META['pot']['python'] and r['pot_status'] == 'Converged'
        assert r['marginal_error'] == 0 and r['negative_flows'] == 0 and r['support'] == 2 * r['n'] - 1 and len(r['cpus_bound']) == 1
        assert 0 < r['baseline_maxrss_kb'] <= r['maxrss_kb']
    else:
        assert f" version={DOT['release']} " in r['output']
    pt[key] = r
assert set(pt) == {(k, f, n, s, t) for (k, t), f, n, s in itertools.product(PT_CASES, BN_FAMILIES, BN_SIZES, BN_SEEDS)}
# The instances are those of the comparison above, by the hash of their arrays, and the costs agree across both campaigns.
pt_spread = []
for f, n, s in itertools.product(BN_FAMILIES, BN_SIZES, BN_SEEDS):
    calls = [pt[k, f, n, s, t] for k, t in PT_CASES]
    assert {r['instance'] for r in calls} == {bn['deblais', f, n, s, 1]['instance']}
    costs = [r['cost'] for r in calls] + [pt['pot', f, n, s, 1]['plan_cost'], bn['deblais', f, n, s, 1]['cost']]
    pt_spread.append((max(costs) - min(costs)) / min(costs))
    assert all(pt['deblais', f, n, s, t]['seconds'] < pt['pot', f, n, s, 1]['seconds'] for t in (1, 16))
pt_nodes = {r['host'] for r in PT}
pt_memory = {r['node_memory_bytes'] for r in PT}
assert round(min(pt_memory) / 1e9) == round(max(pt_memory) / 1e9) == round(min(bn_memory) / 1e9)


def pmed(kind, family, n, t=1):
    return st.median(pt[kind, family, n, s, t]['seconds'] for s in BN_SEEDS)


def ppeak(kind, n, t=1, field='maxrss_kb', family=None):
    # Largest peak resident set of the processes of one kind at one size, in bytes.
    return 1024 * max(r[field] for (k, f, m, s, u), r in pt.items() if (k, m, u) == (kind, n, t) and family in (None, f))


pt_ratios = {f: [pmed('pot', f, n) / pmed('deblais', f, n) for n in BN_SIZES] for f in BN_FAMILIES}
assert all(a < b for v in pt_ratios.values() for a, b in zip(v, v[1:]))
# The lazy solver against the simplex phase of the dense reference, one thread each, across the two campaigns.
pt_dense = [pmed('pot', f, n) / bmed('bonneel', f, n, 1) for f in BN_FAMILIES for n in BN_SIZES]
assert min(pt_dense) > 1
# deblais was timed in both campaigns: the largest relative gap between the two medians of a family, size and thread count.
pt_gap = {n: max(abs(pmed('deblais', f, n, t) / bmed('deblais', f, n, t) - 1) for f in BN_FAMILIES for t in (1, 16)) for n in BN_SIZES}
pt_slope = {f: math.log(pmed('pot', f, BIG) / pmed('pot', f, 20000)) / math.log(BIG / 20000) for f in BN_FAMILIES}
# Two bits of state for every pair of sites, in bytes; the call raises the peak of the process by that much and a term linear in n.
states = lambda n: n * n / 4
grown = lambda n: 1024 * max(r['maxrss_kb'] - r['baseline_maxrss_kb'] for (k, f, m, s, t), r in pt.items() if (k, m) == ('pot', n))
assert all(states(n) < grown(n) < states(n) + 1000 * n for n in BN_SIZES[1:])
# With the default limit of 100 000 pivots: the status and the cost that POT reports on the first instance of each family.
LIMIT = [json.loads(s) for s in (ROOT / 'pot/default_limit.jsonl').read_text().splitlines()]
assert [(r['n'], r['family']) for r in LIMIT] == list(itertools.product(BN_SIZES, BN_FAMILIES))
stopped = {}
for r in LIMIT:
    optimum = pt['pot', r['family'], r['n'], 0, 1]
    assert r['pot'] == pins['pot'] and r['seed'] == 0 and r['instance'] == optimum['instance']
    if r['pot_status'] == 'Converged':
        assert not r['warnings'] and abs(r['cost'] / optimum['cost'] - 1) < 1e-12
    else:
        assert r['pot_status'] == 'numItermax reached before optimality. Try to increase numItermax.' and r['warnings'] == [r['pot_status']]
        stopped[r['family'], r['n']] = r['cost'] / optimum['cost']
limit_from = min(n for f, n in stopped)
# The text says that a stopped call reported less than the optimal cost.
assert min(stopped.values()) < 1 < max(stopped.values())
assert set(stopped) == {(f, n) for f in BN_FAMILIES for n in BN_SIZES if n >= limit_from} and BN_SIZES[0] < limit_from
assert all(abs(v - 1) > 0.05 for v in stopped.values())

fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.75), sharex=True, sharey=True)
for f, title, ax in zip(BN_FAMILIES, ('(a) Shared sites', '(b) Distinct clouds'), axes):
    for kind, name in (('bonneel', 'Bonneel, simplex phase'), ('deblais', 'deblais')):
        color, marker = STYLE['network_simplex' if kind == 'bonneel' else 'deblais']
        for t, dash, face in ((1, '-', color), (16, '--', 'white')):
            x = np.array(BN_SIZES, float)
            lo = np.array([min(bn[kind, f, n, s, t]['seconds'] for s in BN_SEEDS) for n in BN_SIZES])
            hi = np.array([max(bn[kind, f, n, s, t]['seconds'] for s in BN_SEEDS) for n in BN_SIZES])
            ax.vlines(x, lo, hi, color=color, linewidth=1.6, alpha=.5)
            ax.plot(x, [bmed(kind, f, n, t) for n in BN_SIZES], linestyle=dash, marker=marker, color=color, mfc=face, mec=color, ms=3.8,
                    mew=.9, lw=1.1, label=f"{name}, {t} thread{'s' if t > 1 else ''}", zorder=3)
    # The lazy solver of POT, from the campaign of pot/run.py on the same instances.
    color, marker = STYLE['pot']
    x = np.array(BN_SIZES, float)
    ax.vlines(x, [min(pt['pot', f, n, s, 1]['seconds'] for s in BN_SEEDS) for n in BN_SIZES],
              [max(pt['pot', f, n, s, 1]['seconds'] for s in BN_SEEDS) for n in BN_SIZES], color=color, linewidth=1.6, alpha=.5)
    ax.plot(x, [pmed('pot', f, n) for n in BN_SIZES], linestyle='-', marker=marker, color=color, mfc=color, mec=color, ms=4.2,
            mew=.6, lw=1.1, label='POT lazy, 1 thread', zorder=3)
    ax.set(xscale='log', yscale='log', xlabel='Sites per cloud', xlim=(800, 1.25e5))
    ax.set_title(title, loc='left')
    ax.set_xticks([1e3, 1e4, 1e5]); ax.xaxis.set_minor_formatter(NullFormatter())
    style(ax)
axes[0].set_ylabel('Median time (s)')
axes[0].yaxis.set_major_locator(FixedLocator([1e-2, .1, 1, 10, 100, 1000, 10000])); axes[0].yaxis.set_major_formatter(lambda v, _: f'{v:g}')
axes[0].yaxis.set_minor_formatter(NullFormatter())
legend = fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(.5, 1.0), columnspacing=1.0, handlelength=2.1, handletextpad=.5)
fig.tight_layout(w_pad=1.4, rect=(0, 0, 1, .84))
fig.savefig(PAPER / 'bonneel.pdf', metadata={'CreationDate': None, 'ModDate': None})
plt.close(fig)

# Peak resident memory of the three programs. The peaks of deblais come from the memory pass up to the largest
# comparison size and, beyond it, from the shared-site calls of clouds/run.py, which the same launcher starts.
mem_tail = {t: [(n, 1024 * other['same', n, t]['maxrss_kb']) for n in SHARED if n > BIG and ('same', n, t) in other] for t in (1, 16)}
mem_late = sorted((k[3], k[4]) for k in late if k[0] == 'same')
assert all(len(mem_tail[t]) + sum(1 for n, u in mem_late if u == t) == sum(1 for n in SHARED if n > BIG) for t in (1, 16))
# Where the two series meet, the shared-site call and the memory pass on shared sites give close peaks.
mem_join = {t: 1024 * other['same', BIG, t]['maxrss_kb'] / mpeak(BIG, t, 'shared') for t in (1, 16)}
assert all(.75 < v < 1.25 for v in mem_join.values()), mem_join
size_label = lambda b: f'{b / 1e9:.3g} GB' if b >= 1e9 else f'{b / 1e6:.3g} MB'
fig, ax = plt.subplots(figsize=(6.3, 2.9))
x = np.array(BN_SIZES, float)
color, marker = STYLE['network_simplex']
ax.plot(x, [bpeak('bonneel', n) for n in BN_SIZES], linestyle='-', marker=marker, color=color, mfc=color, mec=color, ms=3.8, mew=.9, lw=1.1,
        label='Bonneel', zorder=3)
ax.annotate(size_label(bpeak('bonneel', BIG)), (BIG, bpeak('bonneel', BIG)), xytext=(-5, 2), textcoords='offset points', fontsize=7, va='bottom', ha='right', color='0.2')
color, marker = STYLE['pot']
ax.plot(x, [ppeak('pot', n) for n in BN_SIZES], linestyle='-', marker=marker, color=color, mfc=color, mec=color, ms=4.2, mew=.6, lw=1.1,
        label='POT lazy, 1 thread', zorder=3)
ax.annotate(size_label(ppeak('pot', BIG)), (BIG, ppeak('pot', BIG)), xytext=(-5, 2), textcoords='offset points', fontsize=7, va='bottom', ha='right', color='0.2')
color, marker = STYLE['deblais']
mem_top = {}
for t, dash, face in ((16, '--', 'white'), (1, '-', color)):
    xs = list(BN_SIZES) + [n for n, _ in mem_tail[t]]
    ys = [mpeak(n, t) for n in BN_SIZES] + [v for _, v in mem_tail[t]]
    ax.plot(xs, ys, linestyle=dash, marker=marker, color=color, mfc=face, mec=color, ms=3.8, mew=.9, lw=1.1,
            label=f"deblais, {t} thread{'s' if t > 1 else ''}", zorder=3)
    mem_top[t] = xs[-1], ys[-1]
    # The two series end close to each other: one label above its last point, the other below.
    ax.annotate(size_label(ys[-1]), (xs[-1], ys[-1]), xytext=(-5, 4) if t == 16 else (5, -4), textcoords='offset points',
                fontsize=7, va='bottom' if t == 16 else 'top', ha='right' if t == 16 else 'left', color='0.2')
low, high = min(mpeak(n, 1) for n in BN_SIZES), max([bpeak('bonneel', BIG)] + [v for t in (1, 16) for _, v in mem_tail[t]])
ax.set(xscale='log', yscale='log', xlabel='Sites per cloud', ylabel='Peak resident memory', xlim=(800, 4.5e8), ylim=(low / 2.6, high * 2.2))
ax.axvline(math.sqrt(BIG * min(n for n in SHARED if n > BIG)), color='0.6', lw=.6, ls=':', zorder=1)
ax.text(BIG * .92, low / 1.9, 'comparison instances', fontsize=6.8, color='0.35', ha='right', va='center')
ax.text(BIG * 2.2, low / 1.9, 'shared-site series', fontsize=6.8, color='0.35', ha='left', va='center')
ax.set_xticks([10.0**e for e in range(3, 9)]); ax.xaxis.set_minor_formatter(NullFormatter())
ax.yaxis.set_major_locator(FixedLocator([1e7, 1e8, 1e9, 1e10, 1e11, 1e12])); ax.yaxis.set_minor_formatter(NullFormatter())
ax.yaxis.set_major_formatter(lambda v, _: f'{v / 1e12:g} TB' if v >= 1e12 else f'{v / 1e9:g} GB' if v >= 1e9 else f'{v / 1e6:g} MB')
style(ax)
handles, names = ax.get_legend_handles_labels()
order = [names.index(v) for v in ('Bonneel', 'POT lazy, 1 thread', 'deblais, 1 thread', 'deblais, 16 threads')]
fig.legend([handles[i] for i in order], [names[i] for i in order], loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(.5, 1.0), columnspacing=1.4,
           handlelength=2.1, handletextpad=.5)
fig.tight_layout(rect=(0, 0, 1, .92))
fig.savefig(PAPER / 'memory.pdf', metadata={'CreationDate': None, 'ModDate': None})
plt.close(fig)
# The largest shared-site call of each thread count that returned.
per_site = lambda t: mem_top[t][1] / mem_top[t][0]
power = lambda n: rf'$10^{{{round(math.log10(n))}}}$' if 10 ** round(math.log10(n)) == n else rf'${n // 10 ** int(math.log10(n))}\times10^{{{int(math.log10(n))}}}$'
if mem_top[1][0] == mem_top[16][0]:
    mem_top_text = (f"at {power(mem_top[1][0])} sites per cloud the \\lib{{}} process peaked at {giga(mem_top[1][1])}\\,GB on one thread and {giga(mem_top[16][1])}\\,GB on sixteen, "
                    f"{integer(round(per_site(1)))} and {integer(round(per_site(16)))} bytes per site")
else:
    mem_top_text = (f"the \\lib{{}} process peaked at {giga(mem_top[16][1])}\\,GB on sixteen threads at {power(mem_top[16][0])} sites per cloud, {integer(round(per_site(16)))} bytes per site, "
                    f"and at {giga(mem_top[1][1])}\\,GB on one thread at {power(mem_top[1][0])}")
mem_caption = ''.join(f" The {'one' if t == 1 else 'sixteen'}-thread call at {power(n)} sites was stopped at the limit of {HOURS} hours and is not shown." for n, t in mem_late)

bn_ends = lambda f, t: f'{fold(bn_ratios[f, t][0])} to {fold(bn_ratios[f, t][-1])}'
# Excess of the page count over the kernel's peak, as upper bounds in megabytes.
mem_over = {t: ceiling(max(mem_low[t])[0] / 1e6, 3) for t in (1, 16)}
assert all('times' not in v for v in mem_over.values())
# The widest range over the three instances of a point of Figure 18, as a factor rounded outward.
bn_range = max(max(v) / min(v) for v in
               [[bn[kind, f, n, s, t]['seconds'] for s in BN_SEEDS] for kind in ('bonneel', 'deblais') for f in BN_FAMILIES for n in BN_SIZES for t in (1, 16)]
               + [[pt['pot', f, n, s, 1]['seconds'] for s in BN_SEEDS] for f in BN_FAMILIES for n in BN_SIZES])
assert 1 < bn_range < 1.5
bn_range_text = f'The range over the three instances is at most a factor of {math.ceil(10 * bn_range) / 10:.1f}, about the size of the markers.'
bn_text = rf'''\FloatBarrier
\section{{Point clouds against Bonneel's network simplex}}\label{{sec:bonneel}}
The network simplex of Bonneel et al.~\cite{{bonneel}}, called the reference below, solves the linear program that \lib{{}} solves, on a dense bipartite graph with a stored cost for every pair. This section times both solvers on the same planar clouds, with release {DOT['release']} of \lib{{}}.

\textbf{{Instances.}}
Each cloud has $n$ sites, uniform in $[0,100)^2$, and the costs are squared Euclidean distances. In the \emph{{shared}} family both measures are supported on the same $n$ sites, as in the example program of Bonneel's repository; in the \emph{{distinct}} family the two clouds are independent. Each cloud draws independent integer weights between 1 and $2^{{20}}$ and rescales them to integers that sum to $2^{{40}}$; the masses are these integers times $2^{{-40}}$, random and nonuniform. Every partial sum of such masses is a binary64 number, so the two totals are equal exactly and a simplex method computes its flows without rounding. With separately normalized masses, in the series of Section~\ref{{sec:threads}}, the reference reported \texttt{{INFEASIBLE}} at {WORDS[len(infeasible)]} of {WORDS[len(infeasible) + len(shared_sizes)]} sizes; the records do not establish the cause, and on the masses used here it reported optimal status on every call. There are {WORDS[len(BN_SEEDS)]} instances per family at each of {WORDS[len(BN_SIZES)]} sizes from {integer(BN_SIZES[0])} to {integer(BIG)} sites, and each was solved once on one thread and once on sixteen: {len(BN) // 2} calls per solver.

\textbf{{Protocol.}}
Both programs are compiled in the job from source by g++ 14.2 with the compiler flags \mbox{{\texttt{{-O3 -march=native -fopenmp}}}}. They build their arrays from the same generator and print a hash of them, which agrees on every instance. The reference is compiled from the two headers of the cited revision of its repository~\cite{{bonneel}}, unmodified, and is used as in its example program: a full bipartite graph, binary64 supplies and costs, 64-bit arc identifiers, arc mixing, and the squared distance of every pair stored before the solve. The Makefile of that repository compiles the example with \texttt{{-Ofast}} and further optimization flags; here both programs share the flags above. The timer of the reference covers \texttt{{run()}} alone. The set-up before it, in which the example program builds the graph and fills the costs, is reported separately (Table~\ref{{tab:bonneelmemory}}) and enters no ratio; counting it would only raise the ratios. For \lib{{}} the timer covers the complete \texttt{{solve()}} call, from the coordinates and masses to the plan; the solver is called through its C++ interface with default options and receives these masses as binary64 values. Each call ran alone in a job that held a whole node with two AMD EPYC 9655 processors and {min(bn_memory) / 1e9:.0f}\,GB of memory, with \texttt{{OMP\_PLACES=cores}} and \texttt{{OMP\_PROC\_BIND}} set to \texttt{{close}} for sixteen threads and to \texttt{{spread}} for one. {WORDS[len(bn_nodes)].capitalize()} nodes of this model shared the queue, so the calls on one instance did not always run on the same node. Each call was made once, under a limit of four hours that none reached.

\textbf{{Times.}}
All {len(BN)} calls reported optimal status, and the four costs reported on an instance agree within ${ceiling(max(bn_spread))}$, relatively. \lib{{}} was the faster solver on every instance at both thread counts (Table~\ref{{tab:bonneel}}, Figure~\ref{{fig:bonneel}}), and the ratio of the median times grows with the size. From {integer(BN_SIZES[0])} to {integer(BIG)} sites it goes from {bn_ends('shared', 1)} on shared sites and from {bn_ends('distinct', 1)} on distinct clouds on one thread, and from {bn_ends('shared', 16)} and from {bn_ends('distinct', 16)} on sixteen. At {integer(BIG)} sites per cloud on distinct clouds, the simplex phase of the reference took a median of {fmt(bmed('bonneel', 'distinct', BIG, 1))}\,s on one thread and {fmt(bmed('bonneel', 'distinct', BIG, 16))}\,s on sixteen, and the complete \lib{{}} solve {fmt(bmed('deblais', 'distinct', BIG, 1))}\,s and {fmt(bmed('deblais', 'distinct', BIG, 16))}\,s. On logarithmic axes, the slope between the one-thread medians at 20\,000 and at {integer(BIG)} sites is {bn_power('bonneel')} for the reference, and {bn_power('deblais')} for \lib{{}}. {bn_threads}
''' + bn_table + r'''
\fig{\includegraphics[width=\linewidth]{bonneel.pdf}}{Median time over three instances against the number of sites per cloud, for the complete \lib{} solve, for the simplex phase of Bonneel's network simplex and, from the campaign of Section~\ref{sec:pot} on the same instances, for the lazy solver of POT. @BNRANGE@}{fig:bonneel}
'''.replace('@BNRANGE@', bn_range_text) + rf'''
\textbf{{Set-up and memory.}}
The reference keeps {bn_bytes:.0f} bytes for every pair: a binary64 cost, two 32-bit endpoints and one byte of state. Its process peaked at {giga(bpeak('bonneel', BIG))}\,GB at {integer(BIG)} sites. The set-up before \texttt{{run()}} builds the graph and the solver, stores the cost of every pair in a serial loop, as the example program does, and installs the supplies. At {integer(BIG)} sites it took a median of {fmt(bsetup(BIG))}\,s over the {bn_setups} calls, which the times above exclude. The \lib{{}} process, which holds the coordinates, the masses and the returned plan, peaked at {mega(mpeak(BIG, 1))}\,MB on one thread and {mega(mpeak(BIG, 16))}\,MB on sixteen over both families (Table~\ref{{tab:bonneelmemory}}), and at {mega(mpeak(BIG, 1, 'distinct'))}\,MB and {mega(mpeak(BIG, 16, 'distinct'))}\,MB on the distinct clouds, where the reference also peaked at {giga(bpeak('bonneel', BIG, family='distinct'))}\,GB.

The peaks of \lib{{}} come from a separate pass over the same {len(bn_prints)} instances. Linux carries the peak resident memory of a process across \texttt{{exec}}, so a program never reports less than the program that started it occupied: {mega(1024 * bn_driver)}\,MB for the Python driver of the timing jobs, which is all that they recorded for \lib{{}} in {len(bn_floored)} of its {len(BN) // 2} calls, at up to {integer(max(k[2] for k in bn_floored))} sites. In the separate pass a launcher written in C starts the same program and reads its peak; where the timing jobs of this section recorded more than their driver occupied, the two measurements of \lib{{}} differ by at most {max(1, math.ceil(100 * mem_gap))}\%. Every peak of the reference exceeds that of its driver and is its own. All these peaks are read from the kernel's count of resident pages, which is approximate on these nodes: Linux~{mem_linux[0]}.{mem_linux[1]} counts the resident pages of a process per processor and folds these counts into the total, from which it takes the peak, by batches of {mem_batch} pages, {mega(mem_batch * mem_page)}\,MB, so that an empty program reads as zero. A second run of each call of the pass also counted the resident pages in the page tables of the process when its solve returned. In {sum(map(len, mem_low.values()))} of the {len(MEM)} runs, at up to {integer(max(n for v in mem_low.values() for _, n in v))} sites, this count exceeded the peak that the kernel reported for that same run, by up to {mem_over[1]}\,MB on one thread and {mem_over[16]}\,MB on sixteen. The smallest peaks of \lib{{}} are therefore low by a few megabytes: at {integer(BN_SIZES[0])} sites on one thread the largest such count was {mega(mem_small)}\,MB where Table~\ref{{tab:bonneelmemory}} gives {mega(mpeak(BN_SIZES[0], 1))}\,MB.
''' + bn_memory_table + rf'''
\textbf{{Scope.}}
This comparison covers one geometry and one mass regime: sites uniform in a square, squared distances, and random nonuniform masses that balance exactly. It says nothing of equal masses, of other dimensions or exponents, or of clustered clouds, and the times of \lib{{}} change with the dimension and the mass regime (Section~\ref{{sec:clouds}}). The ratios set a complete solve against the simplex phase of the reference, each called once per instance and thread count on nodes of one model. Neither the one-thread nor the sixteen-thread ratios should be extrapolated beyond {integer(BIG)} sites: in the shared-site series of Section~\ref{{sec:threads}}, from 100\,000 to 200\,000 sites the one-thread time of \lib{{}} grew by a factor of {jump[1]:.0f} and its sixteen-thread time by a factor of {jump[16]:.0f}, so that the ratio of the two fell from {ratios[100000]:.2f} to {ratios[200000]:.2f}. Section~\ref{{sec:pot}} measures the lazy solver of POT, which adapts the reference without its cost table.
'''
rows = []
for f, title in zip(BN_FAMILIES, ('Shared sites', 'Distinct clouds')):
    if rows:
        rows.append(r'\addlinespace')
    rows.append(rf'\multicolumn{{5}}{{@{{}}l}}{{\emph{{{title}}}}}\\')
    for n, ratio in zip(BN_SIZES, pt_ratios[f]):
        rows.append([integer(n), fmt(pmed('deblais', f, n)), fmt(pmed('deblais', f, n, 16)), fmt(pmed('pot', f, n)), fold(ratio)])
pt_table = table(r' & \multicolumn{2}{c}{\lib{} (s)} & \multicolumn{2}{c}{POT lazy, 1 thread}\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}' + '\n' +
                 r'Sites & 1 thread & 16 threads & Time (s) & Ratio\\', rows,
                 r"Complete \lib{} solve against the \texttt{solve\_sample} call of the lazy solver of POT, on the instances of Table~\ref{tab:bonneel}: medians over three instances, and the ratio of the two one-thread medians.",
                 'tab:pot', 'rrrrr', 'htbp')
rows = [[integer(n), mega(ppeak('pot', n, field='baseline_maxrss_kb')), mega(ppeak('pot', n)), mega(states(n)), mega(mpeak(n, 1)), mega(mpeak(n, 16))]
        for n in BN_SIZES]
pt_memory_table = table(r' & \multicolumn{3}{c}{POT lazy (MB)} & \multicolumn{2}{c}{\lib{} peak (MB)}\\\cmidrule(lr){2-4}\cmidrule(lr){5-6}' + '\n' +
                        r'Sites & Before the call & Peak & $n^2/4$ bytes & 1 thread & 16 threads\\', rows,
                        r"Largest peak resident memory of each process over the calls at each size, in MB. For POT, the peak before the call covers the interpreter, the imported packages and the instance, and $n^2/4$ bytes hold two bits for every pair of sites. The peaks of \lib{} are those of Table~\ref{tab:bonneelmemory}.",
                        'tab:potmemory', 'rrrrrr', 'htbp')
pt_ends = lambda f: f'from {fold(pt_ratios[f][0])} to {fold(pt_ratios[f][-1])}'
pt_per_pair = int(f'{bn_bytes:.0f}') * 4
assert pt_per_pair == 68 and len(PT) == 3 * len(bn_prints)
pt_text = rf'''
\FloatBarrier
\section{{Point clouds against the lazy solver of POT}}\label{{sec:pot}}
The dense exact solver of POT adapts the reference of Section~\ref{{sec:bonneel}}. Since release {pins['pot']}, POT also has a lazy variant that stores no cost and computes the cost of an arc from the coordinates each time it prices it~\cite{{pot,potrelease}}. This section times that variant and \lib{{}} on the {len(bn_prints)} instances of Section~\ref{{sec:bonneel}}.

\textbf{{Protocol.}}
POT {pins['pot']} was installed from the wheel that the Python Package Index distributes, in CPython {META['pot']['python']} with NumPy {pins['numpy']} and SciPy {pins['scipy']}; the supplement pins the three wheels by hash. A C++ program writes each instance with the generator of Section~\ref{{sec:bonneel}}, and the Python program that reads it recomputes the hash of the arrays, which is that of the campaign of that section on every instance. The solver is called as \texttt{{ot.solve\_sample(x, y, a, b, metric=\textquotesingle{{}}sqeuclidean\textquotesingle{{}}, lazy=True, max\_iter=10**15)}}, and the timer covers this call alone, without the start of the interpreter, the imports or the reading of the instance. The lazy solver has no thread parameter; it ran on one thread, in a process bound to one core. The limit on the number of pivots was raised because its default, 100\,000, does not suffice here: with the default, on the first instance of each family, the call ended with POT's warning that the limit was reached before optimality at every size from {integer(limit_from)} sites, and reported costs from {min(stopped.values()):.2f} to {max(stopped.values()):.1f} times the optimal ones. A cost below the optimum cannot be that of a feasible plan; the plans of these stopped calls were not kept. \lib{{}} was run again in the same jobs, on one thread and on sixteen, with the program, the compiler and the flags of Section~\ref{{sec:bonneel}}. Each call ran alone on a whole node with two AMD EPYC 9655 processors and {min(pt_memory) / 1e9:.0f}\,GB of memory, and was made once, under a limit of twelve hours that none reached; {WORDS[len(pt_nodes)]} such nodes shared the queue.

''' + pt_table + rf'''
\textbf{{Times.}}
All {len(PT)} calls reported optimal status. On every instance, the three reported costs, the cost recomputed from the plan of POT and the cost of \lib{{}} recorded in the campaign of Section~\ref{{sec:bonneel}} agree within ${ceiling(max(pt_spread))}$, relatively; every plan of POT reproduces both marginals, has no negative entry and has $2n-1$ stored entries. \lib{{}} was the faster solver on every instance at both thread counts (Table~\ref{{tab:pot}}), and the ratio of the one-thread medians grows with the size: from {integer(BN_SIZES[0])} to {integer(BIG)} sites it goes {pt_ends('shared')} on shared sites and {pt_ends('distinct')} on distinct clouds. At {integer(BIG)} sites per cloud on distinct clouds, the lazy solver took a median of {fmt(pmed('pot', 'distinct', BIG))}\,s, and \lib{{}} {fmt(pmed('deblais', 'distinct', BIG))}\,s on one thread and {fmt(pmed('deblais', 'distinct', BIG, 16))}\,s on sixteen. On logarithmic axes, the slope between the medians of the lazy solver at 20\,000 and at {integer(BIG)} sites is {pt_slope['shared']:.2f} on shared sites and {pt_slope['distinct']:.2f} on distinct clouds. The lazy solver was also slower than the simplex phase of Bonneel's dense program, which is compiled for the node and timed without its set-up: its medians are {min(pt_dense):.1f} to {max(pt_dense):.1f} times those of that phase on one thread in Table~\ref{{tab:bonneel}}, measured on the same instances in the campaign of Section~\ref{{sec:bonneel}} (Figure~\ref{{fig:bonneel}}). From 10\,000 sites, the medians of \lib{{}} in the two campaigns differ by at most {math.ceil(100 * max(v for n, v in pt_gap.items() if n >= 10000))}\%.

\textbf{{Memory.}}
The lazy solver stores neither a cost nor endpoints for the pairs of sites, but it keeps the state of every pair on two bits: $nm/4$ bytes, {giga(states(BIG))}\,GB at {integer(BIG)} sites per cloud. Its release notes give its memory as $O(n+m)$~\cite{{potrelease}}; the measured peaks follow the count of states (Table~\ref{{tab:potmemory}}). At {integer(BIG)} sites the POT process peaked at {giga(ppeak('pot', BIG))}\,GB, {giga(grown(BIG))}\,GB above its peak before the call, and the \lib{{}} process at {mega(mpeak(BIG, 1))}\,MB on one thread. Two bits per pair are {pt_per_pair} times less than the {bn_bytes:.0f} bytes of the dense reference, and still quadratic: $10^6$ sites per cloud would need {states(10**6) / 1e9:.0f}\,GB of states, and $10^8$ sites {states(10**8) / 1e15:.1f} petabytes. Figure~\ref{{fig:memory}} gathers the peaks of the three programs and continues those of \lib{{}} with the shared-site series of Section~\ref{{sec:threads}}, whose calls the launcher of Section~\ref{{sec:bonneel}} starts: {mem_top_text}.
''' + pt_memory_table + r'''
\fig{\includegraphics[width=\linewidth]{memory.pdf}}{Peak resident memory of each process against the number of sites per cloud. Up to 100\,000 sites, on the instances of Sections~\ref{sec:bonneel} and~\ref{sec:pot}: the largest peak over the calls at each size, from the separate memory pass for \lib{}. Beyond, on the shared-site series of Section~\ref{sec:threads}: one call per size and thread count.''' + mem_caption + r'''}{fig:memory}
''' + rf'''
\textbf{{Scope.}}
This comparison shares the limits of the previous one: one geometry, one mass regime, and one call per instance on nodes of one model. POT is measured as its users install and call it, from its wheel and through its Python interface, whereas \lib{{}} is a C++ program compiled in the job for the processor of the node; the timer of POT covers all of \texttt{{solve\_sample}}. The lazy solver can start from given potentials, an option that was not used. The dense and sparse solvers of POT were not measured.
'''
assert BIG == 100000 and ratios[200000] < ratios[100000]
shared123 = (f" (the {WORDS[len(BN_SEEDS)]} shared-site instances of Section~\\ref{{sec:bonneel}}, whose masses balance exactly, gave medians of "
             f"{fmt(bmed('deblais', 'shared', BIG, 1))}\\,s and {fmt(bmed('deblais', 'shared', BIG, 16))}\\,s at that size, "
             f"a ratio of {bmed('deblais', 'shared', BIG, 1) / bmed('deblais', 'shared', BIG, 16):.1f})")
assert text.count('@SHARED123@') == 1
text = bn_text + pt_text + text.replace('@SHARED123@', shared123)
# The abstract of article.tex states numbers of these records; it must agree with them.
article = ' '.join((PAPER / 'article.tex').read_text().split())
abstract = article[article.index(r'\textbf{Abstract.}'):article.index(r'\par}', article.index(r'\textbf{Abstract.}'))]
bsp_all = [bsp[t][n] for t in (1, MANY) for n in SIDES]
S = last_side
variables = S ** 4
mine256, grid256 = matched('gridot', 256, 1)
mine512, grid512 = matched('gridot', 512, 1)
many512 = st.median(cpu[k[:4] + (MANY,)]['wall_seconds'] for k in set512)
# The abstract compares medians over the same pairs; at side 256 GridOT returned on all ten.
assert len(wall('gridot', 256, 1)) == len(keys(256, 1)) and mine256 == med('deblais', 256, 1)
assert not any(wall('matryoshka', 512, t) for t in (1, MANY)) and 0 < len(set512) < len(keys(512, 1))
# Below side 128 the median solves take less than a tenth of a second, and GridOT is often faster.
assert all(med(m, n, t) < 0.1 for m in ('deblais', 'gridot') for n in SIDES[:2] for t in (1, MANY))
assert all(beats('gridot', n, t) >= 0.4 * len(keys(n, t)) for n in SIDES[:2] for t in (1, MANY))
# Bonneel's network simplex on DOTmark: every pair of side 128, the time limit at side 256 on one core, no plan at side 512.
BONNEEL = 'network_simplex'
status256 = collections.Counter(runs[BONNEEL][k]['status'] for k in keys(256, 1))
# Beyond side 128 on one core, every case of Bonneel's solver reached the time limit or was skipped; that limit.
assert {runs[BONNEEL][k]['status'] for n in SIDES[3:] for k in keys(n, 1)} == {'timeout', 'skipped'}
dot_limit = {r['limit_seconds'] for r in EXT if r['status'] == 'timeout'}
assert len(dot_limit) == 1
dot_limit = dot_limit.pop()
assert len(wall(BONNEEL, 128, 1)) == len(keys(128, 1)) == len(classes) and med('deblais', 128, 1) < 0.5
assert set(status256) == {'timeout', 'skipped'} and not any(wall(BONNEEL, n, 1) for n in SIDES[3:]) and summary[-1][0] == S
assert not any(wall(BONNEEL, S, t) for t in (1, MANY))
far = lambda kind, t: fmt(bmed(kind, 'distinct', BIG, t))
# The cases at 10^8 sites per cloud: which returned, and the range of the planar times.
done8 = [(d, m) for d in (2, 3, 4) for m in MASSES if (d, m, 10**8) in medians]
plane8 = {m: medians[2, m, 10**8] for m in MASSES}
assert all(seed_count(10**8) == 1 and len(cloud[d, m, 10**8]) == 1 for d, m in done8)
assert min(plane8, key=plane8.get) == 'random' and max(plane8, key=plane8.get) == 'uniform'
assert {m for m, _ in compared} == {'gridot', 'matryoshka', 'network_simplex'}
expected = [
    f"On independent clouds of {integer(BIG)} sites each, uniform in a square, with exactly balanced masses, \\lib{{}} took a median of {far('deblais', 1)}\\,s on one thread of an AMD EPYC 9655 and {far('deblais', 16)}\\,s on sixteen over {WORDS[len(BN_SEEDS)]} instances; the simplex phase alone of Bonneel's solver took {far('bonneel', 1)}\\,s and {far('bonneel', 16)}\\,s, {fold(bratio('distinct', BIG, 1))} and {fold(bratio('distinct', BIG, 16))} times as long, and its process peaked at {giga(bpeak('bonneel', BIG, family='distinct'))}\\,GB against at most {math.ceil(mpeak(BIG, family='distinct') / 1e6)}\\,MB",
    f"POT's lazy solver took {fmt(pmed('pot', 'distinct', BIG))}\\,s on one thread and peaked at {giga(ppeak('pot', BIG, family='distinct'))}\\,GB",
    f"\\lib{{}} was the fastest on each of the {len(bn_prints)} instances, from {integer(BN_SIZES[0])} sites up. With",
    f"With $10^8$ sites per cloud in the plane, where the cost table would fill {8 * (10 ** 8) ** 2 / 1e15:.0f} petabytes, single solves on 192 threads took {plane8['random'] / 60:.1f} minutes with random real masses and {plane8['uniform'] / 3600:.1f} hours with equal masses",
    f"On DOTmark images of side {S}, where Bonneel's solver returned no plan under our limits, \\lib{{}} solved all {summary[-1][1]} pairs with medians of {summary[-1][2]}\\,s on one core and {summary[-1][3]}\\,s on sixteen",
    f"GridOT, an exact solver for grids, was often faster below side {SIDES[2]}; at side 256 its one-core median on ten pairs was {fmt(grid256)}\\,s against {fmt(mine256)}\\,s",
    f"The approximate BSP-OT had the lowest median times from side {SIDES[1]}, with single couplings costing {round(min(bsp_all) * 100)} to {round(max(bsp_all) * 100)}\\% more than exact plans in the median",
]
# The measurements contribution of the introduction repeats the comparisons with Bonneel's solver and with GridOT.
# The case that did not return at 10^8 sites, if any, was stopped at the limit.
assert len(MASSES) == 3 and len(done8) in (8, 9) and len(missing_cloud) == 9 - len(done8)
stopped8 = '' if len(done8) == 9 else f', and the ninth was stopped at a limit of {HOURS} hours'
intro = [
    f"On independent clouds of {integer(BIG)} sites each, uniform in a square, \\lib{{}} took a median of {far('deblais', 1)}\\,s on one thread and {far('deblais', 16)}\\,s on sixteen, where the simplex phase alone of Bonneel's solver took {far('bonneel', 1)}\\,s and {far('bonneel', 16)}\\,s",
    f"Bonneel's solver, with a one-core median of {fmt(med(BONNEEL, SIDES[2], 1))}\\,s at side {SIDES[2]} against {fmt(med('deblais', SIDES[2], 1))}\\,s for \\lib{{}} on the same ten pairs, returned no plan on one core beyond that side, where its calls reached the limit of {integer(dot_limit)}\\,s or were skipped",
    f"covers only sites drawn uniformly in a square, with random nonuniform masses that balance exactly, {WORDS[len(BN_SEEDS)]} instances per family and size and one call at each thread count",
    f"All {integer(len(CPU) // 2)} DOTmark instances were solved on one and sixteen cores",
    f"in {tally(1)} one-core comparisons with a plan returned by Bonneel's solver, GridOT or MatryoshkaIIO (the three exact solvers of Section~\\ref{{sec:cpusolvers}}), and in {tally(MANY)} on sixteen cores, where GridOT and MatryoshkaIIO remain sequential; at side 32 on one core, GridOT had the shorter recorded time on {beats('gridot', 32, 1)} of the {len(keys(32, 1))} pairs and the lower CPU time on {cpu_beats('gridot', 32)}.",
    f"{'all ' + WORDS[len(done8)] if len(done8) == 3 * len(MASSES) else WORDS[len(done8)] + ' of the ' + WORDS[3 * len(MASSES)]} cases at that size, in two to four dimensions and three mass regimes, returned with optimal status{stopped8}; the planar ones took from {plane8['random'] / 60:.1f} minutes with random real masses to {plane8['uniform'] / 3600:.1f} hours with equal masses",
    f"on distinct clouds of {integer(BIG)} sites that phase took {fold(bratio('distinct', BIG, 1))} times as long on one thread, and the process of that solver peaked at {giga(bpeak('bonneel', BIG, family='distinct'))}\\,GB against at most {math.ceil(mpeak(BIG, family='distinct') / 1e6)}\\,MB for \\lib{{}}.",
    f"planar clouds of $10^8$ sites each took {plane8['random'] / 60:.1f} minutes to {plane8['uniform'] / 3600:.1f} hours on one node",
    f"was faster than the simplex phase of Bonneel's solver at every size from {integer(BN_SIZES[0])} to {integer(BN_SIZES[-1])} sites",
    f"The lazy solver of POT took {fmt(pmed('pot', 'distinct', BIG))}\\,s on one thread on the same clouds",
    f"its implementation keeps two bits of state for every pair, $nm/4$ bytes",
    f"on these clouds it took {fold(pt_ratios['distinct'][-1])} times as long as \\lib{{}} on one thread",
    f"GridOT was often faster on grids below side {SIDES[2]}, and the approximate BSP-OT had the lowest median times from side {SIDES[1]}",
]
missing_intro = [e for e in intro if e not in article]
assert not missing_intro, missing_intro
missing_abstract = [e for e in expected if e not in abstract]
assert not missing_abstract, missing_abstract
assert all(r['status'] == 'optimal' for r in CPU) and len(CPU) == 2 * len({k[:4] for k in cpu})
assert all(med('bspot', n, t) < min(med(m, n, t) for m in ('deblais',) + METHODS[:-1] if wall(m, n, t)) for n in SIDES[1:] for t in (1, MANY))
(PAPER/'performance.tex').write_text(text)
print(f'Validated {len(CPU)} grid calls, {len(EXT)} other-solver cases, {len(RAW)} point-cloud records, {len(BN)} calls of the comparison with the Bonneel solver, {len(PT)} of the comparison with POT and {len(MEM)} of the memory pass; regenerated performance.tex and five figures.')
