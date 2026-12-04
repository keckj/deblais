"""Validate the frozen measurements and regenerate the paper's tables/figures.

Point clouds and controls use release 1.2.1, the DOTmark CPU calls release 1.2.2.

Run: python reports/deblais/reproduction/performance_121.py
Requires numpy and matplotlib. Inputs are resolved relative to this script.
Only completed seed sets enter cloud medians; only paired grid calls enter
speedups; incomplete DOTmark resolutions do not enter population summaries.
"""
import csv
import itertools
import json
import math
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
PAPER = ROOT.parent
META = json.loads((ROOT / 'snapshot-121.json').read_text())
CPU = [json.loads(s) for s in (ROOT / 'dotmark_121_cpu.jsonl').read_text().splitlines()]
RAW = [json.loads(s) for s in (ROOT / 'clouds_121/measurements.jsonl').read_text().splitlines()]
GPU = list(csv.DictReader((ROOT / 'dotmark_121_gpu.csv').open()))
assert META['release'] == '1.2.1' and META['dotmark_release'] == '1.2.2'
assert len(CPU) == META['cpu_rows'] and len(RAW) == META['cloud_rows']
STOPPED = {k: v['elapsed_seconds'] for k, v in META['stopped'].items()}
for k, v in META['stopped'].items():
    assert abs(v['job_stopped'] - v['previous_case_ended'] - v['elapsed_seconds']) < 1
    assert any(abs(r['start'] + r['wall'] - v['previous_case_ended']) < 1 for r in RAW if str(r['job']) == str(v['job']))
SIDES = (32, 64, 128, 256, 512)
MANY = 16  # the multi-core allocation of the DOTmark campaign
MASSES = ('uniform', 'integer', 'random')
LABELS = ('Equal masses', 'Integer inputs', 'Real masses')
COLORS = ('#155d55', '#9b421e', '#315a9e')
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
for r in RAW:
    key = r['kind'], r['dimension'], r['masses'], r['n'], r['threads'], r['seed']
    assert key not in seen and r['revision'] == META['revision'] and 'EPYC 9655' in r['cpu']
    seen.add(key)
    if r['kind'] == 'reference':
        other[r['kind'], r['n'], r['threads']] = r
        continue
    if r['status'] != 'ok':
        continue
    assert r['returncode'] == 0
    assert r['output'].strip().endswith(' optimal')
    assert math.isfinite(r['seconds']) and r['seconds'] > 0 and math.isfinite(r['cost'])
    if r['kind'] == 'cloud':
        assert r['threads'] == 192
        cloud[r['dimension'], r['masses'], r['n']][r['seed']] = r['seconds']
    else:
        other[r['kind'], r['n'], r['threads']] = r
medians = {}
for key, seeds in cloud.items():
    n = key[-1]
    count = 3 if n <= 300000 else 2 if n <= 3000000 else 1
    if set(seeds) == set(range(1, count + 1)):
        medians[key] = st.median(seeds.values())

def counters(dim, mass, n):
    rows = [r for r in RAW if (r['kind'], r['dimension'], r['masses'], r['n']) == ('cloud', dim, mass, n)]
    values = [tuple(map(float, re.search(r'\(start ([\d.]+) s\)  pivots (\d+)  bids (\d+)', r['output']).groups())) for r in rows]
    return [st.median(v) for v in zip(*values)]

assert round(counters(3, 'random', 1000000)[0], 2) == 8.49
assert round(counters(4, 'random', 1000000)[0], 2) == 31.81
assert round(counters(4, 'random', 100000000)[1] / 1e6, 1) == 157.5

def fmt(value):
    # Three significant digits, trailing zeros kept: 0.0800, 23.0.
    return integer(round(value)) if value >= 1000 else f'{value:#.3g}'.rstrip('.')

def hours(seconds):
    return f'{int(seconds / 360) / 10:.1f}'

def bound(seconds):
    # A lower bound on a solve that was stopped, rounded down to three digits.
    digits = 10 ** (len(str(int(seconds))) - 3)
    return r'$>$' + integer(int(seconds) // digits * digits)

def integer(value):
    return f'{value:,}'.replace(',', r'\,')

def scientific(value, signed=False, pad=False):
    mantissa, exp = f'{abs(value):.2e}'.split('e')
    sign = ('-' if value < 0 else '+') if signed else ''
    # pad: keep mantissas aligned in a right-aligned column.
    filler = r'\phantom{{}\times10^{-0}}' if pad else ''
    return rf'${sign}{mantissa}{filler}$' if int(exp) == 0 else rf'${sign}{mantissa}\times10^{{{int(exp)}}}$'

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
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Latin Modern Roman', 'DejaVu Serif'],
                     'mathtext.fontset': 'cm', 'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.linewidth': .6})

def style(ax):
    ax.spines[['right', 'top']].set_visible(False)
    ax.grid(axis='y', alpha=.2)

# Complete grid strata and paired speedups.
complete = []
summary = []
for n in SIDES:
    expected = {(c, n, a, b, t) for c in classes for a, b in itertools.combinations(range(1001, 1011), 2) for t in (1, MANY)}
    if not expected.issubset(cpu):
        continue
    complete.append(n)
    one = [cpu[k]['wall_seconds'] for k in sorted(expected) if k[-1] == 1]
    many = [cpu[k]['wall_seconds'] for k in sorted(expected) if k[-1] == MANY]
    ratios = [a / b for a, b in zip(one, many)]
    summary.append([n, 450, fmt(st.median(one)), fmt(st.median(many)), f'{st.median(ratios):.2f}'])
assert complete and complete == list(SIDES[:len(complete)])
last_side = complete[-1]
finished_cpu = len(cpu) == 4500 and complete == list(SIDES)
# A resolution measured on a subset of its pairs is reported on its own row.
subset = sorted(k[:4] for k in cpu if k[1] not in complete and k[-1] == 1 and k[:4] + (MANY,) in cpu)
subset_note = ''
if subset:
    assert {k[1] for k in subset} == {512} and not any(k[1] == 512 and k[:4] not in subset for k in cpu)
    one = [cpu[k + (1,)]['wall_seconds'] for k in subset]
    many = [cpu[k + (MANY,)]['wall_seconds'] for k in subset]
    summary.append(r'\midrule')
    summary.append([r'512\rlap{$^\ast$}', len(subset), fmt(st.median(one)), fmt(st.median(many)),
                    f'{st.median([a / b for a, b in zip(one, many)]):.2f}'])
    per_class = {c: sum(k[0] == c for k in subset) for c in classes}
    with_first = sum(k[2] == 1001 for k in subset)
    assert with_first == 9 * len(classes)
    others = sorted(k for k in subset if k[2] != 1001)
    assert {k[2:] for k in others} == {(1002, 1003)}
    same_at_last = [cpu[(k[0], last_side) + k[2:] + (1,)]['wall_seconds'] / cpu[(k[0], last_side) + k[2:] + (MANY,)]['wall_seconds'] for k in subset]
    subset_note = (f' At side 512 the measured subset has {len(subset)} pairs: the nine pairs that contain '
                   f'image 1001 in each of the {len(classes)} classes, and the pair 1002--1003 in {len(others)} classes, in the order of the run. It is not '
                   f'a random sample. On the same {len(subset)} pairs at side {last_side}, the median paired speedup is '
                   f'{st.median(same_at_last):.2f}, against {summary[len(complete) - 1][-1]} on all 450.')
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.55), gridspec_kw={'width_ratios': (1, 1.05)})
ax = axes[0]
for t, color, marker, label in [(1, COLORS[0], 'o', '1 core'), (MANY, COLORS[1], 's', f'{MANY} cores')]:
    times = [[cpu[k]['wall_seconds'] for k in cpu if k[1] == n and k[-1] == t] for n in complete]
    x = np.array(complete, float)**2
    ax.fill_between(x, [np.percentile(v, 10) for v in times], [np.percentile(v, 90) for v in times], color=color, alpha=.15, lw=0)
    ax.plot(x, [st.median(v) for v in times], '-', marker=marker, color=color, label=label, markersize=3.5, lw=1.2)
    if subset:
        sub = [cpu[k + (t,)]['wall_seconds'] for k in subset]
        # The dotted segment follows the same pairs from the last complete side.
        same = [cpu[(k[0], last_side) + k[2:] + (t,)]['wall_seconds'] for k in subset]
        ax.plot([x[-1], 512.**2], [st.median(same), st.median(sub)], ':', color=color, lw=1.1)
        ax.plot(x[-1], st.median(same), marker, mfc='white', mec=color, ms=2.5)
        ax.errorbar(512.**2, st.median(sub), yerr=[[st.median(sub) - np.percentile(sub, 10)], [np.percentile(sub, 90) - st.median(sub)]],
                    fmt=marker, mfc='white', mec=color, ecolor=color, ms=3.5, lw=.8, capsize=0)
x0 = np.array([32., 512.])**2
# The slope guide starts a third below the one-core median at side 32.
base = st.median(cpu[k]['wall_seconds'] for k in cpu if k[1] == 32 and k[-1] == 1) / 3
ax.plot(x0, base * (x0 / x0[0]), color='0.55', lw=.7, ls='--')
ax.text(181.**2, base * (181 / 32)**2 * .72, r'slope 1', color='0.4', fontsize=7, rotation=27, ha='center', va='top')
sides = complete + ([512] if subset else [])
ax.set(xscale='log', yscale='log', ylabel='Solver time (s)', xlabel='Image side (pixels per image = side$^2$)')
ax.set_xticks(np.array(sides, float)**2, [str(n) for n in sides]); ax.xaxis.set_minor_locator(NullLocator()); ax.set_xlim(26.**2, 640.**2)
if subset:
    ax.annotate(f'{len(subset)} pairs', (512.**2, st.median([cpu[k + (1,)]['wall_seconds'] for k in subset])), xytext=(0, 7),
                textcoords='offset points', ha='center', va='bottom', fontsize=7, color='0.35')
ax.legend(frameon=False, loc='upper left')
ax.set_title('(a) Median and 10th–90th percentiles', loc='left')
ax = axes[1]
for t, color, marker, dy in [(1, COLORS[0], 'o', .17), (MANY, COLORS[1], 's', -.17)]:
    for i, c in enumerate(classes):
        y = len(classes) - 1 - i + dy
        times = [r['wall_seconds'] for r in CPU if r['class'] == c and r['n'] == last_side and r['threads'] == t]
        ax.plot(np.percentile(times, [10, 90]), [y, y], color=color, lw=1)
        ax.plot(st.median(times), y, marker, color=color, ms=3.5)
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
fig.savefig(PAPER / 'dotmark-121.pdf', metadata={'CreationDate': None, 'ModDate': None})
plt.close(fig)

text = r'''\FloatBarrier
\section{Weighted transport on DOTmark}\label{sec:dotmark}
DOTmark~\cite{dotmark} supplies ten image classes with ten images each. The 45 unordered pairs in each class give 450 instances at each of five resolutions. We normalize both images to mass one and use squared Euclidean distances on the grid $(i/n,j/n)$, where $n$ is the image side. Zero pixels remain inactive sites.

\textbf{Protocol and coverage.}
The CPU measurements use a \lib{} 1.2.2 wheel, built like the published 1.2.1 wheels, on nodes with two AMD EPYC 9655 processors (96 cores each). Each job holds a whole node and runs one solve at a time, pinned to one physical core or to @MANYWORD@ physical cores of one NUMA domain. Each measurement is the first call in a fresh process, so the @MANYWORD@-core times include the start of the thread pool. The timer surrounds \texttt{solve\_grid}, after imports and input conversion, and includes return of the sparse plan. Each instance is called once at each allocation; ratios compare the same image pair. The data set contains @COUNT@ calls (Table~\ref{tab:dot-full}, Figure~\ref{fig:dotmark}). @COVERAGE@

All recorded calls reported \texttt{optimal}, had zero negative mass and passed reconstruction of the cost (relative tolerance $10^{-10}$, absolute tolerance $10^{-15}$) and maximum individual marginal error $5\times10^{-14}$. Define
\[
 e_1(P)=\max\{\|P\one-a\|_1,\|P^\mathsf{T}\one-b\|_1\}.
\]
The largest measured $e_1$ was @ERR@. These checks do not include an independent all-pairs dual audit of every returned plan.
'''
coverage = (r'All 450 pairs are measured at both allocations at every resolution, including $512\times512$.' if finished_cpu else
            f'All 450 pairs are measured at both allocations through side {last_side}. '
            + subset_note + ' Pairs share images and are not independent replicates.')
text = text.replace('@COVERAGE@', coverage)
text = text.replace('@COUNT@', integer(len(CPU))).replace('@ONE@', str(sum(r['n']==512 and r['threads']==1 for r in CPU))).replace('@MANYWORD@', 'sixteen').replace('@ERR@', scientific(max(r['marginal_l1'] for r in CPU)))
text += table(r' & & \multicolumn{2}{c}{Median time (s)} & \\\cmidrule(lr){3-4}' + '\n' + r'Side & Pairs & 1 core & ' + f'{MANY} cores' + r' & Speedup\\', summary,
    r'DOTmark on one dual-socket AMD EPYC 9655 node. Times are medians over the listed pairs; speedup is the median of within-pair ratios $t_1/t_{' + str(MANY) + '}$.' + (r' $^\ast$Subset described in the text.' if subset else ''), 'tab:dot-full', 'rrrrr')
text += r'''
\fig{\includegraphics[width=\linewidth]{dotmark-121.pdf}}{DOTmark solve times on one dual-socket AMD EPYC 9655 node. (a) Medians with 10th--90th percentile bands over all 450 pairs@SUBSETFIG@; the dashed line has slope one in the number of pixels. (b) Class medians at side @LASTSIDE@ on one core (circles) and @MANYWORD@ (squares), with the same percentile ranges over 45 pairs per class.}{fig:dotmark}
The median paired speedup is @SPEEDFIRST@ at side 32 and @SPEEDLAST@ at side @LASTSIDE@.@SUBSET@ Small instances do not amortize the parallel overhead; @MANYWORD@ available cores do not imply a @MANYWORD@fold speedup. The complete solve includes initialization, sequential basis changes and output work as well as parallel searches. The journals do not separate those costs. A fixed side length also hides variation in active support and image structure, visible in the class distributions.

\subsection{CPU and GPU returns on a common image pair}\label{sec:pair121}
Images 1001 and 1002 of WhiteNoise are measured at all five sizes and both CPU allocations. The HALO~\cite{halo,cupdlpx} and HOT~\cite{hot} observations come from an earlier campaign on a workstation with an NVIDIA GeForce RTX 5090 and an eight-core Intel i7-9700K, so CPU and GPU times are taken on different machines. GPU elapsed times include return of the coupling. HALO runs with the default settings of its solver and HOT with tolerance $10^{-6}$. The calls run in separate sessions, and each entry below is one observation. The GPU processes had eight CPU threads available. HOT was not run at sides 256 and 512. Table~\ref{tab:pair121} gives the times and Table~\ref{tab:gpu-quality} the costs of the returned couplings.
'''
text = text.replace('@MANYWORD@', 'sixteen').replace('@SUBSETFIG@', '; open markers show the subset at side 512, joined by a dotted line to the median of the same pairs at side @LASTSIDE@' if subset else '').replace('@LASTSIDE@', str(last_side)).replace('@SUBSET@', f' On the side-512 subset it is {summary[-1][-1]}, with median times of {summary[-1][2]}\\,s and {summary[-1][3]}\\,s.' if subset else '').replace('@SPEEDFIRST@', summary[0][-1]).replace('@SPEEDLAST@', summary[len(complete) - 1][-1])
white = lambda n,t: cpu['WhiteNoise',n,1001,1002,t]
gpu = {(r['method'],int(r['n'])):r for r in GPU if r['class']=='WhiteNoise' and (r['first'],r['second'])==('1001','1002')}
rows=[]
for n in SIDES:
    rows.append([n,fmt(white(n,1)['wall_seconds']),fmt(white(n,MANY)['wall_seconds'])]+[fmt(float(gpu[m,n]['wall_seconds'])) if (m,n) in gpu else '---' for m in ['halo','hot']])
text += table(r' & \multicolumn{2}{c}{\lib{} (s)} & \multicolumn{2}{c}{GPU (s)}\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}' + '\n' + r'Side & 1 core & ' + f'{MANY} cores' + r' & HALO & HOT\\',rows,
    r'WhiteNoise 1001--1002: \lib{} on the EPYC node, HALO and HOT on the RTX 5090. A dash marks a case that was not run.', 'tab:pair121', 'rrrrr')
rows=[]
quality={}
for (m,n),r in sorted(gpu.items(),key=lambda x:(x[0][1],x[0][0])):
    cost=float(r['cost']); ref=white(n,1)['cost']; e1=float(r['marginal_l1'])
    reported=(float(r['reported_cost'])-ref)/ref if r['reported_cost'] else None
    allowance=2*(1-1/n)**2*e1/ref
    quality[m,n]=dict(returned=(cost-ref)/ref,reported=reported,e1=e1,allowance=allowance,
                      seconds=float(r['wall_seconds']),recovery=float(r['recovery_seconds'] or 0))
    rows.append([n,m.upper(),scientific(reported,True,True) if reported is not None else '---',scientific((cost-ref)/ref,True,True),scientific(e1),fmt(allowance)])
text += table(['Side', 'GPU solver', 'Reported objective', 'Coupling cost', '$e_1(P)$', r'$C_{\max}e_1/V$'],rows,
    r'Signed cost differences relative to the matching one-core \lib{} cost $V$, on normalized masses: the objective reported by the solver, where the harness recorded one, and the cost of the returned coupling. The last column is the repair allowance defined below, relative to $V$.', 'tab:gpu-quality', 'rlrrrr')
halo, hot = quality['halo',512], quality['hot',128]
below = [n for (m,n),q in sorted(quality.items()) if m=='halo' and q['returned']<0]
below_text = ('At side ' + ' and '.join(map(str,below)) + r' its coupling costs less than the \lib{} reference; if that reference is optimal, only an infeasible plan can do this. ') if below else ''
text += rf'''
At side 512 HALO returns in {fmt(halo['seconds'])}\,s, compared with {fmt(white(512,1)['wall_seconds'])}\,s on one CPU core and {fmt(white(512,MANY)['wall_seconds'])}\,s on sixteen, on different hardware. These are achieved operating points, not timings at equal accuracy. A returned coupling has marginal residuals, so its cost need not be an upper bound on $V$: for nonnegative costs, nonnegative plans and unit total mass, trimming excesses, which does not increase a nonnegative cost, and filling the remaining deficits as in~\cite{{rounding}} gives the allowance
\[
 V\le\cost(P)+C_{{\max}} e_1(P),\qquad C_{{\max}}=2(1-1/n)^2,
\]
with $n$ the image side: after trimming, the missing mass is at most $\tfrac12(\|P\one-a\|_1+\|P^\mathsf{{T}}\one-b\|_1)\le e_1(P)$, and each unit filled costs at most $C_{{\max}}$. For HALO at side 512 the relative cost difference is {scientific(halo['returned'],True)}, but the allowance is {fmt(halo['allowance'])} times $V$: the difference does not measure accuracy. {below_text}For HOT at side 128 the reported objective has relative difference {scientific(hot['reported'],True)} from $V$, while the coupling that the benchmark harness recovers from its output has relative difference {scientific(hot['returned'],True)}; most of that discrepancy arises in the recovery, which takes {100*hot['recovery']/hot['seconds']:.0f}\% of the {fmt(hot['seconds'])}\,s.
'''
text += r'''
A dual lower estimate is additionally needed to bound the suboptimality of the repaired plan. The recorded CPU costs supply a comparison value, not that independent lower estimate.

\section{Point clouds: size, dimension and mass regime}\label{sec:clouds}
Source and target sites are independently uniform in the unit cube. For each size, dimension and seed, the same coordinates are used for three regimes: uniform probabilities $1/n$, integer weights from 1 to 10 with target weights adjusted to balance supply, and independent weights $0.1+U(0,1)$ normalized on each side. All solves use squared distances on nodes with two AMD EPYC 9655 processors, GCC 14.2 and 192 OpenMP threads allocated. The timer covers the complete C++ solve and excludes input generation.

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
        ax.vlines(x,lo/x*1e6,hi/x*1e6,color=color,linewidth=1.6,alpha=.6)
    ax.set(title=f'{dim}D',xlabel='Sites per cloud',xscale='log',yscale='log',xlim=(6e2,1.8e8))
    ax.set_xticks([1e3,1e5,1e7,1e8]);style(ax)
# The stopped 4D integer-input solve: a lower bound, drawn as an open marker with an upward arrow.
_low = STOPPED['cloud-100000000-4-integer-1-192'] / 1e8 * 1e6
_ax = axes[2]; _ax.set_ylim(top=2000)
_ax.plot([3e7, 1e8], [medians[4, 'integer', 30000000] / 3e7 * 1e6, _low], color=COLORS[1], lw=.8, ls=DASHES[1], alpha=.55)
_ax.plot(1e8, _low, MARKERS[1], mfc='white', mec=COLORS[1], ms=3.5, mew=.9)
_ax.annotate('', xy=(1e8, _low * 1.9), xytext=(1e8, _low * 1.12), arrowprops=dict(arrowstyle='-|>', color=COLORS[1], lw=.9, mutation_scale=7))
_ax.annotate('stopped', (1e8, _low), xytext=(-6, 0), textcoords='offset points', ha='right', va='center', fontsize=7, color=COLORS[1])
axes[0].set_ylabel('Time per site (µs)')
for a in axes: a.xaxis.set_minor_formatter(NullFormatter())
axes[0].yaxis.set_major_locator(FixedLocator([10,20,50,100,200,500,1000]));axes[0].yaxis.set_major_formatter(lambda v,_:f'{v:g}');axes[0].yaxis.set_minor_locator(NullLocator())
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.55,1.0),handlelength=3.2)
fig.subplots_adjust(left=.10,right=.985,bottom=.19,top=.80,wspace=.10)
fig.savefig(PAPER/'clouds-121.pdf',metadata={'CreationDate':None,'ModDate':None});plt.close(fig)
text += r'''
\fig{\includegraphics[width=\linewidth]{clouds-121.pdf}}{Solve time divided by the number of sites per cloud, at 192 allocated threads. Markers are medians; bars, where visible, give the seed range. A flat curve is linear scaling. In 4D, the triangle with an upward arrow, labeled ``stopped'', is a lower bound for the integer-input solve at $10^8$ sites. A single seed at the largest sizes provides no estimate of timing variability.}{fig:clouds}
'''
count=sum(len(seeds) for (d,m,n),seeds in cloud.items() if d>=2)
ADJECTIVES = ('equal-mass', 'integer-input', 'real-mass')
missing_cloud = [f'{d}D {label}' for d in (2, 3, 4) for mass, label in zip(MASSES, ADJECTIVES)
                 if (d, mass, 100000000) not in medians]
assert missing_cloud == ['4D integer-input']
stopped_cloud = STOPPED['cloud-100000000-4-integer-1-192']
missing_cloud_text = (f'The 4D integer-input solve at 100 million sites was stopped after more than {hours(stopped_cloud)} hours without returning; '
                      f'at 30 million sites it took {fmt(medians[4, "integer", 30000000])}\\,s.')
slowest = max((t, d, mass) for (d, mass, n), t in medians.items() if n == 100000000 and d >= 2)
slowest_text = (f'The longest completed solve is the {slowest[1]}D {ADJECTIVES[MASSES.index(slowest[2])]} '
                f'case, {slowest[0] / 3600:.2f} hours.')
rows=[]
for n in (1000000,10000000,100000000):
    for mass,label in zip(MASSES,LABELS):
        rows.append([integer(n),label]+[fmt(medians[d,mass,n]) if (d,mass,n) in medians else bound(STOPPED[f'cloud-{n}-{d}-{mass}-1-192']) for d in (2,3,4)])
text += table(r' & & \multicolumn{3}{c}{Median time (s)}\\\cmidrule(lr){3-5}' + '\n' + r'Sites per cloud & Masses & 2D & 3D & 4D\\',grouped(rows,5),
    r'Median solve times at selected sizes. Integer inputs use automatic flow selection, which can change arithmetic regime with total mass.' + ' The entry marked $>$ is a solve that was stopped after that time.', 'tab:dimensions','rlrrr')

text += rf'''
Table~\ref{{tab:dimensions}} lists medians at three sizes. The {count} independent-cloud solves in dimensions 2--4 reported \texttt{{optimal}}. At 100 million sites, real masses took 63.2 minutes in 2D, 139.2 minutes in 3D and 13.41 hours in 4D. {slowest_text} {missing_cloud_text} Status \texttt{{optimal}} means that the final pricing pass found no arc below its threshold (Section~\ref{{sec:simplex}}); the plans of these large solves were not kept for an independent check.

\subsection{{What changes when the dimension rises}}\label{{sec:dimension}}
At one million sites, real-mass medians are 23.90, 12.33 and 47.23\,s in 2D, 3D and 4D. The 4D/3D ratio is 3.83, although each distance has only one additional coordinate. Integer inputs show a ratio of 4.17; equal masses show 1.73. Conversely, the 3D runs are faster than the 2D runs on the equal-mass and real-mass families at that size: on these instances elapsed time is not monotone in the dimension. These are medians of two seeds, and the instances differ between dimensions. The internal counters below separate initialization from subsequent work without isolating the cost of each geometric operation.

Several mechanisms may contribute to the cost of additional coordinates beyond the extra arithmetic. Each evaluated squared distance and box bound uses $d$ coordinates. A bounding box can contain much empty space, so its distance lower bound may be weak even when all stored targets are far from the source. When more blocks survive screening, a pricing pass approaches an $O(dnm)$ full search. The hierarchy also depends on grouping sites that remain close in the full cost geometry, while its staggered cells use only the first $\min(d,3)$ coordinates. Coordinates beyond the third affect every transport cost but do not refine that cell partition. These are mechanisms visible in the implementation; the journal records pivots and initialization time, but no block-visit counts with which to measure pruning efficiency directly.

\textbf{{Initialization and final pivots.}}
For real masses at one million sites, the median initialization time increases from 8.49\,s in 3D to 31.81\,s in 4D, and final pivots increase from 129\,440 to 684\,852. In 4D the initialization accounts for about two thirds of the 47.23\,s total. At 100 million sites in 4D, initialization takes 10\,173\,s of the 48\,265\,s solve, while the final simplex makes 157.5 million pivots. Thus the growth is not confined to computing longer distances: both preparing the support and correcting it become substantial. The single largest run has no repeated timing. Fewer pivots also do not guarantee a shorter solve: the million-site 2D real-mass runs make fewer final pivots than 3D but take longer overall.

\textbf{{Beyond the measured dimensions.}}
The Hilbert key allocates $\min(21,\lfloor63/d\rfloor)$ bits per coordinate: 15 in 4D, 7 in 8D and only one in 32D. At $d\ge64$, all keys coincide and ties retain input-index order. This removes spatial ordering from the coarse groups and target blocks, although the final cost still uses every coordinate. A C++ instantiation can exceed the Python wheel's default limit of eight dimensions; compilation support is not evidence of efficient high-dimensional transport. The automatic policy selects decomposition from 2\,000 active sites on the larger side in dimensions at least three. Comparing it with a forced direct simplex on the same inputs is therefore a useful high-dimensional control. No timing above 4D is reported here.

For Cartesian grids the separable pricing transform instead costs $O(dL)$ on equal shapes with $L$ cells. Holding $q$ sites per axis gives $L=q^d$: linear cost in the number of cells does not remove exponential growth with dimension. Similarly, storing the coordinates of two point clouds requires $O((n+m)d)$ values even when the returned support has only $O(n+m)$ arcs.

\subsection{{Empirical size exponents and changes of regime}}
A log--log slope describes this finite benchmark range, rather than a complexity guarantee. We fit $\log t=\alpha\log n+\beta$ to the median at each size, with equal weight per size. Table~\ref{{tab:exponents}} compares the common interval from $10^5$ through $10^7$ sites with the interval from $10^5$ through each series' largest measured size.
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
rows=[r if r[:2]!=[4,'Integer inputs'] else r[:3]+[r[3]+r'\rlap{$^\dagger$}']+r[4:] for r in rows]
text += table(r' & & \multicolumn{2}{c}{Exponent $\alpha$}\\\cmidrule(lr){3-4}' + '\n' + r'$d$ & Masses & to $10^7$ & full range\\',grouped(rows,4),
    r'Least-squares slopes of log time against log size. Different end points, changing seeds and automatic policies limit comparisons between the full-range fits. The full range ends at $10^8$ sites. $^\dagger$This series ends at $3\times10^7$: its solve at $10^8$ was stopped after more than ' + f'{hours(stopped_cloud)}' + r' hours, so its exponent is not comparable with the others.', 'tab:exponents','rlrr')
text += rf'''
A single exponent hides irregular growth. Between consecutive sizes from $10^5$ sites, the local slopes of these nine series range from {min(every):.2f} to {max(every):.2f}, and each fit mixes medians of three, two and one seeds.
'''
steepen = (f'Of the {len(ends)} equal-mass and real-mass series, {steeper} are steeper on their last step, from 30 to 100 million sites, '
           f'than on the step before; the local slopes of that last step range from {min(l for _,l,_ in ends):.2f} to {max(l for _,l,_ in ends):.2f}. '
           'The perturbation threshold therefore cannot explain every change of slope.')
text += r'''
The integer-input curves have an explicit policy boundary. At 100 million sites the completed 2D and 3D integer totals are 549\,957\,899 and 550\,022\,583, above the 536\,870\,911-unit perturbation limit (Section~\ref{sec:integer}); automatic mode uses real flows. From 30 to 100 million sites, their times increase by factors 37.4 and 31.5 while size increases by 3.33. This is not a controlled ablation of perturbation, since both size and policy change. @STEEPEN@ The counters establish growth in pivot counts, but do not separate the time per pivot, pricing work, memory traffic and other hardware effects.

'''.replace('@STEEPEN@', steepen)
text += r'''
\subsection{Shared sites and thread scaling}\label{sec:exactcomparison}
A separate series uses identical source and target sites in $[0,100]^2$, drawn with seed zero, and two separately normalized random mass vectors. Bonneel's network simplex~\cite{bonneel} and \lib{} receive the same generated arrays. Bonneel uses arc mixing with plan validation disabled and times \texttt{run()} after dense costs and graph setup. For \lib{} the timer covers the complete \texttt{solve()}. Each entry is one call on the same EPYC node model (Table~\ref{tab:shared}).
'''
rows=[]
for n in sorted({n for kind,n,t in other if kind=='reference'}):
    refs=[other['reference',n,t] for t in (1,16)]
    if not all(r['status']=='ok' for r in refs):continue
    rows.append([integer(n)]+[fmt(other[kind,n,t]['seconds']) for t in (1,16) for kind in ('same','reference')])
shared_table = table(r' & \multicolumn{2}{c}{1 thread (s)} & \multicolumn{2}{c}{16 threads (s)}\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}' + '\n' + r'Sites & \lib{} & Bonneel & \lib{} & Bonneel\\',rows,
    r'Shared sites: \lib{} and Bonneel\textquoteright s network simplex on the six instances where both returned an optimal plan.', 'tab:shared', 'rrrrr', 'htbp')
text += '@SHARED@'
text += r'''
The six matched reported costs agree within $1.18\times10^{-12}$ in absolute units. At 2\,000, 10\,000, 50\,000 and 100\,000 sites, the reference reported \texttt{INFEASIBLE} at both thread counts. Those attempts are excluded from the optimal-return comparison. Exact unit totals admit the feasible coupling $P_{ij}=a_ib_j$, but independent binary64 normalization can leave unequal totals. The reference tests residual artificial flow against zero, while \lib{} can rescale the target marginal. The logs do not establish the cause of the reference statuses.
'''
rows=[]
ratios={}
for n in sorted({n for kind,n,t in other if kind=='same' and n>=100000}):
    a=other.get(('same',n,1));b=other.get(('same',n,16))
    if a and b: ratios[n]=a['seconds']/b['seconds']
    if a is None:
        assert n == 100000000 and b
        low = STOPPED['same-100000000-2-random-0-1']
        rows.append([integer(n), bound(low), fmt(b['seconds']), r'$>$' + f"{int(low / b['seconds'] * 10) / 10:.1f}" + r'\phantom{0}'])
        continue
    rows.append([integer(n),fmt(a['seconds']),fmt(b['seconds']),f"{ratios[n]:.2f}"])
assert min(ratios)==100000 and other.get(('same',100000000,1)) is None
rest=[v for n,v in ratios.items() if n>100000]
threads_table = table(r' & \multicolumn{2}{c}{Time (s)} & \\\cmidrule(lr){2-3}' + '\n' + r'Sites & 1 thread & 16 threads & Ratio\\',rows,
    r'Shared sites, one thread against 16, on the same instance at every measured size from 100\,000. The one-thread solve at 100 million sites was stopped after ' + f'{hours(low)}' + r' hours.', 'tab:threads', 'rrrr')
# One float for both shared-site tables, so a barrier never strands the second one.
text = text.replace('@SHARED@', shared_table.replace('\\end{table}\n', '\\bigskip\n' + threads_table.split('\n', 1)[1], 1).rsplit('\\end{table}\n', 1)[0] + '\\end{table}\n')
text += rf'''
At 100\,000 sites the observed ratio is {ratios[100000]:.2f}. At every larger size where both solves returned it lies between {min(rest):.2f} and {max(rest):.2f}: the first value is isolated. At 100 million sites the one-thread solve was stopped after more than {hours(low)} hours, so the ratio there exceeds {int(low / other['same', 100000000, 16]['seconds'] * 10) / 10:.1f} (Table~\ref{{tab:threads}}). '''
text += r'''These single observations do not establish parallel efficiency across geometries. In particular, the 192-thread independent-cloud campaign cannot be divided by the shared-site times to infer a thread speedup: coordinates, geometry and mass realizations differ.
'''
(PAPER/'performance-121.tex').write_text(text)
print(f'Validated {len(CPU)} grid calls, {len(RAW)} point-cloud records; regenerated performance-121.tex and two figures.')
