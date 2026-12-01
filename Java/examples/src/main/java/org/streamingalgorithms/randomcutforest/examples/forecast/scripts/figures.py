"""The paper's forecasting figures, from the CastStream runs of run_writeup.sh.

Usage: python3 figures.py <directory of the runs> [<directory for the pictures>]

Writes, under the manuscript's names:
  cast_traj_periodic.png, cast_traj_monthly.png, cast_traj_taxi.png      (fig:trajectory)
      from steady_periodic, steady_monthly, steady_taxi (cast.paths)
  cast_traj_taxi_noise_b1000.png, _clean.png, _b3000.png                 (fig:noise)
      from noise_taxi (cast.paths)
  cast_collapse_laplace_periodic.png, cast_collapse_laplace_taxi.png     (fig:collapse)
  cast_collapse_gm_periodic.png, cast_collapse_gm_taxi.png               (fig:collapsegm)
      from corrector_periodic, corrector_taxi
and exits non-zero if a run or a number a figure needs is missing.

Trajectory: each forecaster's path through (RMSE at h, share within 10% of the clean actual at h)
as h runs from 1 to H, mean over the seeds; open circle at h = 1, cross at H/2, filled circle at
H with the name. The shaded corner is better than seasonal naive on both measures, its values
taken as their mean over the horizon in that run. Grey: classical; red: KAF; blue: the forest's
readings without the transformation; green: the local Laplace reading and GMD1.

Collapse: every anchor on the repaired input, alone (open circle) and corrected by the reading
(filled square), at h = 1 and h = H, on the clean stream (top) and the changed one (bottom); the
reading alone is the large open square; the shaded corner beats seasonal naive (the forecaster
alone, on the stream as observed) at that h on both axes. Naive-Recompute KAF is left out.
"""
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from castlib import run

ROOT = sys.argv[1] if len(sys.argv) > 1 else sys.exit(__doc__)
OUT = sys.argv[2] if len(sys.argv) > 2 else ROOT
os.makedirs(OUT, exist_ok=True)

GREY, RED, BLUE, GREEN = '#6f6f6f', '#c0392b', '#1f5fa8', '#1b7a4b'
CLASSICAL = ['seasonal naive', 'Prophet form', 'AR({S})']
KAF = ['Streaming Inference KAF', 'Sketch-Recompute KAF']
FOREST = ['RCFCaster', 'IMC', 'GM', 'Corrector']
PROPOSED = ['Laplace, local', 'GMD1']
STYLES = ['-', '--', '-.', ':']


def family(name):
    if name in KAF or 'KAF' in name:
        return RED
    base = name.replace(' [none]', '')
    if base in PROPOSED:
        return GREEN
    if base in FOREST or base.startswith('IMC'):
        return BLUE
    return GREY


def shown(r, level, shingle):
    names = [n.format(S=shingle) for n in CLASSICAL] + KAF
    suffix = ' [none]' if r.has('path', level, 'value', 'IMC [none]', 'RMSE h=1') else ''
    names += [n + suffix for n in FOREST + PROPOSED]
    return names


def shingle_of(r):
    for n in r.names('error', '0', 'value', 'RMSE, all leads'):
        if n.startswith('AR('):
            return n[3:-1]
    sys.exit(r.directory + ': no AR row')


def horizon_of(r):
    hs = [int(m.split('=')[1]) for (e, l, t, n, m) in r.values if e == 'path' and m.startswith('RMSE h=')]
    if not hs:
        sys.exit(r.directory + ': no paths; run it with -Dcast.paths=true')
    return max(hs)


def path(r, level, name, H):
    x = [r.mean('path', level, 'value', name, 'RMSE h=%d' % h) for h in range(1, H + 1)]
    y = [r.mean('path', level, 'value', name, 'within h=%d' % h) for h in range(1, H + 1)]
    return x, y


def panel(ax, r, level, names, H, title, limits=None):
    sx, sy = path(r, level, 'seasonal naive', H)
    bx, by = sum(sx) / H, sum(sy) / H
    counts = {}
    for name in names:
        x, y = path(r, level, name, H)
        color = family(name)
        k = counts.get(color, 0)
        counts[color] = k + 1
        label = name.replace(' [none]', '')
        ax.plot(x, y, color=color, linestyle=STYLES[k % len(STYLES)], linewidth=1.3, label=label)
        ax.plot(x[0], y[0], 'o', mfc='white', mec=color, ms=6)
        ax.plot(x[H // 2 - 1], y[H // 2 - 1], 'x', color=color, ms=6)
        ax.plot(x[-1], y[-1], 'o', color=color, ms=5)
        ax.annotate(label, (x[-1], y[-1]), xytext=(4, 2), textcoords='offset points', fontsize=7)
    ax.set_xscale('log')
    if limits:
        ax.set_xlim(*limits[0])
        ax.set_ylim(*limits[1])
    lo_x, _ = ax.get_xlim()
    _, hi_y = ax.get_ylim()
    ax.fill_between([lo_x, bx], by, hi_y, color='#e8edf4', zorder=0)
    ax.axvline(bx, color='grey', linestyle='--', linewidth=0.8)
    ax.axhline(by, color='grey', linestyle='--', linewidth=0.8)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel('RMSE at h', fontsize=8)
    ax.tick_params(labelsize=7)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def save(fig, name):
    path_out = os.path.join(OUT, name)
    fig.savefig(path_out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    if not os.path.isfile(path_out):
        sys.exit('did not write ' + path_out)
    print('wrote', path_out)


def legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.08))


def trajectory(tag, out):
    r = run(ROOT, tag)
    H = horizon_of(r)
    names = shown(r, '0', shingle_of(r))
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2))
    panel(axes[0], r, '0', names, H, 'clean')
    panel(axes[1], r, r.changed(), names, H, 'changed')
    axes[0].set_ylabel('share within 10% of the clean actual', fontsize=8)
    legend(fig, axes[0])
    save(fig, out)


def noise():
    r = run(ROOT, 'noise_taxi')
    H = horizon_of(r)
    names = shown(r, '0', shingle_of(r))
    levels = {'clean': '0', 'b1000': 'laplace-scale:1000', 'b3000': 'laplace-scale:3000'}
    # one scale for the three panels
    xs, ys = [], []
    for level in levels.values():
        for name in names:
            x, y = path(r, level, name, H)
            xs += x
            ys += y
    limits = ((min(xs) * 0.9, max(xs) * 1.1), (min(ys) - 0.02, max(ys) + 0.02))
    for key, level in levels.items():
        wide = key == 'b1000'
        fig, ax = plt.subplots(figsize=(7.5, 3.4) if wide else (3.7, 3.0))
        title = 'clean' if key == 'clean' else 'Laplace noise, b = ' + key[1:]
        panel(ax, r, level, names, H, title, limits)
        ax.set_ylabel('share within 10% of the clean actual', fontsize=8)
        if wide:
            legend(fig, ax)
        save(fig, 'cast_traj_taxi_noise_%s.png' % key)


def collapse(tag, reading, prefix):
    r = run(ROOT, tag)
    changed = r.changed()
    H = max(int(m.split('=')[1]) for (e, l, t, n, m) in r.values if e == 'error' and m.startswith('RMSE h='))
    anchors = [n[:-len(' [repaired]')] for n in r.names('error', '0', 'value', 'RMSE h=1')
               if n.endswith(' [repaired]') and 'Naive-Recompute' not in n]
    reading_name = {'laplace': 'Laplace, local', 'gm': 'GM'}[reading]
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 6.2))
    for row, (level, run_name) in enumerate((('0', 'clean'), (changed, 'changed'))):
        for col, h in enumerate((1, H)):
            ax = axes[row][col]

            def point(name):
                return (r.mean('error', level, 'value', name, 'RMSE h=%d' % h),
                        r.mean('error', level, 'value', name, 'within h=%d' % h))

            for a in anchors:
                color = family(a)
                x0, y0 = point(a + ' [repaired]')
                x1, y1 = point(a + ' [repaired] + ' + reading_name)
                ax.plot([x0, x1], [y0, y1], color=color, linewidth=1)
                ax.plot(x0, y0, 'o', mfc='white', mec=color, ms=5)
                ax.plot(x1, y1, 's', color=color, ms=4)
                ax.annotate(a, (x0, y0), xytext=(4, -3), textcoords='offset points', fontsize=7)
            # IMC on the repaired query, and corrected by the same reading
            x0, y0 = point('IMC')
            x1, y1 = point('IMC + ' + reading_name)
            ax.plot([x0, x1], [y0, y1], color=BLUE, linewidth=1)
            ax.plot(x0, y0, 'o', mfc='white', mec=BLUE, ms=5)
            ax.plot(x1, y1, 's', color=BLUE, ms=4)
            ax.annotate('IMC', (x0, y0), xytext=(4, -3), textcoords='offset points', fontsize=7)
            xr, yr = point(reading_name)
            ax.plot(xr, yr, 's', mfc='none', mec='black', ms=10, mew=1.3)
            bx, by = point('seasonal naive')
            ax.set_xscale('log')
            lo_x, _ = ax.get_xlim()
            _, hi_y = ax.get_ylim()
            ax.fill_between([lo_x, bx], by, hi_y, color='#e8edf4', zorder=0)
            ax.axvline(bx, color='grey', linestyle='--', linewidth=0.8)
            ax.axhline(by, color='grey', linestyle='--', linewidth=0.8)
            ax.set_title('%s, h = %d' % (run_name, h), fontsize=9)
            ax.tick_params(labelsize=7)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            if col == 0:
                ax.set_ylabel('share within 10% of the clean actual', fontsize=8)
            if row == 1:
                ax.set_xlabel('RMSE at h', fontsize=8)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker='o', mfc='white', mec='black', linestyle='', label='anchor alone'),
               Line2D([], [], marker='s', color='black', linestyle='', label='+ ' + reading_name),
               Line2D([], [], marker='s', mfc='none', mec='black', ms=10, linestyle='', label=reading_name + ' alone'),
               Line2D([], [], color=GREY, label='classical anchor'), Line2D([], [], color=RED, label='KAF anchor'),
               Line2D([], [], color=BLUE, label='forest anchor')]
    fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.05))
    save(fig, '%s_%s.png' % (prefix, tag.split('_', 1)[1]))


trajectory('steady_periodic', 'cast_traj_periodic.png')
trajectory('steady_monthly', 'cast_traj_monthly.png')
trajectory('steady_taxi', 'cast_traj_taxi.png')
noise()
for tag in ('corrector_periodic', 'corrector_taxi'):
    collapse(tag, 'laplace', 'cast_collapse_laplace')
    collapse(tag, 'gm', 'cast_collapse_gm')
