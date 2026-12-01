"""The paper's forecasting tables, from the CastStream runs of run_writeup.sh, as LaTeX rows.

Usage: python3 tables.py <directory of the runs> [--skip-marks] > tables.tex

--skip-marks omits tab:marks and does not read the marks run directories.

One block per table, under the manuscript's label, with the rows and columns of the manuscript's
table: mean over the seeds, and \\sd{standard deviation} where the manuscript shows one. In
tab:tomorrow and tab:corrector the best of each column is bold, and so is every value whose
interval of two standard errors (the standard deviation over the seeds over the root of their
number) overlaps the best one's. The forest's readings come from the forest without the
transformation unless the table says otherwise. Exits non-zero if a run or a number is missing.

  tab:tomorrow            corrector_periodic, corrector_monthly, corrector_taxi
  tab:readings            readings_rule, readings_sine, readings_shift, readings_taxi; the call
                          times from readings_timing_* (one thread)
  tab:onevalue            single_periodic, single_monthly
  tab:scrambleperiodic,
  tab:scramblemonthly,
  tab:scrambletaxi        steady_periodic, steady_monthly, steady_taxi
  tab:laplace, tab:gauss  corrector_periodic, corrector_monthly, corrector_taxi
  tab:marks               marks_periodic, marks_budget_periodic
  tab:corrector,
  tab:passthrough         corrector_periodic, corrector_monthly, corrector_taxi
  tab:correctorweights    corrector_periodic, corrector_taxi
  tab:lorenz63, tab:lorenz96
                          l63, l96_5, l96_6.9, l96_10 (the errors at the tabulated leads)
"""
import argparse
import math
import sys

from castlib import run

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('directory')
parser.add_argument('--skip-marks', action='store_true', help='omit the marks table and its input runs')
args = parser.parse_args()
ROOT = args.directory
STREAMS = ('periodic', 'monthly', 'taxi')
CLASSICAL = ['seasonal naive', 'Holt-Winters', 'airline SARIMA', 'Prophet form', 'AR({S})']
KAF = ['Streaming Inference KAF', 'Sketch-Recompute KAF', 'Naive-Recompute KAF']
SHINGLE = {'periodic': 24, 'monthly': 24, 'taxi': 48}


def fmt(stream, v, sd=None, digits=None):
    d = digits if digits is not None else (0 if stream == 'taxi' else 3)
    s = ('%.' + str(d) + 'f') % v
    if sd is not None and not math.isnan(sd):
        t = ('%.' + str(d) + 'f') % sd
        s += '\\sd{%s}' % (t[1:] if t.startswith('0.') else t)
    return s.replace('-', '$-$') if v < 0 else s


def block(label, header, lines):
    print('%% ---- %s' % label)
    print('% ' + header)
    for line in lines:
        print(line)
    print()


def classical(stream):
    return [n.format(S=SHINGLE[stream]) for n in CLASSICAL] + KAF


def bold_best(cells):
    """cells: (mean, sd, n, text); bold the least mean and every overlap of two standard errors."""
    best = min(cells, key=lambda c: c[0])
    bse = best[1] / math.sqrt(best[2]) if best[2] > 1 else 0
    out = []
    for m, sd, n, text in cells:
        se = sd / math.sqrt(n) if n > 1 else 0
        out.append('\\textbf{%s}' % text if m - 2 * se <= best[0] + 2 * bse else text)
    return out


def tomorrow():
    runs = {s: run(ROOT, 'corrector_' + s) for s in STREAMS}
    names = classical('periodic')
    forest = ['IMC', 'GM', 'Corrector', 'Laplace, local', 'GMD1', 'IMC + Laplace, local']
    rows = [(n, n) for n in names] + [(n, n) for n in forest]
    columns = []
    for s in STREAMS:
        r = runs[s]
        H = horizon(r)
        for level, h in (('0', 1), ('0', H), (r.changed(), H)):
            col = []
            for label, name in rows:
                name = name.replace('AR(24)', 'AR(%d)' % SHINGLE[s])
                m, sd, n = r.stat('error', level, 'value', name, 'RMSE h=%d' % h)
                col.append((m, sd, n, fmt(s, m)))
            columns.append(bold_best(col))
    lines = []
    for i, (label, _) in enumerate(rows):
        lines.append('%s & %s\\\\' % (label, ' & '.join(c[i] for c in columns)))
    block('tab:tomorrow', 'per stream: clean h=1, clean h=H, spiked h=H; RMSE', lines)


def horizon(r):
    return max(int(m.split('=')[1]) for (e, l, t, n, m) in r.values if e == 'error' and m.startswith('RMSE h='))


def readings():
    lines = []
    for s in ('rule', 'sine', 'shift', 'taxi'):
        r = run(ROOT, 'readings_' + s)
        timed = run(ROOT, 'readings_timing_' + s)
        H = horizon(r)
        lines.append('\\multicolumn{8}{@{}l}{\\emph{%s}; $H=%d$}\\\\' % (s, H))
        digits = 0 if s == 'taxi' else 3
        for name, label in (('RCFCaster', 'RCFCaster'), ('IMC', 'EnergyCast IMC'), ('GM', 'EnergyCast GM, direct'),
                            ('GM, iterated', 'EnergyCast GM, iterated'), ('Corrector', 'EnergyCast Corrector')):
            cells = []
            for metric, exp in (('RMSE, all leads', 'error'), ('RMSE h=1', 'error'), ('RMSE h=%d' % H, 'error'),
                                ('MAE, all leads', 'error'), ('coverage, all leads', 'interval'),
                                ('width, all leads', 'interval')):
                m, sd, n = r.stat(exp, '0', 'value', name, metric)
                cells.append(fmt(s, m, sd, 3 if metric.startswith('coverage') else digits))
            us = 1000 * timed.mean('cost', '0', '', name, 'forecast ms')
            cells.append('%.0f' % us)
            lines.append('%s & %s\\\\' % (label, ' & '.join(cells)))
        step = 1000 * timed.mean('cost', '0', '', 'forest', 'forecast ms')
        rebuild = timed.mean('rebuild', '0', '', 'forest', 'sums rebuilt ms')
        lines.append('%% step (process) %.0f us; sums rebuilt from scratch %.2f ms' % (step, rebuild))
    block('tab:readings', 'RMSE, h=1, h=H, MAE, coverage, width, call us', lines)


def onevalue():
    runs = {s: run(ROOT, 'single_' + s) for s in ('periodic', 'monthly')}
    lines = []
    names = classical('periodic')
    groups = [('', names)]
    for suffix, title in ((' [normalize]', 'forest, normalizing transformation (RCFCaster\'s default)'),
                          (' [none]', 'forest, no transformation')):
        groups.append((title, [n + suffix for n in ('RCFCaster', 'IMC', 'GM', 'Corrector', 'Laplace, local', 'GMD1')]))
    for title, group in groups:
        if title:
            lines.append('\\multicolumn{8}{@{}l}{\\emph{%s}}\\\\' % title)
        for name in group:
            cells = []
            for s in ('periodic', 'monthly'):
                r = runs[s]
                single = r.changed()
                n = name.replace('AR(24)', 'AR(%d)' % SHINGLE[s])
                cells.append(fmt(s, *r.stat('error', '0', 'value', n, 'RMSE, all leads')[:2]))
                cells.append(fmt(s, *r.stat('influence', single, 'value', n, 'after, spiked')[:2]))
                if s == 'periodic':
                    cells.append(fmt(s, *r.stat('influence', single, 'value', n, 'influence 1')[:2]))
                cells.append(fmt(s, *r.stat('influence', single, 'value', n, 'max')[:2]))
            lines.append('%s & %s\\\\' % (name.replace(' [normalize]', '').replace(' [none]', ''), ' & '.join(cells)))
    block('tab:onevalue', 'periodic: RMSE, after spike, influence, max; monthly: RMSE, after spike, max', lines)


def scramble(s):
    r = run(ROOT, 'steady_' + s)
    changed = r.changed()
    H = horizon(r)
    lines = []
    groups = [('', classical(s))]
    for suffix, title in ((' [normalize]', 'forest, normalizing transformation (RCFCaster\'s default)'),
                          (' [none]', 'forest, no transformation')):
        groups.append((title, [n + suffix for n in ('RCFCaster', 'IMC', 'GM', 'Corrector', 'Laplace, local', 'GMD1')]))
    for title, group in groups:
        if title:
            lines.append('\\multicolumn{7}{@{}l}{\\emph{%s}}\\\\' % title)
        for name in group:
            cells = [fmt(s, *r.stat('error', '0', 'value', name, 'RMSE, all leads')[:2]),
                     fmt(s, *r.stat('error', changed, 'value', name, 'RMSE, all leads')[:2]),
                     fmt(s, *r.stat('excess', changed, 'value', name, 'excess 1st')[:2]),
                     fmt(s, *r.stat('excess', changed, 'value', name, 'excess later')[:2]),
                     fmt(s, *r.stat('error', '0', 'value', name, 'within h=%d' % H)[:2], digits=2),
                     fmt(s, *r.stat('error', changed, 'value', name, 'within h=%d' % H)[:2], digits=2)]
            lines.append('%s & %s\\\\' % (name.replace(' [normalize]', '').replace(' [none]', ''), ' & '.join(cells)))
    block('tab:scramble' + s, 'RMSE clean, spiked; excess first season, later; within h=H clean, spiked', lines)


def readings_of(label, names):
    runs = {s: run(ROOT, 'corrector_' + s) for s in STREAMS}
    lines = []
    for title, which, metric, within in (('changed stream, $h=1$', 'changed', 'RMSE h=1', 'within h=1'),
                                          ('changed stream, $h=H$', 'changed', 'RMSE h=H', 'within h=H'),
                                          ('clean stream, over horizons $1$ to $H$', '0', 'RMSE, all leads',
                                           'within, all leads')):
        lines.append('\\multicolumn{9}{@{}l}{\\emph{%s}}\\\\' % title)
        for name, columns in names:
            cells = []
            for s in STREAMS:
                r = runs[s]
                H = horizon(r)
                level = r.changed() if which == 'changed' else '0'
                cells.append(fmt(s, *r.stat('error', level, 'value', name, metric.replace('h=H', 'h=%d' % H))[:2]))
                cells.append(fmt(s, *r.stat('error', level, 'value', name, within.replace('h=H', 'h=%d' % H))[:2],
                                 digits=2))
            lines.append('%s & %s\\\\' % (columns, ' & '.join(cells)))
    block(label, 'per stream: RMSE, within', lines)


def marks():
    r = run(ROOT, 'marks_periodic')
    b = run(ROOT, 'marks_budget_periodic')
    levels = ['0', 'marks:200:+40', 'marks:50:+40', 'marks:20:+40']
    lines = []
    for name, label in (('IMC', 'IMC, repaired query'), ('GM', 'GM'), ('Corrector', 'Corrector (IMC + GM)'),
                        ('Laplace, local', 'Laplace, local (the limit of GMD2)'), ('GMD2', 'GMD2'), ('GMD1', 'GMD1'),
                        ('IMC + Laplace, local', 'IMC + Laplace, local'), ('IMC + GMD1', 'IMC + GMD1')):
        cells = [fmt('periodic', *r.stat('error', level, 'value', name, 'RMSE, all leads')[:2]) for level in levels]
        if name in ('GMD2', 'GMD1'):
            cells.append(fmt('periodic', *b.stat('error', 'marks:50:+40', 'value', name, 'RMSE, all leads')[:2]))
        else:
            cells.append('--')
        lines.append('%s & %s\\\\' % (label, ' & '.join(cells)))
    block('tab:marks', 'clean, marks 1/200, 1/50, 1/20; with a budget 1/50; RMSE over all leads', lines)


ANCHORS = ['seasonal naive', 'Holt-Winters', 'airline SARIMA', 'Prophet form', 'AR', 'Streaming Inference KAF',
           'Sketch-Recompute KAF', 'Naive-Recompute KAF', 'IMC']
CORRECTIONS = [('GM', 'GML2'), ('neighbours', 'neighbours'), ('Laplace, local', 'Laplace, local')]


def anchor_rows(a, s):
    """(label, row name) of one anchor's block, as tab:corrector lists them."""
    if a == 'IMC':
        rows = [('alone', 'IMC [observed]'), ('repaired', 'IMC')]
        rows += [('repaired + ' + label, 'IMC + ' + name) for name, label in CORRECTIONS]
        return rows
    name = 'AR(%d)' % SHINGLE[s] if a == 'AR' else a
    rows = [('alone', name), ('repaired', name + ' [repaired]')]
    rows += [('repaired + ' + label, name + ' [repaired] + ' + c) for c, label in CORRECTIONS]
    return rows


FOREST_ROWS = [('EnergyCast GML2', 'GM'), ('GML2 without the score energy', 'GM, no score energy'),
               ('GML2 from the unrepaired query', 'GM [observed]'), ('EnergyCast neighbours', 'neighbours'),
               ('EnergyCast Laplace, local', 'Laplace, local')]


def corrector():
    runs = {s: run(ROOT, 'corrector_' + s) for s in STREAMS}
    # every cell of a column, for the bold
    table = []
    for a in ANCHORS:
        table.append(('\\multicolumn{7}{@{}l}{\\emph{%s}}\\\\' % a, None))
        for i, (label, _) in enumerate(anchor_rows(a, 'periodic')):
            table.append(('\\quad ' + label, [(s, anchor_rows(a, s)[i][1]) for s in STREAMS]))
    for label, name in FOREST_ROWS:
        table.append((label, [(s, name) for s in STREAMS]))
    columns = []
    for j, s in enumerate(STREAMS):
        r = runs[s]
        for level in ('0', r.changed()):
            col = []
            for label, cells in table:
                if cells is None:
                    continue
                m, sd, n = r.stat('error', level, 'value', cells[j][1], 'RMSE, all leads')
                col.append((m, sd, n, fmt(s, m)))
            columns.append(bold_best(col))
    lines, i = [], 0
    for label, cells in table:
        if cells is None:
            lines.append(label)
            continue
        lines.append('%s & %s\\\\' % (label, ' & '.join(c[i] for c in columns)))
        i += 1
    block('tab:corrector', 'per stream: clean, spiked; RMSE over all leads', lines)


def passthrough():
    runs = {s: run(ROOT, 'corrector_' + s) for s in STREAMS}

    def change(s, name):
        r = runs[s]
        return r.mean('error', r.changed(), 'value', name, 'bias, all leads') - r.mean('error', '0', 'value', name,
                                                                                         'bias, all leads')

    base = {s: change(s, 'seasonal naive') for s in STREAMS}
    lines = ['input bias & %s\\\\' % ' & '.join('$%+.3g$' % base[s] for s in STREAMS)]
    for a in ANCHORS:
        lines.append('\\multicolumn{4}{@{}l}{\\emph{%s}}\\\\' % a)
        for i, (label, _) in enumerate(anchor_rows(a, 'periodic')):
            cells = ['%.0f' % (100 * change(s, anchor_rows(a, s)[i][1]) / base[s]) for s in STREAMS]
            lines.append('\\quad %s & %s\\\\' % (label, ' & '.join(cells).replace('-', '$-$')))
    for label, name in FOREST_ROWS:
        cells = ['%.0f' % (100 * change(s, name) / base[s]) for s in STREAMS]
        lines.append('%s & %s\\\\' % (label, ' & '.join(cells).replace('-', '$-$')))
    block('tab:passthrough', 'percent of the input bias', lines)


def weights():
    lines = []
    runs = {s: run(ROOT, 'corrector_' + s) for s in ('periodic', 'taxi')}
    for a in ANCHORS:
        cells = []
        for s in ('periodic', 'taxi'):
            r = runs[s]
            H = horizon(r)
            for c in ('GM', 'Laplace, local'):
                if a == 'IMC':
                    name = 'IMC + ' + c
                else:
                    name = ('AR(%d)' % SHINGLE[s] if a == 'AR' else a) + ' [repaired] + ' + c
                for h in (1, H):
                    cells.append('%.2f' % r.mean('weight', r.changed(), '', name, 'anchor weight h=%d' % h))
        lines.append('%s & %s\\\\' % ('linear AR' if a == 'AR' else a, ' & '.join(cells)))
    block('tab:correctorweights', 'periodic: + GML2 h=1, H, + Laplace local h=1, H; taxi: the same', lines)


def lorenz():
    groups = (('l63', 'xyz', 'xyz'), ('l63', 'x', 'x'), ('l63', 'xyz', 'x'),
              ('l96_5', 'slow', 'slow'), ('l96_6.9', 'slow', 'slow'), ('l96_10', 'slow', 'slow'))
    for tag, input_name, target in groups:
        r = run(ROOT, tag, input_name)
        leads = sorted({int(m.split('=')[1]) for (e, l, t, n, m) in r.values if e == 'error' and m.startswith('L2 h=')})
        lines = []
        for level in r.levels:
            lines.append('\\multicolumn{%d}{@{}l}{\\emph{noise %s}}\\\\' % (len(leads) + 2, level))
            for name in r.names('error', level, target, 'L2, all leads'):
                cells = [fmt('l', *r.stat('error', level, target, name, 'L2 h=%d' % h)[:2]) for h in leads]
                cells.append(fmt('l', *r.stat('error', level, target, name, 'L2, all leads')[:2]))
                lines.append('%s & %s\\\\' % (name, ' & '.join(cells)))
            for h in leads:
                for name in r.names('error', level, target, 'L2 h=%d' % h):
                    if ', lag %d' % h in name:
                        lines.append('%s & %s\\\\' % (name, fmt('l', *r.stat('error', level, target, name,
                                                                              'L2 h=%d' % h)[:2])))
        block('%s, input %s, target %s' % (tag, input_name, target), 'L2 at leads %s, and over all leads' % leads,
              lines)


tomorrow()
readings()
onevalue()
for s in STREAMS:
    scramble(s)
readings_of('tab:laplace', [('GM', 'GML2 & box & global'), ('Laplace', 'Laplace & point, $\\ell_1$ & global'),
                            ('Laplace, local', 'Laplace, local & point, $\\ell_1$ & local'),
                            ('Laplace, local, tree list', 'Laplace, local & tree leaves, $\\ell_1$ & local')])
readings_of('tab:gauss', [('Gauss', 'Gauss & point, $\\ell_2^2$ & global'),
                          ('Gauss, local', 'Gauss, local & point, $\\ell_2^2$ & local'),
                          ('neighbours', 'neighbours & tree leaves, $\\ell_2^2$ & local'),
                          ('analog', 'analog & every copy, $\\ell_2^2$ & $1/4$'),
                          ('analog, tau 0.05', 'analog & every copy, $\\ell_2^2$ & $1/20$'),
                          ('analog, tau 1', 'analog & every copy, $\\ell_2^2$ & $1$')])
if args.skip_marks:
    print('% tab:marks omitted because --skip-marks was requested.\n')
else:
    marks()
corrector()
passthrough()
weights()
lorenz()
