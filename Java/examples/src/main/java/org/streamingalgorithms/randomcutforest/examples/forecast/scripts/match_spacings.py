"""Puts CastStream runs of one Lorenz stream at different observation spacings side by side.

Usage: python3 match_spacings.py <out.csv> <k>=<run directory> [<k>=<run directory> ...]

k is the run's cast.lorenzEvery: the run observes every k steps of 0.01. Each run's errors at its
tabulated leads (RMSE, L2 and within, experiment "error") are matched by the elapsed time of the lead,
lead x k x 0.01, and by forecaster, with the shingle dropped from the name ("AR(16) [x S=16]" and
"AR(4) [x S=4]" are both "AR" on input x). One row per noise level, target, input, forecaster, metric
and elapsed time; per spacing, the mean and standard deviation over the run's seeds and draws, and
their number. A cell is empty when that spacing has no such row.
"""
import csv
import math
import re
import sys
from collections import defaultdict

CONFIG = re.compile(r' \[(?P<input>[a-z]+) S=\d+\]$')
TABLE = re.compile(r'^(?P<stream>[^,]+), noise (?P<level>\S+) target (?P<target>\S+)$')
METRIC = re.compile(r'^(?P<metric>RMSE|L2|within) h=(?P<lead>\d+)$')
DT = 0.01


def read(k, directory):
    values = defaultdict(list)
    with open(directory + '/results.csv', newline='') as f:
        for r in csv.DictReader(f):
            if r['experiment'] != 'error':
                continue
            table, metric, config = TABLE.match(r['table']), METRIC.match(r['metric']), CONFIG.search(r['forecaster'])
            if not (table and metric and config):
                continue
            name = re.sub(r'^AR\(\d+\)', 'AR', CONFIG.sub('', r['forecaster']))
            elapsed = round(int(metric.group('lead')) * k * DT, 6)
            key = (table.group('level'), table.group('target'), config.group('input'), name, metric.group('metric'),
                   elapsed)
            values[key].append(float(r['value']))
    if not values:
        sys.exit(directory + '/results.csv has no errors at tabulated leads')
    return values


def stat(v):
    if not v:
        return ['', '', '']
    n = len(v)
    mean = sum(v) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in v) / (n - 1)) if n > 1 else float('nan')
    return ['%.6g' % mean, '%.6g' % sd, str(n)]


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    runs = []
    for arg in sys.argv[2:]:
        k, _, directory = arg.partition('=')
        if not k.isdigit() or int(k) < 1 or not directory:
            sys.exit('expected <k>=<run directory>, not ' + arg)
        runs.append((int(k), read(int(k), directory)))
    keys = sorted({key for _, values in runs for key in values})
    with open(sys.argv[1], 'w', newline='') as f:
        out = csv.writer(f)
        header = ['noise', 'target', 'input', 'forecaster', 'metric', 'elapsed']
        for k, _ in runs:
            dt = '%.2f' % (k * DT)
            header += ['dt %s mean' % dt, 'dt %s sd' % dt, 'dt %s runs' % dt]
        out.writerow(header)
        for key in keys:
            row = list(key[:5]) + ['%.2f' % key[5]]
            for _, values in runs:
                row += stat(values.get(key))
            out.writerow(row)


main()
