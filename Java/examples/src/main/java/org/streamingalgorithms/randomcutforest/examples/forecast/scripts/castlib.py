"""Reads CastStream runs for figures.py and tables.py.

A run is a directory written by CastStream (cast.out/cast.tag) with results.csv: one row per
seed, draw, experiment, table, forecaster and metric. Its tables are named
"<stream>, noise <level> target <target>" (or "<stream>, noise <level>" for the cost, fallback,
weight and repair tables). Forecaster names end with " [<input> S=<shingle>]". Select the
input explicitly when two inputs predict the same target. Every statistic is the mean
and standard deviation over the selected input's seeds and draws.
"""
import csv
import math
import os
import re
import sys
from collections import defaultdict

CONFIG = re.compile(r' \[(?P<input>[a-z]+) S=\d+\]$')
TABLE = re.compile(r'^(?P<stream>[^,]+), noise (?P<level>\S+)(?: target (?P<target>\S+))?$')


class Run:
    def __init__(self, directory, input_name=None):
        self.directory = directory
        path = os.path.join(directory, 'results.csv')
        if not os.path.isfile(path):
            sys.exit('missing ' + path)
        self.values = defaultdict(list)
        self.levels = []
        configurations = {}
        with open(path, newline='') as f:
            for r in csv.DictReader(f):
                m = TABLE.match(r['table'])
                if not m:
                    sys.exit('%s: unreadable table %r' % (path, r['table']))
                config = CONFIG.search(r['forecaster'])
                if input_name is not None and (config is None or config.group('input') != input_name):
                    continue
                level = m.group('level')
                if level not in self.levels:
                    self.levels.append(level)
                name = CONFIG.sub('', r['forecaster'])
                key = (r['experiment'], level, m.group('target') or '', name, r['metric'])
                suffix = config.group() if config is not None else ''
                if configurations.setdefault(key, suffix) != suffix:
                    sys.exit('%s: multiple input configurations for %s / %s; select the input explicitly'
                             % (path, key[2], name))
                self.values[key].append(float(r['value']))
        if not self.values:
            sys.exit(path + (' has no rows for input ' + input_name if input_name else ' is empty'))

    def stat(self, experiment, level, target, name, metric):
        """(mean, sd, n); exits when the run does not hold it."""
        v = self.values.get((experiment, level, target, name, metric))
        if not v:
            sys.exit('%s: no %s / %s / %s / %s / %s' % (self.directory, experiment, level, target, name, metric))
        n = len(v)
        mean = sum(v) / n
        sd = math.sqrt(sum((x - mean) ** 2 for x in v) / (n - 1)) if n > 1 else float('nan')
        return mean, sd, n

    def mean(self, *key):
        return self.stat(*key)[0]

    def has(self, experiment, level, target, name, metric):
        return bool(self.values.get((experiment, level, target, name, metric)))

    def names(self, experiment, level, target, metric):
        seen = []
        for (e, l, t, n, m) in self.values:
            if e == experiment and l == level and t == target and m == metric and n not in seen:
                seen.append(n)
        return seen

    def changed(self):
        """The first level that is not clean."""
        for level in self.levels:
            if level != '0':
                return level
        sys.exit(self.directory + ' has no changed level')


def run(root, tag, input_name=None):
    return Run(os.path.join(root, tag), input_name)
