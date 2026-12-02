#!/usr/bin/env python3
"""Read the end-of-run lines of the warmcuts logs in a directory and write tables.md and tables.tex.

Usage: python3 tables.py <directory of run_cuts.sh logs>

The tables follow the geometry paper's: tab:fan (trees_25, trees_10, trees_5), tab:noise (noise_<a>), and
tab:readings (readings, readings_noise), with the numbers its text quotes after each. A log missing a line leaves
its cells empty. Times are per frame, on the machine that made the logs; the paper's are on one thread.
"""
import os
import re
import sys

NUM = r"([-+0-9.eE]+|NaN|Infinity)"
PATTERNS = {
    "cut_exact": rf"^forest cut: {NUM}% of (\d+) frames returned exactly",
    "cure_exact": rf"^CURE\s*: {NUM}% of \d+ frames returned exactly",
    "agree": rf"^agreement with the blades over all frames: cut {NUM}, CURE {NUM}",
    "both": rf"^on the (\d+) frames where both returned \d+: forest Ncut cut {NUM}, CURE {NUM}",
    "order": r"^\s+the cut's Ncut against CURE's on those frames: lower on (\d+), equal on (\d+), higher on (\d+)",
    "off": rf"^points off their blade over all frames, by distance from the centre \(of all points {NUM}% within 2, {NUM}% within 3\):"
           rf" cut {NUM} of points, {NUM}% of them within 2 and {NUM}% within 3; CURE {NUM} of points,"
           rf" {NUM}% of them within 2 and {NUM}% within 3",
    "off5": rf"^points off their blade where both found five, by distance from the centre \(of all points {NUM}% within 2,"
            rf" {NUM}% within 3\): cut {NUM} of points, {NUM}% of them within 2 and {NUM}% within 3; CURE {NUM} of points,"
            rf" {NUM}% of them within 2 and {NUM}% within 3",
    "moved": r"^\s+the descent moved references on (\d+) of the (\d+) frames",
    "nystrom": rf"^Nystrom extension of the spectral start: agreement with the blades over all frames {NUM}",
    "alike": rf"same cluster for {NUM} of the points",
    "times": rf"^per frame: cut {NUM} ms .*?, CURE {NUM} ms",
    "assign": rf"^\s+of the fan: assignment by fixed-class means {NUM} ms .*?, by Nystrom {NUM} ms",
    "second": rf"second cut on the same trees .*?: {NUM}% of \d+ frames with \d+ clusters, average {NUM};"
              rf" agreement with the blades {NUM}",
    "selected": r"selected each frame \(coordinates: frames\): \{(.*)\}",
    "importance": r"^\s+importance per share\s+(.*)$",
    "flagged": r"^(\d+) readings, points read before their frame: flagged \((\d+)\) / others \((\d+)\)",
}
READING = re.compile(r"^  (\S.*?)\s+(-|" + NUM + r") /\s+(-|" + NUM + r") / (-|" + NUM + r")(\s|$)")


def read(path):
    out, readings, spearman, tags = {}, {}, {}, None
    with open(path) as f:
        lines = f.read().split("\n")
    in_readings = in_spearman = False
    for line in lines:
        for key, pat in PATTERNS.items():
            m = re.search(pat, line)
            if m and key not in out:
                out[key] = m.groups()
        if re.match(r"^\d+ readings, points read before their frame", line):
            in_readings = True
            continue
        if in_readings:
            m = READING.match(line)
            if m:
                readings[m.group(1).strip()] = m.group(6)
            elif not line.startswith("  ("):
                in_readings = False
        if line.startswith("Spearman over all points read"):
            in_spearman = True
            continue
        if in_spearman:
            parts = line.split()
            if not parts:
                in_spearman = False
            elif tags is None:
                tags = parts
            elif parts[0] in tags:
                spearman[parts[0]] = dict(zip(tags, parts[1:]))
            else:
                in_spearman = False
    out["readings"], out["spearman"] = readings, spearman
    return out


def auc_of(readings, name):
    for key, value in readings.items():
        if key.startswith(name):
            return value
    return ""


def main(d):
    logs = {f[:-4]: read(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".log")}
    md, tex = [], []
    g = lambda r, k, i: (r.get(k) or [""] * 12)[i]

    trees = [t for t in ("trees_25", "trees_10", "trees_5") if t in logs]
    if trees:
        r0 = logs[trees[0]]
        md += ["## tab:fan", "", "| | " + " | ".join(f"N={t.split('_')[1]}" for t in trees) + " | CURE |",
               "|---|" + "---|" * (len(trees) + 1)]
        rows = [
            ("frames with five clusters", [f"{g(logs[t], 'cut_exact', 0)}%" for t in trees],
             f"{g(r0, 'cure_exact', 0)}%"),
            ("agreement with the blades", [g(logs[t], "agree", 0) for t in trees], g(r0, "agree", 1)),
            ("by the Nystrom extension", [g(logs[t], "nystrom", 0) for t in trees], ""),
            ("Ncut, cut / CURE", [f"{g(logs[t], 'both', 1)} / {g(logs[t], 'both', 2)}" for t in trees], ""),
            ("time per frame (ms): cut + assignment",
             [f"{g(logs[t], 'times', 0)} + {g(logs[t], 'assign', 0)}" for t in trees], g(r0, "times", 1)),
        ]
        for label, cells, cure in rows:
            md.append(f"| {label} | " + " | ".join(cells) + f" | {cure} |")
            tex.append(" & ".join([label] + [f"${c}$" for c in cells] + [f"${cure}$" if cure else ""]) + r"\\")
        md += ["", "Text after tab:fan (the first of the runs above):", ""]
        o = r0.get("order")
        if o:
            md.append(f"- where both found five, the cut was lower on {o[0]} frames, equal on {o[1]}, higher on {o[2]}")
        if r0.get("alike"):
            md.append(f"- Nystrom and fixed-class means assigned {float(r0['alike'][0]) * 100:.1f}% of points alike;"
                      f" assignment {g(r0, 'assign', 0)} ms by means, {g(r0, 'assign', 1)} ms by Nystrom")
        if r0.get("moved"):
            md.append(f"- the descent moved references on {r0['moved'][0]} of {r0['moved'][1]} frames")
        for key, when in (("off", "over all frames"), ("off5", "on frames where both found five")):
            if r0.get(key):
                f = r0[key]
                md.append(f"- {when}: of all points {f[0]}% lie within 2 of the centre and {f[1]}% within 3; the cut put"
                          f" {f[2]} of points off their blade ({f[3]}% of them within 2, {f[4]}% within 3), CURE {f[5]}"
                          f" ({f[6]}% within 2, {f[7]}% within 3)")
        md.append("")

    noise = sorted((t for t in logs if t.startswith("noise_")), key=lambda t: float(t.split("_")[1]))
    if noise:
        md += ["## tab:noise", "", "| a | " + " | ".join(t.split("_")[1] for t in noise) + " |",
               "|---|" + "---|" * len(noise)]

        def importance(t):
            v = [float(x) for x in g(logs[t], "importance", 0).split()] if logs[t].get("importance") else []
            if len(v) < 2:
                return ("", "")
            return (f"{v[0]:.2f}, {v[1]:.2f}", f"{sum(v[2:]) / len(v[2:]):.2f}" if len(v) > 2 else "")

        def exact(t):
            sel = logs[t].get("selected")
            m = re.search(r"\[0, 1\]=(\d+)", sel[0]) if sel else None
            return m.group(1) if m else ("0" if sel else "")

        rows = [
            ("cut: frames with five clusters", [f"{g(logs[t], 'cut_exact', 0)}%" for t in noise]),
            ("  agreement with the blades", [g(logs[t], "agree", 0) for t in noise]),
            ("  by the Nystrom extension", [g(logs[t], "nystrom", 0) for t in noise]),
            ("CURE: frames with five clusters", [f"{g(logs[t], 'cure_exact', 0)}%" for t in noise]),
            ("  agreement with the blades", [g(logs[t], "agree", 1) for t in noise]),
            ("importance per share: star", [importance(t)[0] for t in noise]),
            ("  each noise coordinate (mean)", [importance(t)[1] for t in noise]),
            ("frames selecting exactly the star's two", [exact(t) for t in noise]),
            ("cut on the selected coordinates: five clusters", [f"{g(logs[t], 'second', 0)}%" for t in noise]),
            ("  agreement with the blades", [g(logs[t], "second", 2) for t in noise]),
        ]
        for label, cells in rows:
            md.append(f"| {label} | " + " | ".join(cells) + " |")
            tex.append(" & ".join([label.strip()] + [f"${c}$" for c in cells]) + r"\\")
        md.append("")

    rd = [t for t in ("readings", "readings_noise") if t in logs]
    if rd:
        names = list(logs[rd[0]]["readings"].keys())
        heads = {"readings": "unpadded star", "readings_noise": "a = 0.5"}
        md += ["## tab:readings (AUC against the forest's pre-insertion flags)", "",
               "| reading | " + " | ".join(heads[t] for t in rd) + " |", "|---|" + "---|" * len(rd)]
        for name in names:
            cells = [auc_of(logs[t]["readings"], name) for t in rd]
            md.append(f"| {name} | " + " | ".join(cells) + " |")
            tex.append(" & ".join([name] + [f"${c}$" if c not in ("", "-") else "--" for c in cells]) + r"\\")
        r = logs[rd[0]]
        f = r.get("flagged")
        md += ["", "Text after tab:readings:", ""]
        if f:
            md.append(f"- points read: {f[1]} flagged, {f[2]} others")
        sp = r["spearman"]
        if "LOF" in sp and sp["LOF"].get("LOFT", "-") != "-":
            md.append(f"- rank correlation of pooled LOF and LOFT: {sp['LOF']['LOFT']}")
        if "LOFT" in sp and sp["LOFT"].get("ALOFT", "-") != "-":
            md.append(f"- rank correlation of LOFT and ALOFT: {sp['LOFT']['ALOFT']}")
        if "readings_passage" in logs:
            md.append(f"- ALOFT at the passage box: AUC {auc_of(logs['readings_passage']['readings'], 'ALOFT')}")
        md.append("")

    with open(os.path.join(d, "tables.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(d, "tables.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")
    print(f"wrote {d}/tables.md and {d}/tables.tex from {len(logs)} logs")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "cuts_runs")
