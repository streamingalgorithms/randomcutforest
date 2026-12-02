# Scripts for the normalized-cut numbers

These scripts produce the normalized-cut numbers in the geometry paper (*anisotropic*, section
"Measurements"). They work on the rotating five-blade star of the `warmcuts` example. The visual
example stays fast with its defaults. The options it reads at start-up are described here and set by
the scripts.

```sh
sh run_cuts.sh smoke                 # every mode at 12 frames, a few minutes: checks the pipeline
sh run_cuts.sh all 360 cuts_runs     # the paper's runs: 360 frames each
```

Each run writes `<directory>/<tag>.log`. Afterwards `tables.py` reads the end-of-run lines of every log
and writes `tables.md` and `tables.tex`. To re-tabulate existing logs, run
`python3 tables.py <directory>`. The script builds the examples jar with
`mvn -q -DskipTests package -pl examples -am` from the repository's `Java` directory. Set `JAR=` to use
a jar you already have, `THREADS=` to fix the thread count, and pass the heap as the fourth argument.

## Modes

| mode | runs | feeds |
|---|---|---|
| `trees` | `warmcuts.trees` = 25, 10, 5, one thread | `tab:fan`: forest cut against CURE, Nyström agreement, Ncut on shared frames, ms per frame on one core; and the text after it (lower/equal/higher, descent moves, where disagreements lie) |
| `noise` | `warmcuts.noise=8`, `warmcuts.noiseAmp` = 0, 0.25, 0.5, 1, 11 (`NOISE_AMPS=` overrides) | the noise table: both methods under noise; coordinate importance and selection; the second cut on the selected coordinates |
| `references` | `warmcuts.referenceMode` = slow, fresh | warm starts: sweeps per frame and ms to route and cut, with references kept or redrawn |
| `isolation` | `warmcuts.affinity=isolation` | the parameter-free affinity in place of distance |
| `readings` | `warmcuts.readings=true`, `anomalies.classical=true`, at a = 0 and a = 0.5; and `anomalies.box=passage` | `tab:readings` and the text after it (the slow mode: exact kNN every frame) |
| `smoke` | all of the above at 12 frames | |
| `all` | all of the above | |

Every log also carries the collusive-cut tally, which goes into its own table. Times are per frame
and depend on the machine. The paper reports them only as ratios: cut against CURE, warm against
fresh.

## Options

The example reads these as system properties (`-Dname=value`). The scripts set only the ones listed
above. Every option can also be passed by hand to
`java --add-modules jdk.incubator.vector -cp <examples jar> org.streamingalgorithms.randomcutforest.examples.warmcuts.WarmCuts`.

| property | default | meaning |
|---|---|---|
| `warmcuts.frames` | 360 | frames, one rotation step each |
| `warmcuts.gif` | true | write `warm_cuts.gif` when headless; the scripts turn it off |
| `warmcuts.data` | fan | `fan` (five blades), `fan:B`, `yinyang`, `clusters:K` or `csv:path` |
| `warmcuts.seed`, `warmcuts.dataSeed` | 123, 7 | seeds of the forest and draws, and of the data (not 0) |
| `warmcuts.trees` | all | trees drawn each frame to cut (the fan size N) |
| `warmcuts.references` | 300 | stored points drawn per frame as the reference set |
| `warmcuts.referenceMode` | slow | `slow`: the reference set is handed over between frames (warm start); `fresh`: drawn anew |
| `warmcuts.refresh` | 1/32 | share of the slow reference set replaced each frame |
| `warmcuts.timeDecay` | 1/800 | the forest's time decay |
| `warmcuts.noise` | 0 | noise coordinates appended to the star |
| `warmcuts.noiseAmp` | 11 | noise uniform on [-a, a], in the star's units (blades 2 wide along, 0.2 across; reach about 11) |
| `warmcuts.affinity` | distance | `distance` (exp(-R/h), h the root range over 20) or `isolation` |
| `warmcuts.dial` | 0.625 | a mass psi^v: ALOFT's box |
| `warmcuts.reweight` | select | second cut on coordinates: `select`, `linear` or `off` (distance affinity only) |
| `warmcuts.split` | 0.5 | Ncut threshold for splitting |
| `warmcuts.nugget` | 1e-6 | the nugget (resistor) of the harmonic solves |
| `warmcuts.cureReps` | 5 | CURE representatives per cluster |
| `warmcuts.collusive` | true | the collusive-cut tally |
| `warmcuts.readings` | true | the forest's anomaly readings and their table (`AnomalyComparison`, key m); false skips them |
| `anomalies.classical` | false | add exact LOF, per-tree LOF, COF and SOD (exact kNN every frame, slow); off, their rows and columns in the table show a dash |
| `anomalies.k` | 20 | neighbors for ALOFT |
| `anomalies.lofk` | 2 sqrt(sample size) | neighbors for the classical baselines |
| `anomalies.box` | mass | ALOFT's box: `mass` or `passage` |
| `warmcuts.threads` | processors − 1 | worker threads |

Each option's javadoc is in `WarmCuts.java` (`AnomalyComparison.java` for `anomalies.*`). `WarmCuts.Run` keeps the same
settings in code, for running from an IDE; the command line wins over it.

## Where the numbers come from

| log line | code |
|---|---|
| `forest cut: ... returned exactly 5 clusters`, `agreement with the blades` | `Tallies`, from the library's `NormalizedCut` (spectral start and descent), called by `Cuts.Warm` |
| `CURE : ...` | `Tallies`, from the CURE baseline in `WarmCuts` |
| `on the M frames where both returned 5: forest Ncut ...` | `Tallies`: Ncut of both partitions under the same forest affinity |
| `references slow/fresh ...` | the reference hand-over in `WarmCuts`, with the descent's sweep count |
| `collusive cut ...` | `Snapshot.Collusive` |
| `Nystrom extension ...` | `Cuts.Nystrom` |
| `importance per share`, `selected each frame`, `second cut ...` | `Cuts.Coordinates` |
| `per frame: cut, fan, ..., CURE` | the timers in `WarmCuts` |
