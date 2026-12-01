#!/bin/sh
# Every forecasting run of the writeup, its tables and its figures. Every run is CastStream (one
# protocol: the first W blocks given, then a question for the next H blocks at every later origin,
# errors against the clean stream, 10 seeds); then tables.py writes every forecasting table of the
# manuscript (tables.tex, LaTeX rows under the manuscript's labels) and figures.py every forecasting
# figure (the PNGs under the manuscript's names). The gain table (tab:noisegain) is not made, and
# tab:marks is skipped (see the marks runs below).
#
# The paper's streams are given 1501 blocks (2001 on the taxi counts), so the first question is
# at origin 1500 (2000), as in the paper's earlier runs, whose seeds CastStream keeps.
#   steady_*     clean and with positive spikes at rate 1/200 (40; 40000 on taxi), forests with and
#                without the transformation: tab:scramble*, fig:trajectory (cast.paths)
#   corrector_*  the same streams, the forest without the transformation, every reading, every
#                classical and KAF forecaster on the repaired input and corrected by GM, the tree
#                neighbours and the local Laplace reading: tab:tomorrow, tab:laplace, tab:gauss,
#                tab:corrector, tab:passthrough, tab:correctorweights, fig:collapse, fig:collapsegm
#   single_*     one spike of +-20 every 400 steps from step 2000: tab:onevalue
#   noise_*      Laplace noise of scale 1 (periodic), 1000 and 3000 (taxi): fig:noise (cast.paths)
#   l63          Lorenz 63, including per-lead forests at leads 1, 8 and 16
#   l96_*        Lorenz 96 at forcings 5, 6.9 and 10
#   readings_*   the four streams of tab:readings (rule, sine, shift, taxi with H = 12), RCFCaster and
#                the strategies, with the published intervals; readings_timing_* the same on one
#                thread, 5 seeds, timing the uncached Corrector and the sums rebuilt; run last
#
# Usage: sh run_writeup.sh [threads=half the cores] [heap=8g] [directory=cast_writeup] [taxi]
# The directory and the taxi file are taken relative to where the script is called from; the taxi
# file defaults to examples/data/nyc_taxi.csv in the repository's Java directory (the NAB nyc_taxi
# series, timestamp,value with a header line). Needs python3 with matplotlib for the figures.
#
# The first failure stops it with a non-zero status. directory/run_writeup.log records the start
# and the end (ok, failed, interrupted) of every step; a rerun moves an old run's directory and .err
# aside together (tag.old.n, tag.old.n.err). At the end: directory/writeup_summary.txt (every run's
# settings and summary), directory/tables.tex and directory/figures/*.png.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
# the repository's Java directory: the nearest parent of this script holding pom.xml and examples/
ROOT=$HERE
while [ "$ROOT" != / ] && ! { [ -f "$ROOT/pom.xml" ] && [ -d "$ROOT/examples" ]; }; do ROOT=$(dirname "$ROOT"); done
[ "$ROOT" != / ] || { echo "== cannot find the repository's Java directory above $HERE"; exit 1; }
CORES=$(sysctl -n hw.ncpu 2>/dev/null || nproc)
THREADS=${1:-$(( CORES > 1 ? CORES / 2 : 1 ))}
HEAP=${2:-8g}
OUT=${3:-cast_writeup}
TAXI=${4:-$ROOT/examples/data/nyc_taxi.csv}
WARNING='WARNING: Using incubator modules: jdk.incubator.vector'
[ -f "$TAXI" ] || { echo "== no $TAXI"; exit 1; }
TAXI=$(cd "$(dirname "$TAXI")" && pwd)/$(basename "$TAXI")
for f in castlib.py tables.py figures.py; do
  [ -f "$HERE/$f" ] || { echo "== no $HERE/$f"; exit 1; }
done
python3 -c 'import matplotlib' 2> /dev/null || { echo "== python3 with matplotlib is needed for the figures"; exit 1; }
mkdir -p "$OUT" || exit 1
OUT=$(cd "$OUT" && pwd)

cd "$ROOT" || exit 1
mvn -q -DskipTests package -pl examples -am || { echo "== build failed"; exit 1; }
JAR=examples/target/randomcutforest-examples-6.0.0-SNAPSHOT-jar-with-dependencies.jar
[ -f "$JAR" ] || { echo "== no $JAR"; exit 1; }
LOG="$OUT/run_writeup.log"
TAGS=""
current="(none)"
trap 'echo "$(date "+%F %T") interrupted during $current" | tee -a "$LOG"; exit 130' INT TERM HUP
echo "$(date "+%F %T") start: threads $THREADS, heap $HEAP, taxi $TAXI" >> "$LOG"

run() { # tag stream properties...
  tag=$1; stream=$2; shift 2
  current=$tag
  if [ -e "$OUT/$tag" ] || [ -e "$OUT/$tag.err" ]; then
    n=1; while [ -e "$OUT/$tag.old.$n" ] || [ -e "$OUT/$tag.old.$n.err" ]; do n=$((n + 1)); done
    [ -e "$OUT/$tag" ] && mv "$OUT/$tag" "$OUT/$tag.old.$n"
    [ -e "$OUT/$tag.err" ] && mv "$OUT/$tag.err" "$OUT/$tag.old.$n.err"
  fi
  echo "== $tag"
  echo "$(date "+%F %T") start $tag" >> "$LOG"
  status=0
  java -Xmx"$HEAP" -XX:+ExitOnOutOfMemoryError -Dcast.seeds=10 -Dcast.threads="$THREADS" \
       -Dcast.out="$OUT" -Dcast.tag="$tag" -Dcast.taxi="$TAXI" "$@" --add-modules jdk.incubator.vector \
       -cp "$JAR" org.streamingalgorithms.randomcutforest.examples.forecast.CastStream "$stream" \
       2> "$OUT/$tag.err.raw" || status=$?
  grep -vxF "$WARNING" "$OUT/$tag.err.raw" > "$OUT/$tag.err" || true
  rm -f "$OUT/$tag.err.raw"
  if [ "$status" -ne 0 ]; then
    echo "$(date "+%F %T") FAILED $tag, status $status" >> "$LOG"
    echo "== $tag failed with status $status; see $OUT/$tag.err and $OUT/$tag/detail.txt"
    exit "$status"
  fi
  if [ ! -s "$OUT/$tag/summary.txt" ]; then
    echo "$(date "+%F %T") FAILED $tag, empty summary" >> "$LOG"
    echo "== $tag: empty summary"; exit 1
  fi
  echo "$(date "+%F %T") ok $tag" >> "$LOG"
  TAGS="$TAGS $tag"
}

BASIC=rcfcaster,imc,gm,corrector,laplace-local,gmd1
EVERY=rcfcaster,imc,imc-observed,gm,gm-observed,gm-plain,corrector,laplace,gauss,laplace-local,gauss-local,laplace-local-trees,gmd1,neighbours,analog,analog-0.05,analog-1
for S in periodic monthly taxi; do
  if [ "$S" = taxi ]; then W=2001; SPIKES=spikes:200:+40000; PE=48; else W=1501; SPIKES=spikes:200:+40; PE=1; fi
  run "steady_$S"    "$S" -Dcast.warm=$W -Dcast.prophetEvery=$PE "-Dcast.noise=0,$SPIKES" \
                          -Dcast.transform=NORMALIZE,NONE -Dcast.readings=$BASIC -Dcast.paths=true
  run "corrector_$S" "$S" -Dcast.warm=$W -Dcast.prophetEvery=$PE "-Dcast.noise=0,$SPIKES" \
                          -Dcast.transform=NONE -Dcast.readings=$EVERY -Dcast.anchors=gm,neighbours,laplace-local
done
for S in periodic monthly; do
  run "single_$S"    "$S" -Dcast.warm=1501 "-Dcast.noise=0,single:2000:400:20" \
                          -Dcast.transform=NORMALIZE,NONE -Dcast.readings=$BASIC
done
# The marks runs (tab:marks) are not part of this run. They perturb the stored continuations at
# retrieval, with clean contexts and clean queries (noise_* below perturbs the observed stream
# instead). At these rates the latest-spike recovery bins are reached by only some seeds, so the
# table would rest on partial support. To produce it, uncomment both runs and drop --skip-marks.
# run marks_periodic        periodic -Dcast.warm=1501 "-Dcast.noise=0,marks:200:+40,marks:50:+40,marks:20:+40" \
#                           -Dcast.transform=NONE -Dcast.classical=false -Dcast.kaf=false \
#                           -Dcast.readings=imc,gm,corrector,laplace-local,gmd2,gmd1 -Dcast.anchors=laplace-local,gmd1
# run marks_budget_periodic periodic -Dcast.warm=1501 "-Dcast.noise=0,marks:50:+40" -Dcast.gmdSteps=8 -Dcast.gmdKappa=1 \
#                           -Dcast.transform=NONE -Dcast.classical=false -Dcast.kaf=false \
#                           -Dcast.readings=imc,gm,corrector,laplace-local,gmd2,gmd1 -Dcast.anchors=laplace-local,gmd1

run noise_periodic periodic -Dcast.warm=1501 "-Dcast.noise=0,laplace-scale:1" -Dcast.transform=NONE \
                          -Dcast.readings=$BASIC -Dcast.paths=true
run noise_taxi     taxi     -Dcast.warm=2001 -Dcast.prophetEvery=48 \
                          "-Dcast.noise=0,laplace-scale:1000,laplace-scale:3000" -Dcast.transform=NONE \
                          -Dcast.readings=$BASIC -Dcast.paths=true
run l63            l63      -Dcast.draws=10 -Dcast.warm=300 -Dcast.questions=100 -Dcast.horizon=16 \
                            -Dcast.leads=1,8,16 -Dcast.shingle=16 -Dcast.inputs=x,xyz \
                            "-Dcast.noise=0,laplace-var:0.01,gauss-var:0.01,laplace-var:0.05,gauss-var:0.05" \
                            -Dcast.fills=MEDIAN,TYPICAL,NET,ENERGY_NET -Dcast.lags=1,8,16 -Dcast.transform=NORMALIZE,NONE
for F in 5 6.9 10; do
  run "l96_$F"     "l96-$F" -Dcast.warm=300 -Dcast.questions=100 -Dcast.horizon=16 -Dcast.leads=1,2,4,8,16 \
                            -Dcast.shingle=16 -Dcast.transform=NORMALIZE,NONE
done

for S in rule sine shift taxi; do
  if [ "$S" = taxi ]; then W=2001; X="-Dcast.horizon=12 -Dcast.shingle=48"; else W=1501; X=""; fi
  # $X is unquoted on purpose: empty, or properties separated by spaces
  run "readings_$S"        "$S" -Dcast.warm=$W $X -Dcast.classical=false -Dcast.kaf=false -Dcast.intervals=true \
                                -Dcast.readings=rcfcaster,imc,gm,gm-iterated,corrector
done

# The timing runs come last, on one thread, so the accuracy runs are not held up by them.
for S in rule sine shift taxi; do
  if [ "$S" = taxi ]; then W=2001; X="-Dcast.horizon=12 -Dcast.shingle=48"; else W=1501; X=""; fi
  # $X is unquoted on purpose: empty, or properties separated by spaces
  run "readings_timing_$S" "$S" -Dcast.warm=$W $X -Dcast.classical=false -Dcast.kaf=false -Dcast.timing=true \
                                -Dcast.readings=rcfcaster,imc,gm,gm-iterated,corrector -Dcast.seeds=5 -Dcast.threads=1
done

current="(writing the summary)"
ALL="$OUT/writeup_summary.txt"
: > "$ALL"
for tag in $TAGS; do
  { echo "################ $tag"; cat "$OUT/$tag/run.txt" "$OUT/$tag/summary.txt"; echo; } >> "$ALL"
done
current="(writing the tables)"
echo "$(date "+%F %T") start tables" >> "$LOG"
python3 "$HERE/tables.py" "$OUT" --skip-marks > "$OUT/tables.tex" 2> "$OUT/tables.err" \
  || { echo "$(date "+%F %T") FAILED tables" >> "$LOG"; echo "== tables failed; see $OUT/tables.err"; exit 1; }
current="(drawing the figures)"
echo "$(date "+%F %T") start figures" >> "$LOG"
python3 "$HERE/figures.py" "$OUT" "$OUT/figures" > "$OUT/figures.log" 2>&1 \
  || { echo "$(date "+%F %T") FAILED figures" >> "$LOG"; echo "== figures failed; see $OUT/figures.log"; exit 1; }
for f in cast_traj_periodic cast_traj_monthly cast_traj_taxi cast_traj_taxi_noise_b1000 cast_traj_taxi_noise_clean \
         cast_traj_taxi_noise_b3000 cast_collapse_laplace_periodic cast_collapse_laplace_taxi \
         cast_collapse_gm_periodic cast_collapse_gm_taxi; do
  [ -s "$OUT/figures/$f.png" ] || { echo "$(date "+%F %T") FAILED: no $f.png" >> "$LOG"; echo "== no $f.png"; exit 1; }
done
echo "$(date "+%F %T") done: $ALL, $OUT/tables.tex, $OUT/figures" >> "$LOG"
echo "== done: $ALL, $OUT/tables.tex, $OUT/figures"
