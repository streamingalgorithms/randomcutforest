#!/bin/sh
# The normalized-cut runs of the geometry paper's rotating star, and their tables. Every run is the
# warmcuts example (WarmCuts), headless, with the GIF off; each writes one log, and tables.py reads
# the logs' end-of-run lines into tables.md (and tables.tex, LaTeX rows under the paper's labels).
#
#   trees       forest cut with N = 25, 10, 5 cut trees, against CURE, on one thread (the table's times): tab:fan
#   noise       8 noise coordinates on [-a, a], a = 0, 0.25, 0.5, 1 and 11   tab:noise and its a = 11 sentence
#               (the blades are 2 wide along and 0.2 across; NOISE_AMPS="..." overrides)
#   references  slow (identity hand-over) against fresh reference sets:   warm starts
#   isolation   the parameter-free isolation affinity in place of distance
#   readings    the anomaly readings with the classical baselines (slow): tab:readings at a = 0 and a = 0.5,
#               and ALOFT at the passage box
#   smoke       every mode above at 12 frames, to check the pipeline
#   all         every mode above
#
# Usage: sh run_cuts.sh [mode=smoke] [frames=360] [directory=cuts_runs] [heap=4g]
# Needs a JDK with the jdk.incubator.vector module, Maven, and python3 (no plotting libraries).
# JAR overrides the examples jar; THREADS sets -Dwarmcuts.threads (default: the program's own).
# The cut modes turn the anomaly readings off (they are not part of the cut); the readings mode turns them on.
set -u
MODE=${1:-smoke}
FRAMES=${2:-360}
OUT=${3:-cuts_runs}
HEAP=${4:-4g}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$HERE
while [ "$ROOT" != / ] && ! { [ -f "$ROOT/pom.xml" ] && [ -d "$ROOT/examples" ]; }; do ROOT=$(dirname "$ROOT"); done
[ "$ROOT" != / ] || { echo "== cannot find the repository's Java directory above $HERE"; exit 1; }
if [ -z "${JAR:-}" ]; then
  (cd "$ROOT" && mvn -q -DskipTests package -pl examples -am) || { echo "== build failed"; exit 1; }
  JAR=$(ls "$ROOT"/examples/target/randomcutforest-examples-*-jar-with-dependencies.jar | head -1)
fi
[ "$MODE" = smoke ] && FRAMES=12
mkdir -p "$OUT"
EXTRA=""
[ -n "${THREADS:-}" ] && EXTRA="-Dwarmcuts.threads=$THREADS"

run() { # tag, then system properties
  tag=$1; shift
  echo "== $tag: $*"
  java -Xmx"$HEAP" -Djava.awt.headless=true --add-modules jdk.incubator.vector \
    -Dwarmcuts.frames="$FRAMES" -Dwarmcuts.gif=false -Dwarmcuts.readings=false $EXTRA "$@" \
    -cp "$JAR" org.streamingalgorithms.randomcutforest.examples.warmcuts.WarmCuts > "$OUT/$tag.log" 2> "$OUT/$tag.err" || { echo "== $tag failed, see $OUT/$tag.err"; exit 1; }
}

trees()      { for n in 25 10 5; do run "trees_$n" -Dwarmcuts.trees=$n -Dwarmcuts.threads=1; done; }
noise()      { for a in ${NOISE_AMPS:-0 0.25 0.5 1 11}; do run "noise_$a" -Dwarmcuts.noise=8 -Dwarmcuts.noiseAmp=$a; done; }
references() { run references_slow -Dwarmcuts.referenceMode=slow; run references_fresh -Dwarmcuts.referenceMode=fresh; }
isolation()  { run isolation -Dwarmcuts.affinity=isolation; }
readings()   { run readings -Dwarmcuts.readings=true -Danomalies.classical=true
               run readings_noise -Dwarmcuts.readings=true -Danomalies.classical=true -Dwarmcuts.noise=8 -Dwarmcuts.noiseAmp=0.5
               run readings_passage -Dwarmcuts.readings=true -Danomalies.box=passage; }

case "$MODE" in
  trees) trees ;; noise) noise ;; references) references ;; isolation) isolation ;; readings) readings ;;
  smoke|all) trees; noise; references; isolation; readings ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac
python3 "$HERE/tables.py" "$OUT"
