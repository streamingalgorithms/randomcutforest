#!/usr/bin/env bash
# Run from the repository's Java directory, or place this script beside run_lorenz.sh.
# Usage: bash run_forecast_paper.sh [threads] [heap] [new-output-directory]
# Put match_spacings.py beside this script.
# STREAMS selects streams from the default list below. TAXI_CSV overrides the taxi file.
# CAST_CLASSPATH skips Maven. JAVA_BIN selects Java. SMOKE=1 runs a short check.
set -euo pipefail

script_dir=$(cd "$(dirname "$0")" && pwd)
threads=${1:-4}
heap=${2:-8g}
output=${3:-"cast_forecast_paper_$(date -u +%Y%m%dT%H%M%SZ)"}
java_bin=${JAVA_BIN:-java}
package=org.streamingalgorithms.randomcutforest.examples.forecast
matcher=$script_dir/match_spacings.py
streams=${STREAMS:-l63 l96-5 l96-6.9 l96-10 taxi sine periodic monthly}

[[ -f "$matcher" ]] || { echo "Missing $matcher" >&2; exit 2; }
command -v python3 >/dev/null || { echo "python3 is required." >&2; exit 2; }
for stream in $streams; do
    case "$stream" in
        l63|l96-5|l96-6.9|l96-10|taxi|sine|periodic|monthly) ;;
        *) echo "Unknown stream: $stream" >&2; exit 2 ;;
    esac
done

[[ "$threads" =~ ^[1-9][0-9]*$ ]] || { echo "Threads must be a positive integer." >&2; exit 2; }
root=$PWD
if [[ ! -f "$root/pom.xml" || ! -d "$root/examples" ]]; then
    root=$script_dir
    while [[ "$root" != / && ! ( -f "$root/pom.xml" && -d "$root/examples" ) ]]; do
        root=$(dirname "$root")
    done
fi
if [[ -z "${CAST_CLASSPATH:-}" && "$root" == / ]]; then
    echo "Run from the Java directory or set CAST_CLASSPATH." >&2; exit 2
fi
for stream in $streams; do
    if [[ "$stream" == taxi ]]; then
        taxi=${TAXI_CSV:-$root/examples/data/nyc_taxi.csv}
        [[ -f "$taxi" ]] || { echo "Taxi CSV missing: $taxi (set TAXI_CSV)" >&2; exit 2; }
        taxi_rows=$(awk 'END { print NR - 1 }' "$taxi")
    fi
done
mkdir -p -- "$(dirname "$output")"
mkdir -- "$output" || { echo "Choose a new output directory: $output" >&2; exit 2; }
output=$(cd "$output" && pwd)

child=
stop() {
    local code=$1
    if [[ -n "$child" ]]; then
        kill -TERM "$child" 2>/dev/null || true
        wait "$child" 2>/dev/null || true
    fi
    exit "$code"
}
trap 'stop 130' INT
trap 'stop 143' TERM
trap 'stop 129' HUP

if [[ -n "${CAST_CLASSPATH:-}" ]]; then
    classpath=$CAST_CLASSPATH
else
    echo "Building examples. See $output/build.log"
    mvn -q -f "$root/pom.xml" -DskipTests package -pl examples -am > "$output/build.log" 2>&1 &
    child=$!
    if ! wait "$child"; then tail -n 25 "$output/build.log" >&2; exit 1; fi
    child=
    classpath=$root/examples/target/randomcutforest-examples-6.0.0-SNAPSHOT-jar-with-dependencies.jar
    [[ -f "$classpath" ]] || { echo "Examples jar missing: $classpath" >&2; exit 1; }
fi
"$java_bin" -version > "$output/java-version.txt" 2>&1
if [[ "$root" != / ]] && git -C "$root" rev-parse --verify HEAD > "$output/revision.txt" 2>/dev/null; then
    git -C "$root" status --short > "$output/worktree.txt"
fi


smoke=${SMOKE:-0}
seeds=10
trees=50
sample=256
features=192
if [[ "$smoke" == 1 ]]; then
    seeds=1
    trees=4
    sample=48
    features=16
fi
common=(
    "-Dcast.out=$output" "-Dcast.threads=$threads" "-Dcast.seeds=$seeds"
    "-Dcast.trees=$trees" "-Dcast.sample=$sample" -Dcast.transform=NONE -Dcast.observations=all
    "-Dcast.kafFeatures=$features" -Dcast.kafWindow=0
    -Dcast.readings=rcfcaster,imc,gm,corrector,laplace-local,gauss-local,gmd1
)

noise_levels() {
    local first=$1 gap=$2 rate=$3
    printf '0,single:%s:%s:5sd,spikes:%s:+10sd,laplace-var:0.05,gauss-var:0.05' "$first" "$gap" "$rate"
}

run_lane() {
    local stream=$1 tag=$2 status=0
    shift 2
    local -a command=(
        "$java_bin" "-Xmx$heap" -XX:+ExitOnOutOfMemoryError -XX:+UnlockDiagnosticVMOptions
        -XX:DisableIntrinsic=_dpow --add-modules jdk.incubator.vector -cp "$classpath"
        "${common[@]}" "-Dcast.tag=$tag" "$@" "$package.CastStream" "$stream"
    )
    { printf '%q ' "${command[@]}"; printf '\n'; } > "$output/$tag.command"
    echo "== $tag. Progress in $output/$tag.log"
    "${command[@]}" > "$output/$tag.log" 2>&1 &
    child=$!
    wait "$child" || status=$?
    child=
    if (( status != 0 )) || [[ ! -s "$output/$tag/results.csv" || ! -s "$output/$tag/summary.txt" ]]; then
        tail -n 25 "$output/$tag.log" >&2
        echo "Failed ($status). See $output/$tag.log and $output/$tag/detail.txt" >&2
        return 1
    fi
    {
        printf '\n### %s\n' "$tag"
        cat "$output/$tag/run.txt" "$output/$tag/summary.txt"
    } >> "$output/summary.txt"
}


run_lorenz() {
    local stream=$1 input=$2 repair=false
    if [[ "$input" == x ]]; then repair=true; fi
    # The elapsed spans and event schedule are in 0.01 integration intervals.
    local warm_steps=1500 questions=897 first_spike=2000 gap=400 spike_rate=200
    if [[ "$smoke" == 1 ]]; then
        warm_steps=1450 questions=31 first_spike=1455 gap=50 spike_rate=40
    fi
    local horizon_steps=20 history_steps=15 origin_steps=5
    local last_target=$((warm_steps + (questions - 1) * origin_steps + horizon_steps))
    local label=${stream}_$input levels k shingle stride tag
    levels=$(noise_levels "$first_spike" "$gap" "$spike_rate")
    for k in 1 5; do
        shingle=$((history_steps / k + 1))
        stride=$((origin_steps / k))
        tag=${label}_dt$(printf '%03d' "$k")
        run_lane "$stream" "$tag" "-Dcast.inputs=$input" "-Dcast.noise=$levels" \
            "-Dcast.repairInputs=$repair" \
            "-Dcast.lorenzEvery=$k" -Dcast.spikeEvery=5 \
            "-Dcast.warm=$((warm_steps / k + 1))" "-Dcast.length=$((last_target / k + 1))" \
            "-Dcast.questions=$questions" "-Dcast.stride=$stride" "-Dcast.shingle=$shingle" \
            "-Dcast.horizon=$((horizon_steps / k))" "-Dcast.leads=$((5 / k)),$((10 / k)),$((20 / k))" \
            "-Dcast.arOrder=$shingle" "-Dcast.window=$((300 / k + 1))" "-Dcast.refit=$stride" \
            "-Dcast.kafRefit=$((50 / k))" "-Dcast.life=$((1000 / k))"
    done
    python3 "$matcher" "$output/$label-matched.csv" \
        "1=$output/${label}_dt001" "5=$output/${label}_dt005"
}

run_scalar() {
    local stream=$1 warm=1501 length=6000 first_spike=2000 gap=400 spike_rate=200 shingle horizon refit
    local -a extra=()
    case "$stream" in
        taxi)
            warm=2001 length=$taxi_rows shingle=48 horizon=48 refit=48
            extra=("-Dcast.taxi=$taxi" -Dcast.prophetEvery=48)
            ;;
        sine) shingle=16 horizon=6 refit=60 ;;
        periodic) shingle=24 horizon=24 refit=24 ;;
        monthly) shingle=24 horizon=31 refit=30 ;;
    esac
    if [[ "$smoke" == 1 ]]; then
        warm=660
        if [[ "$stream" == taxi ]]; then warm=1050; fi
        first_spike=$((warm + 1))
        local span=$((refit > horizon ? refit : horizon))
        length=$((warm + 5 * span + 16))
        gap=$((4 * span)) spike_rate=40
    fi
    local questions=$((length - warm - horizon))
    if ((questions <= 0)); then
        echo "$stream has too few observations for the selected warm-up and horizon." >&2
        return 1
    fi
    local leads="1,$(((horizon + 1) / 2)),$horizon"
    run_lane "$stream" "$stream" "-Dcast.noise=$(noise_levels "$first_spike" "$gap" "$spike_rate")" \
        -Dcast.inputs=value "-Dcast.warm=$warm" "-Dcast.length=$length" "-Dcast.questions=$questions" \
        -Dcast.stride=1 "-Dcast.horizon=$horizon" "-Dcast.shingle=$shingle" "-Dcast.leads=$leads" \
        "-Dcast.kafRefit=$refit" ${extra[@]+"${extra[@]}"}
}

for stream in $streams; do
    case "$stream" in
        l63)
            run_lorenz "$stream" x
            run_lorenz "$stream" xyz
            ;;
        l96-*) run_lorenz "$stream" slow ;;
        *) run_scalar "$stream" ;;
    esac
done
echo "Completed: $output/summary.txt and the matched Lorenz CSVs"
