#!/usr/bin/env bash
# The Lorenz forecasting runs: CastLorenz and CastStream on Lorenz '63 and the two-scale Lorenz '96.
#
# Usage: bash run_lorenz.sh [mode] [threads] [heap] [new-output-directory]
#   mode     reference | noise | stream | spacing | observe | spikes | l63 | all | smoke   (default reference)
#   threads  worker threads per run (default: half the logical CPUs)
#   heap     maximum heap per JVM (default 8g)
#   output   a directory that does not exist yet (default cast_lorenz_<mode>_<UTC time>)
#
# Modes:
#   reference  CastLorenz, clean, on l63, l96-5, l96-6.9 and l96-10: 10,000 values given, then a
#              question every 10th value for 20,000 values; every input at every shingle.
#   noise      CastLorenz on l63, the reference protocol, clean and with Laplace and Gaussian noise of
#              variance 0.05 times each coordinate's variance over the warm-up, under two models:
#                - per coordinate: the inputs x and xyz read x, y and z, each measured with its own
#                  independent noise;
#                - derived: the input "x modes r" reads only the noisy x and forms its level,
#                  velocity and acceleration from x(t), x(t - r), x(t - 2r) (DelayModes), so the
#                  noise of the derived coordinates comes from the measurement of x. It is the same
#                  noise draw as the x of the per-coordinate inputs, origin by origin.
#   stream     CastStream on l63 (xyz) and l96-6.9 (slow): clean, Laplace and Gaussian noise in
#              lockstep on the same trajectory, comparing the forest's readings.
#   spacing    CastStream on l63 observed every 0.01 and every 0.05 (cast.lorenzEvery): both runs are
#              cut from the same fine trajectory with the same noise draw, with the shingle, horizon,
#              question spacing and leads matched in time; matched_rmse.csv puts them side by side.
#   observe    the spacing runs of the input xyz under observation models of Lorenz '63
#              (cast.observations), every model on the same noise draw: all measures x, y and z, each
#              with its own noise; a set of primary coordinates such as x or xy measures only those and
#              forms the others from them through the equations of the system (y = x + x'/sigma,
#              z = -(y' + y)/x, x = (z' + beta z + beta rho)/y, derivatives by causal differences at the
#              observation spacing; z is singular where x = 0); ":sync" forms them instead as the
#              system driven by the primaries (integrated, no division or difference); ":noisy" adds
#              the secondary coordinates' own noise as well. matched_observe.csv puts the spacings
#              side by side.
#   spikes     CastStream on l63 (x and xyz, under the models all and x:sync) and on l96-5, l96-6.9
#              and l96-10 (slow), clean and in lockstep with the two spike protocols of the paper's
#              seasonal streams: ten isolated spikes of alternating sign, one every 400 steps from
#              step 2000 (single), and positive spikes at rate 1/200 from half way through the
#              warm-up (spikes). The spikes hit the measured (primary) coordinates alone, one
#              coordinate per single spike in turn and one train per coordinate at the steady rate,
#              sized in each coordinate's standard deviation over the warm-up (5 and 10, about the
#              paper's 20 and 40 on the periodic stream); formed coordinates carry them only through
#              the equations. 1500 values given, then a question at every step to 6000.
#   l63        every run on Lorenz '63: reference, noise, stream, spacing, observe and spikes on l63 alone.
#   all        reference, noise, stream, spacing, observe and spikes, in that order.
#   smoke      every mode at a tiny size, to check the setup in a few minutes.
#
# Environment overrides:
#   SEEDS            reference and noise 3; stream, spacing and spikes 10
#   TRANSFORMS       the forest's transforms in the reference and noise modes, one CastLorenz run
#                    each (default "NORMALIZE NONE"); a NONE run's tag ends in _none
#   NOISE            noise levels of the noise mode (default 0,laplace:0.05,gauss:0.05)
#   DELAYS           delays r of the derived inputs (default 1,5,10; in steps of 0.01)
#   WARM QUESTIONS KAF_FEATURES KAF_REFIT   the stream mode (defaults 10000, 100, 192, 32)
#   SPACINGS         observation spacings of the spacing and observe modes, in steps of 0.01 (default "1 5")
#   OBSERVATIONS     observation models of the observe mode (default all,x,x:sync,x:sync:noisy,xy,xy:sync,yz)
#   SPIKES           spike levels of the spikes mode (default single:2000:400:5sd,spikes:200:+10sd)
#   SPIKE_STREAMS    streams of the spikes mode (default "l63 l96-5 l96-6.9 l96-10"; l63 in mode l63)
#   SPIKE_OBSERVATIONS  observation models of l63 in the spikes mode (default all,x:sync)
#   CAST_CLASSPATH   use this classpath instead of building the examples jar
#   JAVA_BIN         the java to run (default java)
#
# Every run writes <output>/<tag>/{run.txt,results.csv,summary.txt,detail.txt}, its command line
# in <output>/<tag>.command and its console output in <output>/<tag>.log; <output>/summary.txt
# collects every run's settings and summary. The script stops at the first failure.
set -euo pipefail

script_dir=$(cd "$(dirname "$0")" && pwd)
mode=${1:-reference}
cpus=$(sysctl -n hw.logicalcpu 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)
threads=${2:-$(( cpus > 1 ? cpus / 2 : 1 ))}
heap=${3:-8g}
output=${4:-"cast_lorenz_${mode}_$(date -u +%Y%m%dT%H%M%SZ)"}
java_bin=${JAVA_BIN:-java}
package=org.streamingalgorithms.randomcutforest.examples.forecast

case "$mode" in reference|noise|stream|spacing|observe|spikes|l63|all|smoke) ;; *) echo "Unknown mode: $mode" >&2; exit 2 ;; esac
[[ "$threads" =~ ^[1-9][0-9]*$ ]] || { echo "Threads must be a positive integer." >&2; exit 2; }

# The output directory is taken relative to where the script is called from.
if [[ -e "$output" ]] || ! mkdir -p -- "$(dirname -- "$output")" || ! mkdir -- "$output"; then
    echo "Choose a new output directory: $output" >&2
    exit 2
fi
output=$(cd "$output" && pwd)

# The repository's Java directory: the nearest parent of this script holding pom.xml and examples/.
root=$script_dir
while [[ "$root" != / && ! ( -f "$root/pom.xml" && -d "$root/examples" ) ]]; do root=$(dirname "$root"); done
if [[ -z ${CAST_CLASSPATH:-} && "$root" == / ]]; then
    echo "Cannot find the repository's Java directory above $script_dir; set CAST_CLASSPATH." >&2
    exit 2
fi

child=
follower=
stop() {
    local code=$1
    if [[ -n "$follower" ]]; then kill "$follower" 2>/dev/null || true; fi
    if [[ -n "$child" ]]; then
        kill -TERM "$child" 2>/dev/null || true
        wait "$child" 2>/dev/null || true
    fi
    exit "$code"
}
trap 'stop 130' INT
trap 'stop 143' TERM
trap 'stop 129' HUP

# run_logged LOG [--follow] COMMAND...: runs COMMAND with its output in LOG; with --follow, each
# trial's start and finish lines are shown as they are written.
run_logged() {
    local log=$1
    shift
    local follow=false
    if [[ "${1:-}" == --follow ]]; then
        follow=true
        shift
    fi
    "$@" > "$log" 2>&1 &
    child=$!
    if [[ "$follow" == true ]]; then
        tail -n +1 -f "$log" > >(grep --line-buffered -E '\| (started|ok|failed|FAILED|done)') &
        follower=$!
    fi
    local status=0
    wait "$child" || status=$?
    child=
    if [[ -n "$follower" ]]; then
        sleep 1
        kill "$follower" 2>/dev/null || true
        wait "$follower" 2>/dev/null || true
        follower=
    fi
    if (( status != 0 )); then
        tail -n 25 "$log" >&2
        echo "Failed ($status). See $log" >&2
        exit "$status"
    fi
}

if [[ -n ${CAST_CLASSPATH:-} ]]; then
    classpath=$CAST_CLASSPATH
else
    echo "Building the examples in $root"
    run_logged "$output/build.log" mvn -q -f "$root/pom.xml" -DskipTests package -pl examples -am
    classpath=$root/examples/target/randomcutforest-examples-6.0.0-SNAPSHOT-jar-with-dependencies.jar
    [[ -f "$classpath" ]] || { echo "Examples jar missing: $classpath" >&2; exit 1; }
fi
"$java_bin" -version > "$output/java-version.txt" 2>&1
if command -v git > /dev/null && git -C "$script_dir" rev-parse --verify HEAD > "$output/revision.txt" 2> /dev/null; then
    git -C "$script_dir" status --short > "$output/worktree.txt"
fi

# The same JVM settings for every run; the diagnostic flag selects HotSpot's non-intrinsic pow,
# the path the Lorenz trajectories of these runs are integrated with.
jvm=(-Xmx"$heap" -XX:+ExitOnOutOfMemoryError -XX:+UnlockDiagnosticVMOptions
     -XX:DisableIntrinsic=_dpow --add-modules jdk.incubator.vector -cp "$classpath")
tags=()

# run TAG MAIN STREAM PROPERTIES...
run() {
    local tag=$1 main=$2 stream=$3
    shift 3
    local -a args=("$java_bin" "${jvm[@]}" "-Dcast.out=$output" "-Dcast.tag=$tag"
                   "-Dcast.threads=$threads" "$@" "$package.$main" "$stream")
    printf '%q ' "${args[@]}" > "$output/$tag.command"
    printf '\n' >> "$output/$tag.command"
    echo "== $tag"
    run_logged "$output/$tag.log" --follow "${args[@]}"
    if [[ ! -s "$output/$tag/summary.txt" || ! -s "$output/$tag/results.csv" ]] ||
            grep -q ' | failed:' "$output/$tag.log"; then
        echo "Missing output or failed trials. See $output/$tag.log and $output/$tag/detail.txt" >&2
        exit 1
    fi
    tags+=("$tag")
    echo "   $output/$tag/summary.txt"
}

positive() { # name value...
    local name=$1 value
    shift
    for value in "$@"; do
        [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo "$name must be positive integers, not '$value'." >&2; exit 2; }
    done
}

# The forest's transforms of the CastLorenz runs (CastLorenz takes one per run); NORMALIZE keeps
# the earlier tags, so its runs compare with the earlier ones.
transforms=${TRANSFORMS:-NORMALIZE NONE}
for transform in $transforms; do
    case "$transform" in NORMALIZE|NONE) ;; *) echo "TRANSFORMS are NORMALIZE and NONE, not '$transform'." >&2; exit 2 ;; esac
done
suffix() { if [[ "$1" == NONE ]]; then echo _none; fi; }

# The reference protocol of CastLorenz: SIZE is full or smoke.
lorenz_protocol() {
    if [[ "$1" == smoke ]]; then
        protocol=(-Dcast.lorenzWarm=150 -Dcast.lorenzTest=12)
    else
        protocol=(-Dcast.lorenzWarm=10000 -Dcast.lorenzTest=20000)
    fi
    protocol+=(-Dcast.lorenzStride=10 -Dcast.lorenzRefit=1000 -Dcast.lorenzSample=256 -Dcast.lorenzLife=1000)
}

reference() { # size
    local size=$1 seeds=${SEEDS:-3} stream
    local -a streams=(l63 l96-5 l96-6.9 l96-10) extra=()
    if [[ "$mode" == l63 ]]; then streams=(l63); fi
    if [[ "$size" == smoke ]]; then
        seeds=2
        streams=(l96-6.9)
        extra=(-Dcast.lorenzShingles=16 '-Dcast.lorenzOnly=classical,slow S=16')
    fi
    positive SEEDS "$seeds"
    lorenz_protocol "$size"
    for stream in "${streams[@]}"; do
        for transform in $transforms; do
            run "reference_$stream$(suffix "$transform")" CastLorenz "$stream" "-Dcast.seeds=$seeds" "${protocol[@]}" \
                "-Dcast.lorenzTransform=$transform" -Dcast.lorenzSaveStreams=true ${extra[@]+"${extra[@]}"}
        done
    done
}

noise() { # size
    local size=$1 seeds=${SEEDS:-3} levels=${NOISE:-0,laplace:0.05,gauss:0.05} delays=${DELAYS:-1,5,10}
    local shingles='x:1,8,16;xyz:1,8,16' delay_shingles=1,8
    if [[ "$size" == smoke ]]; then
        seeds=2 levels=0,laplace:0.05 delays=5 shingles='x:8;xyz:8' delay_shingles=8
    fi
    positive SEEDS "$seeds"
    positive DELAYS ${delays//,/ }
    lorenz_protocol "$size"
    for transform in $transforms; do
        run "noise_l63$(suffix "$transform")" CastLorenz l63 "-Dcast.seeds=$seeds" "${protocol[@]}" \
            "-Dcast.lorenzTransform=$transform" "-Dcast.lorenzNoise=$levels" "-Dcast.lorenzShingles=$shingles" \
            "-Dcast.lorenzDelays=$delays" "-Dcast.lorenzDelayShingles=$delay_shingles"
    done
}

stream() { # size
    local size=$1 warm=${WARM:-10000} questions=${QUESTIONS:-100} seeds=${SEEDS:-10}
    local features=${KAF_FEATURES:-192} refit=${KAF_REFIT:-32} stream inputs ar_window=300
    if [[ "$size" == smoke ]]; then
        warm=100 questions=5 seeds=2 features=16 refit=2
    fi
    positive "WARM, QUESTIONS, SEEDS, KAF_FEATURES and KAF_REFIT" "$warm" "$questions" "$seeds" "$features" "$refit"
    if (( warm < ar_window )); then ar_window=$warm; fi
    local streams="l63 l96-6.9"
    if [[ "$mode" == l63 ]]; then streams=l63; fi
    for stream in $streams; do
        inputs=slow
        if [[ "$stream" == l63 ]]; then inputs=xyz; fi
        run "stream_$stream" CastStream "$stream" "-Dcast.seeds=$seeds" "-Dcast.warm=$warm" \
            "-Dcast.questions=$questions" "-Dcast.inputs=$inputs" -Dcast.horizon=16 -Dcast.shingle=16 \
            -Dcast.leads=1,8,16 -Dcast.sample=256 -Dcast.life=1000 -Dcast.transform=NONE \
            "-Dcast.kafFeatures=$features" "-Dcast.kafRefit=$refit" -Dcast.kafWindow=0 \
            "-Dcast.window=$ar_window" -Dcast.refit=1 \
            -Dcast.noise=0,laplace-var:0.05,gauss-var:0.05 \
            -Dcast.readings=imc,laplace-local,gauss-local,laplace-mature,laplace-prefix
    done
}

# Every time span of the spacing runs, in integration steps of 0.01; a spacing k must divide each.
warm_steps=1500 shingle_span=15 horizon_steps=20 stride_steps=5 lead_steps="5 10 20"
ar_window_steps=300 kaf_refit_steps=50 life_steps=1000

spacing() { # size prefix inputs observations matched-csv
    local size=$1 prefix=$2 inputs=$3 observations=$4 matched=$5
    local seeds=${SEEDS:-10} questions=${QUESTIONS:-100} spacings=${SPACINGS:-1 5} k span leads h
    local -a spacing_runs=()
    if [[ "$size" == smoke ]]; then
        seeds=2 questions=5
    fi
    positive "SEEDS and QUESTIONS" "$seeds" "$questions"
    positive SPACINGS $spacings
    # one fine grid for every spacing: the same trajectory and the same noise at the shared instants
    local fine=$(( warm_steps + (questions - 1) * stride_steps + horizon_steps + 1 ))
    for k in $spacings; do
        for span in "$warm_steps" "$shingle_span" "$horizon_steps" "$stride_steps" $lead_steps \
                "$ar_window_steps" "$kaf_refit_steps" "$life_steps"; do
            (( span % k == 0 )) || { echo "Spacing $k does not divide the time span of $span steps." >&2; exit 2; }
        done
        leads=
        for h in $lead_steps; do leads=${leads:+$leads,}$(( h / k )); done
        local tag=${prefix}_dt$(printf '%03d' "$k")
        run "$tag" CastStream l63 "-Dcast.seeds=$seeds" "-Dcast.questions=$questions" \
            "-Dcast.lorenzEvery=$k" "-Dcast.warm=$(( warm_steps / k + 1 ))" "-Dcast.length=$(( (fine - 1) / k + 1 ))" \
            "-Dcast.shingle=$(( shingle_span / k + 1 ))" "-Dcast.arOrder=$(( shingle_span / k + 1 ))" \
            "-Dcast.horizon=$(( horizon_steps / k ))" "-Dcast.stride=$(( stride_steps / k ))" "-Dcast.leads=$leads" \
            "-Dcast.window=$(( ar_window_steps / k + 1 ))" "-Dcast.refit=$(( stride_steps / k ))" \
            -Dcast.kafFeatures=128 "-Dcast.kafRefit=$(( kaf_refit_steps / k ))" -Dcast.kafWindow=0 \
            "-Dcast.life=$(( life_steps / k ))" -Dcast.sample=256 -Dcast.transform=NORMALIZE,NONE \
            "-Dcast.inputs=$inputs" "-Dcast.observations=$observations" -Dcast.noise=0,laplace-var:0.05 \
            -Dcast.readings=imc,laplace-mature,laplace-prefix
        spacing_runs+=("$k=$output/$tag")
    done
    python3 "$script_dir/match_spacings.py" "$output/$matched" "${spacing_runs[@]}"
    echo "   $output/$matched"
}

spikes() { # size
    local size=$1 seeds=${SEEDS:-10} levels=${SPIKES:-single:2000:400:5sd,spikes:200:+10sd}
    local streams=${SPIKE_STREAMS:-l63 l96-5 l96-6.9 l96-10} observations=${SPIKE_OBSERVATIONS:-all,x:sync}
    if [[ "$mode" == l63 ]]; then streams=${SPIKE_STREAMS:-l63}; fi
    local warm=1501 length=6000 horizon=16 features=192 refit=32 stream
    local -a extra=()
    if [[ "$size" == smoke ]]; then
        seeds=2 length=2700 levels=single:2000:200:5sd,spikes:200:+10sd streams="l63 l96-6.9" features=16
        extra=(-Dcast.trees=10)
    fi
    positive SEEDS "$seeds"
    for stream in $streams; do
        local -a model=(-Dcast.inputs=slow)
        if [[ "$stream" == l63 ]]; then model=(-Dcast.inputs=x,xyz "-Dcast.observations=$observations"); fi
        # stride 1: the paired measures compare the spiked and the clean lane at every origin
        run "spikes_$stream" CastStream "$stream" "-Dcast.seeds=$seeds" "-Dcast.warm=$warm" \
            "-Dcast.length=$length" "-Dcast.questions=$(( length - warm - horizon ))" -Dcast.stride=1 \
            "-Dcast.horizon=$horizon" -Dcast.shingle=16 -Dcast.leads=1,8,16 -Dcast.sample=256 -Dcast.life=1000 \
            -Dcast.transform=NORMALIZE,NONE "-Dcast.kafFeatures=$features" "-Dcast.kafRefit=$refit" \
            -Dcast.kafWindow=0 -Dcast.window=300 -Dcast.refit=1 "${model[@]}" "-Dcast.noise=0,$levels" \
            -Dcast.readings=rcfcaster,imc,gm,corrector,laplace-local,gmd1 ${extra[@]+"${extra[@]}"}
    done
}

size=full
if [[ "$mode" == smoke ]]; then size=smoke; fi
if [[ "$mode" == reference || "$mode" == l63 || "$mode" == all || "$mode" == smoke ]]; then reference "$size"; fi
if [[ "$mode" == noise || "$mode" == l63 || "$mode" == all || "$mode" == smoke ]]; then noise "$size"; fi
if [[ "$mode" == stream || "$mode" == l63 || "$mode" == all || "$mode" == smoke ]]; then stream "$size"; fi
if [[ "$mode" == spacing || "$mode" == l63 || "$mode" == all || "$mode" == smoke ]]; then
    spacing "$size" spacing x,xyz all matched_rmse.csv
fi
if [[ "$mode" == observe || "$mode" == l63 || "$mode" == all || "$mode" == smoke ]]; then
    spacing "$size" observe xyz "${OBSERVATIONS:-all,x,x:sync,x:sync:noisy,xy,xy:sync,yz}" matched_observe.csv
fi
if [[ "$mode" == spikes || "$mode" == l63 || "$mode" == all || "$mode" == smoke ]]; then spikes "$size"; fi

for tag in "${tags[@]}"; do
    printf '\n### %s\n' "$tag"
    cat "$output/$tag/run.txt" "$output/$tag/summary.txt"
done > "$output/summary.txt"
echo "Completed: $output/summary.txt"
