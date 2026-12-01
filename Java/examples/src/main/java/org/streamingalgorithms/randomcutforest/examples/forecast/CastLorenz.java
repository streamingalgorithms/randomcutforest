/*
 * Copyright 2026 The streamingalgorithms authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * A copy of the License is located at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * or in the "license" file accompanying this file. This file is distributed
 * on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either
 * express or implied. See the License for the specific language governing
 * permissions and limitations under the License.
 */

package org.streamingalgorithms.randomcutforest.examples.forecast;

import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.PrintStream;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;

import org.streamingalgorithms.randomcutforest.config.TransformMethod;
import org.streamingalgorithms.randomcutforest.examples.Example;
import org.streamingalgorithms.randomcutforest.imputation.ImputeConfig;
import org.streamingalgorithms.randomcutforest.parkservices.EnergyCast;
import org.streamingalgorithms.randomcutforest.parkservices.EnergyCast.Context;
import org.streamingalgorithms.randomcutforest.parkservices.EnergyCast.Rule;
import org.streamingalgorithms.randomcutforest.parkservices.classical.DelayModes;
import org.streamingalgorithms.randomcutforest.parkservices.classical.KAFExtrapolator;
import org.streamingalgorithms.randomcutforest.parkservices.classical.LinearAutoregression;
import org.streamingalgorithms.randomcutforest.parkservices.classical.Lorenz63;
import org.streamingalgorithms.randomcutforest.parkservices.classical.OdeSystem;
import org.streamingalgorithms.randomcutforest.parkservices.classical.Trajectory;
import org.streamingalgorithms.randomcutforest.parkservices.classical.TwoScaleLorenz96;
import org.streamingalgorithms.randomcutforest.returntypes.TimedRangeVector;

/**
 * Forecasting the Lorenz systems of Giannakis, Henriksen, Tropp and Ward (2023)
 * by history length: how much the unobserved coordinates add once the observed
 * history is long enough. Every system is observed every 0.01, as theirs.
 * <ul>
 * <li>Lorenz '63 (their shifted coordinates, from (1, 1, 1)): the x coordinate
 * alone in shingles of 1, 3, 5, 8, 16 and 32 steps, and the full state (x, y,
 * z) in shingles of 1, 8, 16 and 32; the target is x, and also (x, y, z) for
 * the full state; horizon 32.</li>
 * <li>Two-scale Lorenz '96 at F = 5, 6.9 and 10 (9 slow and 72 fast variables,
 * from a seeded normal state after 999 intervals): the 9 slow variables in
 * shingles of 1, 2, 4, 8 and 16; the full 81-variable state, shingle 1; and the
 * slow variables with the 9 means of their fast blocks, shingles 1 and 8; the
 * target is the 9 slow variables; horizon 16.</li>
 * </ul>
 * The forest forecasters read one EnergyCast per input (50 trees of 256, time
 * decay 1/1000): RCFCaster, IMC, GM and the Corrector, as CastCompare names
 * them. A shingle of one block of several values is read by GM alone, as masked
 * completion has nothing to condition on, and a shingle of one value by KAF
 * alone. A pair is a shingle and the horizon of values after it; it is trained
 * on only once all of those values have been seen. Streaming Inference KAF (one
 * pass over the pairs of the values seen by the first scored origin, n = warmup
 * + 2 - shingle - horizon of them, one fit at that origin, then fixed; gamma by
 * the median rule over the first min(256, n)) and Sketch-Recompute KAF (solved
 * every cast.lorenzRefit steps, 1000) take the same input vector, with sqrt(n)
 * ln n features and rank at most 400, as theirs. The classical forecasters run
 * on each target coordinate alone: persistence, the mean of the values seen by
 * the first scored origin, and AR(16) refitted every cast.lorenzRefit values
 * (1000) on the last warmup + 1 values; they have no season to use.
 * <p>
 * Every forecaster updates at every step; after the warmup (cast.lorenzWarm,
 * 10000) every stride-th origin (cast.lorenzStride, 10) of the test
 * (cast.lorenzTest, 20000 steps) is scored: for each lead, the L1, L2 and
 * L-infinity norms of the error over the target coordinates, averaged over the
 * origins. Seeds (cast.seeds, default 3) draw the forests, the features and,
 * for Lorenz '96, the initial state. The output is that of CastKAF:
 * [cast.out]/[tag]/run.txt, results.csv, detail.txt, summary.txt, and from the
 * first seed lorenz_[system].csv with every lead.
 * <p>
 * Probes, each off by default: cast.lorenzHorizon replaces every system's
 * horizon; cast.lorenzShingles (a comma list) replaces every input's shingles;
 * cast.lorenzEvery = k observes every k-th step of the integration, so the
 * observation interval is k * 0.01 and leads count observations;
 * cast.lorenzSpikes adds spiked measurement noise to every coordinate of the
 * state, drawn as CastCorrector draws its spikes, for each coordinate on its
 * own: one spike in each block of cast.lorenzRate (200) observations, at a
 * uniform position, from half way through the warm-up, "+b" a rise of b, "-b" a
 * drop of b, "b" either sign. Every forecaster reads the observed values; every
 * error is against the clean states.
 * <p>
 * cast.lorenzTransform sets the forest's transform: NORMALIZE (the default,
 * RCFCaster's, with the running statistics of the last sample size of values)
 * or NONE. cast.lorenzShingles in the form "x:4;xyz:1" keeps only the inputs it
 * names, with those shingles. cast.lorenzDelays, a comma list of delays r, adds
 * for each the input "x modes r", the delay modes of x (DelayModes): the level,
 * difference and bend of x(t), x(t - r), x(t - 2r), every one in the units of
 * x, in a shingle of one block, read by GM (masked completion has nothing to
 * condition on in one block) and by KAF; their forecasts of x are the inverse
 * rotation of their forecasts of the modes. For GM the motion readout is scored
 * as well: the observed x(t) plus the weighted mean, over the contexts GM
 * reads, of x(i + h) - x(i), where x(i), a context's own current value, is the
 * middle value of its stored continuation at lead r; the horizon must reach r.
 * cast.lorenzTriples, a comma list of delays r, adds for each the input "x
 * triple r", the same three values x(t), x(t - r), x(t - 2r) unrotated, read
 * the same way: with both lists naming r, the two inputs see the same values,
 * the same origins and the same targets, and differ only by the rotation. The
 * delay-modes trial then also records, as "check", the fraction of scored
 * origins whose nearest warm-up block by Euclidean distance is the same block
 * in both representations. With cast.lorenzLocalTemperature GM reads at the
 * forest's local temperature: the smaller of the global one (the bandwidth
 * fraction of the median root range) and the median range of the query's
 * passage boxes. cast.lorenzDelayShingles (default 1) gives the shingles of the
 * delay inputs: with two blocks or more RCFCaster, IMC and the Corrector read
 * them too, masking the newest block and conditioning on the others.
 * cast.lorenzContext (ALIGNED, the default, or OBSERVED) is the query IMC, GM
 * and the Corrector read; cast.lorenzReadScoreEnergy=false reads them without
 * the score energy. When the query is OBSERVED, "IMC aligned" (IMC with the
 * aligned repair) is read as well. With cast.lorenzSeedTrajectory every seed
 * integrates its own Lorenz '63 trajectory. Every rule and KAF records how many
 * origins it scored ("count"). Diagnostics ("diagnostic"): for IMC, the median
 * over the trees of the L1 distance, over the visible values, between the
 * shifted query and the leaf each tree's completion settles on, at the first
 * step (RandomCutForest.getConditionalFieldDistances), and the median over the
 * trees of the partition energy of that completion, the range of the smallest
 * box on the walk holding both the completed query and the leaf, at least the
 * distance (RandomCutForest.getConditionalFieldEnergies); for GM, the standard
 * deviation of the stored x(i + 1) it averages, and on the triple input the
 * root mean square distance of its contexts' x(i) and x(i - 1) from x(t) and
 * x(t - 1), from the weighted moments of its stored continuations
 * (getLastWithinSpread, getLastBetweenSpread), and its temperature. The branch
 * test (cast.lorenzBranches; "branches", with the classical rows) needs no
 * forest: at every scored origin, the warm-up histories whose last two, or
 * three, values of x are all within d of the origin's, and the standard
 * deviation of their x one and four steps later. With cast.lorenzTypical the
 * forest's completions (RCFCaster, IMC, the Corrector's anchor) fill each
 * missing block from the heaviest cluster of the conditional summary, its
 * per-coordinate weighted median over the cluster's members
 * (ImputeConfig.Combination.TYPICAL). cast.lorenzImputation names the fill for
 * every forest (EnergyCast.Builder.imputeConfig): MEDIAN, TYPICAL, NET (the
 * weighted mean of the heaviest cell of an epsilon net over the trees'
 * completions) or ENERGY_NET (the same, each completion weighed by its
 * partition energy). cast.lorenzNoise = p adds to every coordinate of the
 * state, independently at every step, Laplace noise of standard deviation p
 * times that coordinate's standard deviation over the clean warm-up. The
 * classical rows include the quadratic through the last three values, no
 * fitting. With cast.lorenzKaf=false the KAF forecasters are left out; with
 * cast.lorenzKafRecompute=false only Streaming Inference KAF runs.
 * cast.lorenzDiagnostics=false leaves the diagnostics out. With
 * cast.lorenzQuestion = N, every forecaster is given the first N values and
 * asked for the next horizon, then given one more value and asked again,
 * cast.lorenzQuestions times (1); cast.lorenzStreams = k runs k noise streams
 * on each seed's trajectory; cast.lorenzNoise is a comma list of levels,
 * laplace:f and gauss:f for noise of f times each coordinate's variance;
 * cast.lorenzKafNaive adds Naive KAF, refitted from scratch at every origin on
 * the latest N values. GML1 is read with the other rules. cast.lorenzLife=0 is
 * no time decay: with a sample at least the stream's length the forest keeps
 * every value.
 * <p>
 * Usage: [all|l63|l96-5|l96-6.9|l96-10].
 */
public class CastLorenz implements Example {

    public static void main(String[] args) throws Exception {
        new CastLorenz().run(args);
    }

    @Override
    public String command() {
        return "cast_lorenz";
    }

    @Override
    public String description() {
        return "Forecasting Lorenz '63 and the two-scale Lorenz '96 by history length";
    }

    @Override
    public void run() throws Exception {
        run(new String[0]);
    }

    static final double DT = 0.01;
    // cast.lorenzQuestion = N: every forecaster is given the first N values and
    // asked once for the next horizon of them, the only scored origin; this sets
    // the warmup to N - 1, the test to 1 and the stride to 1, refits AR at every
    // value, sizes the forest's sample to N so it keeps every value, and runs 10
    // seeds unless cast.seeds says otherwise. 0 (the default) is the long stream.
    static final int QUESTION = Integer.getInteger("cast.lorenzQuestion", 0);
    // with a question, cast.lorenzQuestions = q asks q of them: after the first N
    // values, then after each next value, one revealed between questions
    static final int QUESTIONS = Integer.getInteger("cast.lorenzQuestions", 1);
    // cast.lorenzStreams = k: k noise streams on each seed's trajectory, each with
    // its own noise draw and its own forest and KAF seeds
    static final int STREAMS = Integer.getInteger("cast.lorenzStreams", 1);
    static final int RANK = 400, TREES = 50, AR_ORDER = 16,
            REFIT = Integer.getInteger("cast.lorenzRefit", (QUESTION > 0) ? 1 : 1000);
    // the forest's sample, cast.lorenzSample, and its time decay, 1 /
    // cast.lorenzLife steps
    static final int SAMPLE = Integer.getInteger("cast.lorenzSample", (QUESTION > 0) ? QUESTION : 256);
    // a life of 0 is no time decay: with a sample at least the stream's length, the
    // forest keeps every value
    static final int LIFE = Integer.getInteger("cast.lorenzLife", 1000);
    static final double TIME_DECAY = (LIFE > 0) ? 1.0 / LIFE : 0, BANDWIDTH = 0.05;
    // with cast.lorenzOnly, only the trials whose names (input S=shingle, or
    // classical) are listed
    static final String ONLY = System.getProperty("cast.lorenzOnly", "");
    // the probes of the header, each off by default
    static final int HORIZON = Integer.getInteger("cast.lorenzHorizon", 0);
    static final String SHINGLES = System.getProperty("cast.lorenzShingles", "");
    static final int EVERY = Integer.getInteger("cast.lorenzEvery", 1);
    static final String SPIKES = System.getProperty("cast.lorenzSpikes", "");
    static final int RATE = Integer.getInteger("cast.lorenzRate", 200);
    static final TransformMethod TRANSFORM = TransformMethod
            .valueOf(System.getProperty("cast.lorenzTransform", "NORMALIZE"));
    static final String DELAYS = System.getProperty("cast.lorenzDelays", "");
    static final String TRIPLES = System.getProperty("cast.lorenzTriples", "");
    // GM's temperature from the query's own neighbourhood, at most the global one
    static final boolean LOCAL_TEMPERATURE = Boolean.getBoolean("cast.lorenzLocalTemperature");
    // false: the readings without the score energy, from the same sums
    static final boolean READ_SCORE_ENERGY = !"false".equals(System.getProperty("cast.lorenzReadScoreEnergy", "true"));
    // the shingles of the delay inputs (x modes, x triple): a shingle of one block
    // is read by GM alone; two or more by every rule
    static final String DELAY_SHINGLES = System.getProperty("cast.lorenzDelayShingles", "1");
    // each seed its own Lorenz '63 trajectory: (1, 1, 1) plus a seeded standard
    // normal, then 999 steps of burn-in
    static final boolean SEED_TRAJECTORY = Boolean.getBoolean("cast.lorenzSeedTrajectory");
    // the distances of the branch test
    static final double[] BRANCH_DISTANCES = { 0.05, 0.1, 0.2, 0.5 };
    static final boolean BRANCHES = Boolean.getBoolean("cast.lorenzBranches");
    // RCF's completions fill a missing block from the heaviest cluster of the
    // conditional summary (its per-coordinate weighted median), not from
    // per-coordinate medians over all the trees' completions
    static final boolean TYPICAL = Boolean.getBoolean("cast.lorenzTypical");
    // how the forest fills a missing block (ImputeConfig.Combination): MEDIAN,
    // TYPICAL, NET or ENERGY_NET; cast.lorenzTypical=true alone is TYPICAL
    // a comma list: every forest arm is run once per fill, the same forest (same
    // seed, same values) read with each, all in one summary; GM, which reads no
    // fill, once
    static final ImputeConfig.Combination[] FILLS = java.util.Arrays
            .stream(System.getProperty("cast.lorenzImputation", TYPICAL ? "TYPICAL" : "MEDIAN").split(","))
            .map(String::trim).map(ImputeConfig.Combination::valueOf).toArray(ImputeConfig.Combination[]::new);
    // a comma list of noise levels: every system is run at each, on the same
    // trajectories, its streams named with the level when it is not the only 0
    // each entry: laplace:f or gauss:f, noise of variance f times each coordinate's
    // variance; a bare number p, Laplace noise of standard deviation p times each
    // coordinate's (as before); 0 is clean
    static final Noise[] NOISES = java.util.Arrays.stream(System.getProperty("cast.lorenzNoise", "0").split(","))
            .map(Noise::new).toArray(Noise[]::new);
    // with cast.lorenzKafNaive, Naive KAF as well: fitted from scratch at every
    // origin on the latest warmup + 1 values
    static final boolean KAF_NAIVE = Boolean.getBoolean("cast.lorenzKafNaive");

    /**
     * Observation noise, independent at every step and coordinate: Laplace or
     * Gaussian, of standard deviation sd times the coordinate's standard deviation
     * over the clean values given.
     */
    static final class Noise {
        final String label;
        final boolean gauss;
        final double sd;

        Noise(String spec) {
            label = spec.trim();
            int colon = label.indexOf(':');
            if (colon < 0) {
                gauss = false;
                sd = Double.parseDouble(label);
            } else {
                String kind = label.substring(0, colon).trim();
                checkArgument(kind.equals("laplace") || kind.equals("gauss"), "the noises are laplace:f and gauss:f");
                gauss = kind.equals("gauss");
                double fraction = Double.parseDouble(label.substring(colon + 1).trim());
                checkArgument(fraction >= 0, "the variance fraction cannot be negative");
                sd = Math.sqrt(fraction);
            }
            checkArgument(sd >= 0 && Double.isFinite(sd), "the noise must be finite and non-negative");
        }
    }

    // with cast.lorenzClassical=xyz the classical forecasters of Lorenz '63 run on
    // each of x, y and z alone, scored on x and on xyz
    static final boolean CLASSICAL_XYZ = "xyz".equals(System.getProperty("cast.lorenzClassical", "x"));
    // with cast.lorenzKaf=false the KAF forecasters are left out (their rows do
    // not depend on the forest's settings)
    static final boolean KAF = !"false".equals(System.getProperty("cast.lorenzKaf", "true"));
    // with cast.lorenzKafRecompute=false only Streaming Inference KAF runs
    static final boolean KAF_RECOMPUTE = !"false".equals(System.getProperty("cast.lorenzKafRecompute", "true"));
    // with cast.lorenzDiagnostics=false the diagnostic rows are not computed (the
    // IMC ones cost two more traversals of the forest per origin)
    static final boolean DIAGNOSTICS = !"false".equals(System.getProperty("cast.lorenzDiagnostics", "true"));
    static final Rule[] RULES = { Rule.IMPUTE, Rule.IMPUTE, Rule.PROBE, Rule.CORRECTED, Rule.IMPUTE, Rule.GML1 };
    // RCFCaster reads RCF's own query; IMC, GM and the Corrector the query of
    // cast.lorenzContext: ALIGNED (repaired, the default) or OBSERVED (as observed)
    static final Context READ = Context.valueOf(System.getProperty("cast.lorenzContext", "ALIGNED"));
    // the last: IMC with the aligned repair, read only when READ is OBSERVED
    static final Context[] CONTEXTS = { Context.LEGACY, READ, READ, READ, Context.ALIGNED, READ };
    static final String[] RULE_NAMES = { "RCFCaster", "IMC", "GM", "Corrector", "IMC aligned", "GML1" };
    static final String[] KAF_NAMES = { "Streaming Inference KAF", "Sketch-Recompute KAF" };
    static final String[] CLASSICAL = { "persistence", "warmup mean", "AR(16)", "quadratic, last 3 values" };
    static final String[] NORMS = { "L1", "L2", "Linf" };

    /**
     * An input: a block of the state at each step, its shingles, and its targets.
     */
    static final class Input {
        final String name;
        final int[] coordinates; // of the state; -1 for a fast block mean (slow site = index - 9)
        final int[] shingles;
        final String[] targets;
        final int[][] targetAt; // per target, the coordinates of the block it reads
        final int delay; // > 0: x(t), x(t - r), x(t - 2r) of state coordinate coordinates[0], r = delay
        final boolean rotated; // with a delay: as delay modes, or as they are

        Input(String name, int[] coordinates, int[] shingles, String[] targets, int[][] targetAt) {
            this(name, coordinates, shingles, targets, targetAt, 0, false);
        }

        Input(String name, int[] coordinates, int[] shingles, String[] targets, int[][] targetAt, int delay,
                boolean rotated) {
            this.delay = delay;
            this.rotated = rotated;
            this.name = name;
            this.coordinates = coordinates;
            this.shingles = shingles;
            this.targets = targets;
            this.targetAt = targetAt;
        }

        // the values of a block
        int width() {
            return (delay > 0) ? DelayModes.WIDTH : coordinates.length;
        }
    }

    // how a forecast of x alone is scored
    static final Input X_ONLY = new Input("x", new int[] { 0 }, new int[] { 1 }, new String[] { "x" },
            new int[][] { { 0 } });

    /**
     * One system: how it is integrated, its inputs, the classical targets, the
     * horizon.
     */
    static final class Setup {
        final String name;
        final double forcing; // NaN for Lorenz '63
        final int horizon;
        final List<Input> inputs = new ArrayList<>();
        final String classicalTarget;
        final int[] classicalCoordinates;

        // the observation noise (cast.lorenzNoise)
        Noise noise = new Noise("0");

        Setup(String name, double forcing, int horizon, String classicalTarget, int[] classicalCoordinates) {
            this.name = name;
            this.forcing = forcing;
            this.horizon = horizon;
            this.classicalTarget = classicalTarget;
            this.classicalCoordinates = classicalCoordinates;
        }

        // the same system at a noise level
        Setup withNoise(Noise level) {
            Setup copy = new Setup((NOISES.length > 1 || level.sd > 0) ? name + " noise " + level.label : name, forcing,
                    horizon, classicalTarget, classicalCoordinates);
            copy.inputs.addAll(inputs);
            copy.noise = level;
            return copy;
        }

        // full states, n of them
        double[][] generate(int n, long seed) {
            OdeSystem system;
            double[] initial;
            long burnIn;
            if (Double.isNaN(forcing)) {
                system = new Lorenz63(Lorenz63.Coordinates.SHIFTED);
                initial = new double[] { 1, 1, 1 };
                burnIn = 0;
                if (SEED_TRAJECTORY) {
                    Random random = new Random(seed);
                    for (int i = 0; i < 3; i++) {
                        initial[i] += random.nextGaussian();
                    }
                    burnIn = 999;
                }
            } else {
                TwoScaleLorenz96 l96 = new TwoScaleLorenz96(forcing);
                system = l96;
                Random random = new Random(seed);
                initial = new double[l96.dimension()];
                for (int i = 0; i < initial.length; i++) {
                    initial[i] = random.nextGaussian();
                }
                burnIn = 999;
            }
            Trajectory trajectory = new Trajectory(system, initial, DT, burnIn);
            double[][] x = new double[n][system.dimension()];
            for (int t = 0; t < n; t++) {
                for (int k = 0; k < EVERY; k++) {
                    trajectory.next(x[t]);
                }
            }
            return x;
        }
    }

    // an input's shingles, or those cast.lorenzShingles gives it: "4,8" for
    // every input, or "x:4;xyz:2,4" for the inputs it names, none for the others
    static int[] shingles(String input, int... defaults) {
        if (SHINGLES.isEmpty()) {
            return defaults;
        }
        if (!SHINGLES.contains(":")) {
            return parse(SHINGLES);
        }
        for (String part : SHINGLES.split(";")) {
            int colon = part.indexOf(':');
            if (colon > 0 && part.substring(0, colon).trim().equals(input)) {
                return parse(part.substring(colon + 1));
            }
        }
        return new int[0];
    }

    static int[] parse(String list) {
        return java.util.Arrays.stream(list.split(",")).map(String::trim).mapToInt(Integer::parseInt).toArray();
    }

    static int horizon(int defaultHorizon) {
        return (HORIZON > 0) ? HORIZON : defaultHorizon;
    }

    // the observed states: the states themselves, or with the spikes of
    // cast.lorenzSpikes, the same for every input and forecaster of a seed
    // the noise's standard deviation is that of each coordinate over the first
    // `over` clean states
    static double[][] observed(double[][] states, int warm, int over, long seed, long noiseSeed, Noise noise) {
        if (SPIKES.isEmpty() && noise.sd == 0) {
            return states;
        }
        int n = states.length;
        double[][] y = new double[n][];
        for (int t = 0; t < n; t++) {
            y[t] = states[t].clone();
        }
        if (noise.sd > 0) {
            // Laplace of scale b has standard deviation b sqrt(2)
            int d = states[0].length, m = Math.min(over, n);
            Random random = new Random(noiseSeed);
            for (int c = 0; c < d; c++) {
                double mean = 0, squares = 0;
                for (int t = 0; t < m; t++) {
                    mean += states[t][c] / m;
                }
                for (int t = 0; t < m; t++) {
                    squares += (states[t][c] - mean) * (states[t][c] - mean) / m;
                }
                double deviation = noise.sd * Math.sqrt(squares);
                double b = deviation / Math.sqrt(2);
                for (int t = 0; t < n; t++) {
                    if (noise.gauss) {
                        y[t][c] += deviation * random.nextGaussian();
                    } else {
                        double u = random.nextDouble() - 0.5;
                        y[t][c] -= b * Math.signum(u) * Math.log(1 - 2 * Math.abs(u));
                    }
                }
            }
        }
        if (SPIKES.isEmpty()) {
            return y;
        }
        boolean positive = SPIKES.startsWith("+"), negative = SPIKES.startsWith("-");
        double size = Math.abs(Double.parseDouble(SPIKES));
        Random random = new Random(12 + seed);
        for (int c = 0; c < states[0].length; c++) {
            for (int block = warm / 2; block < n; block += RATE) {
                int t = block + random.nextInt(RATE);
                boolean up = random.nextBoolean();
                if (t < n) {
                    y[t][c] += (positive || (!negative && up)) ? size : -size;
                }
            }
        }
        return y;
    }

    static int[] range(int n) {
        int[] r = new int[n];
        for (int i = 0; i < n; i++) {
            r[i] = i;
        }
        return r;
    }

    static List<Setup> setups(String which) {
        List<Setup> all = new ArrayList<>();
        Setup l63 = new Setup("l63", Double.NaN, horizon(32), CLASSICAL_XYZ ? "xyz" : "x",
                CLASSICAL_XYZ ? range(3) : new int[] { 0 });
        l63.inputs.add(new Input("x", new int[] { 0 }, shingles("x", 1, 3, 5, 8, 16, 32), new String[] { "x" },
                new int[][] { { 0 } }));
        l63.inputs.add(new Input("xyz", range(3), shingles("xyz", 1, 8, 16, 32), new String[] { "x", "xyz" },
                new int[][] { { 0 }, range(3) }));
        for (int r : DELAYS.isEmpty() ? new int[0] : parse(DELAYS)) {
            l63.inputs.add(new Input("x modes r=" + r, new int[] { 0 }, parse(DELAY_SHINGLES), new String[] { "x" },
                    new int[][] { { 0 } }, r, true));
        }
        for (int r : TRIPLES.isEmpty() ? new int[0] : parse(TRIPLES)) {
            l63.inputs.add(new Input("x triple r=" + r, new int[] { 0 }, parse(DELAY_SHINGLES), new String[] { "x" },
                    new int[][] { { 0 } }, r, false));
        }
        all.add(l63);
        for (double forcing : new double[] { 5, 6.9, 10 }) {
            Setup l96 = new Setup("l96-"
                    + ((forcing == Math.rint(forcing)) ? String.valueOf((int) forcing) : String.valueOf(forcing)),
                    forcing, horizon(16), "slow", range(9));
            l96.inputs.add(new Input("slow", range(9), shingles("slow", 1, 2, 4, 8, 16), new String[] { "slow" },
                    new int[][] { range(9) }));
            l96.inputs.add(new Input("full", range(81), shingles("full", 1), new String[] { "slow" },
                    new int[][] { range(9) }));
            int[] means = new int[18];
            for (int i = 0; i < 18; i++) {
                means[i] = (i < 9) ? i : -1;
            }
            l96.inputs.add(new Input("slow+fast means", means, shingles("slow+fast means", 1, 8),
                    new String[] { "slow" }, new int[][] { range(9) }));
            all.add(l96);
        }
        List<Setup> chosen = new ArrayList<>();
        for (Setup s : all) {
            if (which.equals("all") || which.equals(s.name)) {
                chosen.add(s);
            }
        }
        checkArgument(!chosen.isEmpty(), "no system named " + which);
        return chosen;
    }

    // the block of an input at one state: slow and full coordinates as they are,
    // a fast block mean as the mean of the 8 fast variables of slow site k, laid
    // out at K + j K + k
    // the block of an input at time t: block(input, observed[t]), or x(t),
    // x(t - r), x(t - 2r), as they are or as delay modes
    static double[] blockAt(Input input, double[][] observed, int t) {
        if (input.delay == 0) {
            return block(input, observed[t]);
        }
        return triple(observed, input.coordinates[0], t, input.delay, input.rotated);
    }

    static double[] triple(double[][] observed, int c, int t, int r, boolean rotated) {
        double a = observed[t][c], b = observed[Math.max(0, t - r)][c], d = observed[Math.max(0, t - 2 * r)][c];
        if (!rotated) {
            return new double[] { a, b, d };
        }
        double[] m = new double[DelayModes.WIDTH];
        DelayModes.modes(a, b, d, m, 0);
        return m;
    }

    // the warm-up block nearest a query by Euclidean distance
    static int nearest(double[][] blocks, int from, double[] q) {
        int best = -1;
        double distance = Double.POSITIVE_INFINITY;
        for (int j = from; j < blocks.length; j++) {
            double e = 0;
            for (int i = 0; i < q.length; i++) {
                e += (blocks[j][i] - q[i]) * (blocks[j][i] - q[i]);
            }
            if (e < distance) {
                distance = e;
                best = j;
            }
        }
        return best;
    }

    // x(t + h) from a forecast block of x(t), x(t - r), x(t - 2r), as they are or
    // as modes
    static double currentOf(Input input, double[] forecast, int offset) {
        return input.rotated ? DelayModes.current(forecast, offset) : forecast[offset];
    }

    static double laggedOf(Input input, double[] forecast, int offset) {
        return input.rotated ? DelayModes.lagged(forecast, offset) : forecast[offset + 1];
    }

    static double[] block(Input input, double[] state) {
        double[] b = new double[input.coordinates.length];
        for (int i = 0; i < b.length; i++) {
            int c = input.coordinates[i];
            if (c >= 0) {
                b[i] = state[c];
            } else {
                int k = i - 9;
                double sum = 0;
                for (int j = 0; j < 8; j++) {
                    sum += state[9 + j * 9 + k];
                }
                b[i] = sum / 8;
            }
        }
        return b;
    }

    /** Sums of the error norms per lead, and how many origins. */
    static final class Errors {
        final double[][] sum; // [norm][lead - 1]
        long origins;

        Errors(int horizon) {
            sum = new double[NORMS.length][horizon];
        }

        // forecast[h * width + c] for the block's coordinates `at`, against the
        // states after the origin
        void add(double[] forecast, int width, int[] at, int[] stateAt, double[][] states, int origin, int horizon) {
            for (int h = 0; h < horizon; h++) {
                double[] actual = states[origin + h + 1];
                double l1 = 0, l2 = 0, linf = 0;
                for (int i = 0; i < at.length; i++) {
                    double e = Math.abs(forecast[h * width + at[i]] - actual[stateAt[i]]);
                    l1 += e;
                    l2 += e * e;
                    linf = Math.max(linf, e);
                }
                sum[0][h] += l1;
                sum[1][h] += Math.sqrt(l2);
                sum[2][h] += linf;
            }
            origins++;
        }

        double mean(int norm, int h) {
            return (origins > 0) ? sum[norm][h] / origins : Double.NaN;
        }

        double meanOverLeads(int norm) {
            double s = 0;
            for (int h = 0; h < sum[norm].length; h++) {
                s += mean(norm, h);
            }
            return s / sum[norm].length;
        }
    }

    final List<Object[]> records = new ArrayList<>();
    final List<String> curves = new ArrayList<>();

    void record(String experiment, String stream, String row, String metric, double value) {
        records.add(new Object[] { experiment, stream, row, metric, value });
    }

    static int[] reported(int horizon) {
        List<Integer> leads = new ArrayList<>();
        for (int h = 1; h <= horizon; h = (horizon <= 8) ? h + 1 : 2 * h) {
            leads.add(h);
        }
        int[] out = new int[leads.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = leads.get(i);
        }
        return out;
    }

    void report(Setup s, String target, String row, Errors e) {
        String stream = s.name + " target " + target;
        for (int n = 0; n < NORMS.length; n++) {
            for (int h : reported(s.horizon)) {
                record("error", stream, row + ", h=" + h, NORMS[n], e.mean(n, h - 1));
            }
            record("error", stream, row + ", leads mean", NORMS[n], e.meanOverLeads(n));
        }
        for (int h = 1; h <= s.horizon; h++) {
            curves.add(String.format("%s,\"%s\",%d,%.6g,%.6g,%.6g", target, row, h, e.mean(0, h - 1), e.mean(1, h - 1),
                    e.mean(2, h - 1)));
        }
    }

    /** A forecaster of a stream of blocks: the KAF variants. */
    interface BlockForecaster {
        String name();

        void update(double[] block);

        boolean ready();

        void extrapolate(int h, double[] into);
    }

    static BlockForecaster of(KAFExtrapolator k) {
        return new BlockForecaster() {
            public String name() {
                return k.name();
            }

            public void update(double[] block) {
                k.update(block);
            }

            public boolean ready() {
                return k.ready();
            }

            public void extrapolate(int h, double[] into) {
                k.extrapolate(h, into);
            }
        };
    }

    /**
     * Naive KAF: at every origin a new Streaming Inference KAF, bandwidth and fit
     * from scratch, on the pairs of the latest window values only.
     */
    static final class NaiveKaf implements BlockForecaster {
        final int block, shingle, horizon, window, features, rank;
        final long seed;
        final double[][] last;
        long count;
        KAFExtrapolator fitted;

        NaiveKaf(int block, int shingle, int horizon, int window, int features, int rank, long seed) {
            checkArgument(window - shingle - horizon + 1 > 1, "the window is too short for KAF's pairs");
            this.block = block;
            this.shingle = shingle;
            this.horizon = horizon;
            this.window = window;
            this.features = features;
            this.rank = rank;
            this.seed = seed;
            this.last = new double[window][];
        }

        public String name() {
            return "Naive KAF";
        }

        public void update(double[] values) {
            last[(int) (count % window)] = values.clone();
            count++;
            fitted = null;
        }

        public boolean ready() {
            return count >= window;
        }

        public void extrapolate(int h, double[] into) {
            if (fitted == null) {
                int pairs = window - shingle - horizon + 1;
                fitted = new KAFExtrapolator("Naive KAF", block, shingle, horizon, features, rank, pairs, 0, true,
                        Double.NaN, false, Math.min(KAFExtrapolator.DEFAULT_WARMUP, pairs), seed);
                for (long i = count - window; i < count; i++) {
                    fitted.update(last[(int) (i % window)]);
                }
            }
            fitted.extrapolate(h, into);
        }
    }

    // Streaming Inference KAF on blocks: one pass over the first firstFit pairs,
    // one
    // fit, then fixed; the bandwidth by the median rule over the first min(256,
    // firstFit) pairs
    static KAFExtrapolator streamingInference(int block, int shingle, int horizon, int features, int rank, int firstFit,
            long seed) {
        return new KAFExtrapolator("Streaming Inference KAF", block, shingle, horizon, features, rank, firstFit, 0,
                true, Double.NaN, false, Math.min(KAFExtrapolator.DEFAULT_WARMUP, firstFit), seed);
    }

    // the forest and KAF forecasters on one input and shingle
    void trial(Setup s, Input input, int shingle, double[][] observed, double[][] states, int warm, int test,
            int stride, long seed) {
        int H = s.horizon, L = input.width(), r0 = input.delay;
        checkArgument(r0 == 0 || H >= r0, "the horizon must reach the delay");
        String config = input.name + " S=" + shingle;
        // the forest reads a block of more than one value, or two blocks; a shingle
        // of one block is read through the stored continuations alone (GM), as
        // masked completion has nothing to condition on
        int M = FILLS.length, R = RULES.length * M;
        EnergyCast[] models = new EnergyCast[(shingle > 1 || L > 1) ? M : 0];
        for (int m = 0; m < models.length; m++) {
            EnergyCast model = EnergyCast.build(
                    EnergyCast.builder().imputeConfig(ImputeConfig.of(FILLS[m])).dimensions(shingle * L)
                            .shingleSize(shingle).numberOfTrees(TREES).sampleSize(SAMPLE).randomSeed(seed)
                            .timeDecay(TIME_DECAY).forecastHorizon(H).transformMethod(TRANSFORM)
                            // EnergyCast's default, the sample size, held to the error handler's 1024
                            .errorHorizon(Math.min(1024, Math.max(SAMPLE, 2 * H))),
                    (shingle > 1) ? Rule.CORRECTED : Rule.PROBE);
            model.setBandwidthFraction(BANDWIDTH);
            model.setLocalTemperature(LOCAL_TEMPERATURE);
            model.setReadScoreEnergy(READ_SCORE_ENERGY);
            model.setCorrection(Context.ALIGNED);
            models[m] = model;
        }
        // the diagnostics read the first
        EnergyCast model = (models.length > 0) ? models[0] : null;
        // the pairs of the values seen by the first scored origin, t = warm: all of
        // their responses have arrived by then
        int firstFit = warm + 2 - shingle - H;
        checkArgument(firstFit > 1, "the warmup is too short for KAF's pairs");
        int features = KAFExtrapolator.featuresFor(firstFit), rank = Math.min(RANK, features);
        List<BlockForecaster> kafs = new ArrayList<>();
        if (KAF) {
            kafs.add(of(streamingInference(L, shingle, H, features, rank, firstFit, seed)));
            if (KAF_RECOMPUTE) {
                // with a question: every pair into the sketch, solved first at the first
                // question and then every cast.lorenzRefit steps (1)
                kafs.add(of((QUESTION > 0)
                        ? new KAFExtrapolator("Sketch-Recompute KAF", L, shingle, H, features, rank, firstFit, REFIT,
                                false, Double.NaN, false, Math.min(KAFExtrapolator.DEFAULT_WARMUP, firstFit), seed + 1)
                        : KAFExtrapolator.vector(false, L, shingle, H, features, rank, warm, REFIT, seed + 1)));
            }
            if (KAF_NAIVE) {
                kafs.add(new NaiveKaf(L, shingle, H, warm + 1, features, rank, seed + 2));
            }
        }
        BlockForecaster[] kaf = kafs.toArray(new BlockForecaster[0]);
        int nf = R + kaf.length;
        Errors[][] errors = new Errors[nf][input.targets.length];
        for (int f = 0; f < nf; f++) {
            for (int g = 0; g < input.targets.length; g++) {
                errors[f][g] = new Errors(H);
            }
        }
        Errors[] motion = { new Errors(H) };
        double leafMismatch = 0, leafEnergy = 0, gmFuture = 0, gmTemperature = 0, gmNow = 0, gmBefore = 0;
        long leafOrigins = 0, gmOrigins = 0;
        // for delay modes: the warm-up blocks in both representations, and how often
        // the nearest of them is the same block in both
        double[][] rawWarm = null, rotatedWarm = null;
        long same = 0, checked = 0;
        if (r0 > 0 && input.rotated) {
            rawWarm = new double[warm][];
            rotatedWarm = new double[warm][];
            for (int t = 0; t < warm; t++) {
                rawWarm[t] = triple(observed, input.coordinates[0], t, r0, false);
                rotatedWarm[t] = triple(observed, input.coordinates[0], t, r0, true);
            }
        }
        long updateNanos = 0, updates = 0;
        long[] forecastNanos = new long[nf];
        long[] fallbacks = new long[R];
        double[] forecast = new double[H * L], xs = new double[H];
        int end = warm + test;
        long nextProgress = System.nanoTime() + 30_000_000_000L;
        for (int t = 0; t < end; t++) {
            if ((t & 63) == 0 && System.nanoTime() - nextProgress >= 0) {
                System.out.printf("cast_lorenz | %s | %s | %s | %d/%d input blocks consumed%n",
                        Thread.currentThread().getName(), s.name, config, t, end);
                nextProgress = System.nanoTime() + 30_000_000_000L;
            }
            double[] b = blockAt(input, observed, t);
            for (EnergyCast cast : models) {
                long begin = System.nanoTime();
                cast.process(b, t);
                updateNanos += System.nanoTime() - begin;
                updates++;
            }
            for (BlockForecaster k : kaf) {
                k.update(b);
            }
            if (t < warm || (t - warm) % stride != 0) {
                continue;
            }
            if (rawWarm != null) {
                double[] q = triple(observed, input.coordinates[0], t, r0, false);
                int a = nearest(rawWarm, 2 * r0, q), c = nearest(rotatedWarm, 2 * r0, b);
                same += (a == c) ? 1 : 0;
                checked++;
            }
            for (int m = 0; m < models.length; m++) {
                EnergyCast cast = models[m];
                for (int r = 0; cast.getForest().isOutputReady() && r < RULES.length; r++) {
                    if (shingle == 1 && EnergyCast.masks(RULES[r]) || r == 4 && READ != Context.OBSERVED
                            || m > 0 && !EnergyCast.masks(RULES[r])) {
                        continue;
                    }
                    int f = m * RULES.length + r;
                    long start = System.nanoTime();
                    TimedRangeVector v = cast.forecast(RULES[r], H, CONTEXTS[r], 1.0);
                    forecastNanos[f] += System.nanoTime() - start;
                    if (cast.lastForecastFellBack()) {
                        fallbacks[f]++;
                    }
                    for (int i = 0; i < H * L; i++) {
                        forecast[i] = v.rangeVector.values[i];
                    }
                    scoreBlocks(input, errors[f], forecast, L, states, t, H, xs);
                    if (DIAGNOSTICS && m == 0 && r == 1) {
                        // the leaves IMC's first completion settles on: the shingle shifted
                        // a block, the newest block missing
                        float[] p = model.getPreprocessor().getLastShingledPoint();
                        int d = p.length;
                        float[] q = new float[d];
                        System.arraycopy(p, L, q, 0, d - L);
                        int[] missing = new int[L];
                        for (int c = 0; c < L; c++) {
                            missing[c] = d - L + c;
                        }
                        double[] leaf = model.getForest().getConditionalFieldDistances(q, missing, 1.0);
                        if (leaf.length > 0) {
                            java.util.Arrays.sort(leaf);
                            leafMismatch += leaf[leaf.length / 2];
                            double[] energy = model.getForest().getConditionalFieldEnergies(q, missing, 1.0);
                            java.util.Arrays.sort(energy);
                            leafEnergy += energy[energy.length / 2];
                            leafOrigins++;
                        }
                    }
                    if (DIAGNOSTICS && m == 0 && r == 2 && !(r0 > 0 && input.rotated)) {
                        float[] within = model.getLastWithinSpread(), between = model.getLastBetweenSpread();
                        if (within != null && between != null) {
                            gmFuture += Math.sqrt(within[0] * within[0] + between[0] * between[0]);
                            gmTemperature += model.getLastTemperature();
                            if (r0 == 1 && !input.rotated) {
                                int c = input.coordinates[0];
                                double e1 = forecast[1] - observed[t][c],
                                        e2 = forecast[2] - observed[Math.max(0, t - r0)][c];
                                gmNow += Math.sqrt(within[1] * within[1] + between[1] * between[1] + e1 * e1);
                                gmBefore += Math.sqrt(within[2] * within[2] + between[2] * between[2] + e2 * e2);
                            }
                            gmOrigins++;
                        }
                    }
                    if (m == 0 && r0 > 0 && RULES[r] == Rule.PROBE) {
                        // x(t) plus the mean of x(i + h) - x(i) over the contexts read, x(i)
                        // the middle value of each context's continuation at lead r
                        double now = observed[t][input.coordinates[0]];
                        double contexts = laggedOf(input, forecast, (r0 - 1) * L);
                        for (int h = 0; h < H; h++) {
                            xs[h] = now + currentOf(input, forecast, h * L) - contexts;
                        }
                        score(X_ONLY, motion, xs, 1, states, t, H);
                    }
                }
            }
            for (int k = 0; k < kaf.length; k++) {
                if (!kaf[k].ready()) {
                    continue;
                }
                long start = System.nanoTime();
                kaf[k].extrapolate(H, forecast);
                forecastNanos[R + k] += System.nanoTime() - start;
                scoreBlocks(input, errors[R + k], forecast, L, states, t, H, xs);
            }
        }
        for (int f = 0; f < nf; f++) {
            if (f < R && (model == null || errors[f][0].origins == 0)) {
                continue;
            }
            // with more than one fill, a rule that reads one is named with it
            String name = (f >= R) ? kaf[f - R].name()
                    : RULE_NAMES[f % RULES.length]
                            + ((M > 1 && EnergyCast.masks(RULES[f % RULES.length])) ? " " + FILLS[f / RULES.length]
                                    : "");
            for (int g = 0; g < input.targets.length; g++) {
                report(s, input.targets[g], name + " [" + config + "]", errors[f][g]);
            }
            if (f < RULES.length && RULES[f] == Rule.PROBE && r0 > 0) {
                report(s, "x", name + " motion [" + config + "]", motion[0]);
            }
            long calls = errors[f][0].origins;
            record("cost", s.name, name + " [" + config + "]", "forecast ms",
                    (calls > 0) ? forecastNanos[f] / 1e6 / calls : Double.NaN);
            record("count", s.name, name + " [" + config + "]", "origins scored", calls);
            if (f < R && !EnergyCast.masks(RULES[f % RULES.length])) {
                record("fallback", s.name, name + " [" + config + "]", "share answered by IMC",
                        fallbacks[f] / (double) calls);
            }
        }
        if (model != null) {
            record("cost", s.name, "forest [" + config + "]", "update us", updateNanos / 1e3 / Math.max(1, updates));
        }
        String row = "[" + config + "]";
        if (leafOrigins > 0) {
            record("diagnostic", s.name, "IMC " + row, "leaf mismatch, median over trees", leafMismatch / leafOrigins);
            record("diagnostic", s.name, "IMC " + row, "tree energy, median over trees", leafEnergy / leafOrigins);
        }
        if (gmOrigins > 0) {
            record("diagnostic", s.name, "GM " + row, "sd of x(i+1) averaged", gmFuture / gmOrigins);
            record("diagnostic", s.name, "GM " + row, "temperature", gmTemperature / gmOrigins);
            if (r0 == 1 && !input.rotated) {
                record("diagnostic", s.name, "GM " + row, "rms x(i) - x(t)", gmNow / gmOrigins);
                record("diagnostic", s.name, "GM " + row, "rms x(i-1) - x(t-1)", gmBefore / gmOrigins);
            }
        }
        if (checked > 0) {
            record("check", s.name, "[" + config + "]", "same nearest warm-up block, as they are and rotated",
                    (double) same / checked);
        }
    }

    // a forecast of blocks scored: as it is, or for delay modes as the forecast of
    // x that their inverse rotation gives
    static void scoreBlocks(Input input, Errors[] errors, double[] forecast, int L, double[][] states, int t, int H,
            double[] xs) {
        if (input.delay == 0) {
            score(input, errors, forecast, L, states, t, H);
            return;
        }
        for (int h = 0; h < H; h++) {
            xs[h] = currentOf(input, forecast, h * L);
        }
        score(X_ONLY, errors, xs, 1, states, t, H);
    }

    static void score(Input input, Errors[] errors, double[] forecast, int L, double[][] states, int t, int H) {
        for (int g = 0; g < input.targets.length; g++) {
            int[] at = input.targetAt[g];
            int[] stateAt = new int[at.length];
            for (int i = 0; i < at.length; i++) {
                stateAt[i] = input.coordinates[at[i]];
            }
            errors[g].add(forecast, L, at, stateAt, states, t, H);
        }
    }

    // the classical forecasters, each target coordinate alone
    void classical(Setup s, double[][] observed, double[][] states, int warm, int test, int stride) {
        int H = s.horizon, C = s.classicalCoordinates.length;
        // the classical target over all its coordinates; for Lorenz '63 on xyz also x
        // alone
        boolean alsoX = Double.isNaN(s.forcing) && C > 1;
        String[] targets = alsoX ? new String[] { "x", s.classicalTarget } : new String[] { s.classicalTarget };
        int[][] targetAt = alsoX ? new int[][] { { 0 }, range(C) } : new int[][] { range(C) };
        int[][] stateAt = new int[targets.length][];
        for (int g = 0; g < targets.length; g++) {
            stateAt[g] = new int[targetAt[g].length];
            for (int i = 0; i < targetAt[g].length; i++) {
                stateAt[g][i] = s.classicalCoordinates[targetAt[g][i]];
            }
        }
        Errors[][] errors = new Errors[CLASSICAL.length][targets.length];
        for (int f = 0; f < CLASSICAL.length; f++) {
            for (int g = 0; g < targets.length; g++) {
                errors[f][g] = new Errors(H);
            }
        }
        LinearAutoregression[] ar = new LinearAutoregression[C];
        double[] mean = new double[C];
        for (int c = 0; c < C; c++) {
            ar[c] = new LinearAutoregression(AR_ORDER, warm + 1, REFIT);
        }
        double[] path = new double[H], forecast = new double[H * C];
        for (int t = 0; t < warm + test; t++) {
            for (int c = 0; c < C; c++) {
                double v = observed[t][s.classicalCoordinates[c]];
                ar[c].update(v);
                if (t <= warm) {
                    // the values seen by the first scored origin
                    mean[c] += v / (warm + 1);
                }
            }
            if (t < warm || (t - warm) % stride != 0) {
                continue;
            }
            for (int f = 0; f < CLASSICAL.length; f++) {
                boolean ready = true;
                for (int c = 0; c < C && ready; c++) {
                    if (f == 3) {
                        // the quadratic through the last three values
                        int k = s.classicalCoordinates[c];
                        double x0 = observed[t][k], x1 = observed[t - 1][k], x2 = observed[t - 2][k];
                        for (int h = 1; h <= H; h++) {
                            forecast[(h - 1) * C + c] = x0 * (h + 1) * (h + 2) / 2.0 - x1 * h * (h + 2)
                                    + x2 * h * (h + 1) / 2.0;
                        }
                        continue;
                    }
                    if (f == 2 && !ar[c].ready()) {
                        ready = false;
                        continue;
                    }
                    if (f == 2) {
                        ar[c].extrapolate(H, path);
                    }
                    for (int h = 0; h < H; h++) {
                        forecast[h * C + c] = (f == 0) ? observed[t][s.classicalCoordinates[c]]
                                : (f == 1) ? mean[c] : path[h];
                    }
                }
                if (ready) {
                    for (int g = 0; g < targets.length; g++) {
                        errors[f][g].add(forecast, C, targetAt[g], stateAt[g], states, t, H);
                    }
                }
            }
        }
        for (int f = 0; f < CLASSICAL.length; f++) {
            for (int g = 0; g < targets.length; g++) {
                report(s, targets[g], CLASSICAL[f] + " [" + s.classicalTarget + ", each alone]", errors[f][g]);
            }
            record("count", s.name, CLASSICAL[f] + " [" + s.classicalTarget + ", each alone]", "origins scored",
                    errors[f][0].origins);
        }
        if (BRANCHES && Double.isNaN(s.forcing)) {
            branches(s, observed, warm, test, stride);
        }
    }

    // the branch test: at every scored origin, the warm-up histories whose last v
    // values of x (v = 2, 3) are all within d of the origin's, and the standard
    // deviation of their x one and four steps later
    void branches(Setup s, double[][] observed, int warm, int test, int stride) {
        int D = BRANCH_DISTANCES.length, far = 4;
        for (int v = 2; v <= 3; v++) {
            double[] spread1 = new double[D], spread4 = new double[D];
            long[] with = new long[D];
            long origins = 0;
            double[] sum1 = new double[D], squares1 = new double[D], sum4 = new double[D], squares4 = new double[D];
            long[] n = new long[D];
            for (int t = warm; t < warm + test; t += stride) {
                origins++;
                java.util.Arrays.fill(sum1, 0);
                java.util.Arrays.fill(squares1, 0);
                java.util.Arrays.fill(sum4, 0);
                java.util.Arrays.fill(squares4, 0);
                java.util.Arrays.fill(n, 0);
                for (int j = v - 1; j + far < warm; j++) {
                    double m = 0;
                    for (int k = 0; k < v; k++) {
                        m = Math.max(m, Math.abs(observed[j - k][0] - observed[t - k][0]));
                    }
                    for (int i = 0; i < D; i++) {
                        if (m <= BRANCH_DISTANCES[i]) {
                            double y1 = observed[j + 1][0], y4 = observed[j + far][0];
                            n[i]++;
                            sum1[i] += y1;
                            squares1[i] += y1 * y1;
                            sum4[i] += y4;
                            squares4[i] += y4 * y4;
                        }
                    }
                }
                for (int i = 0; i < D; i++) {
                    if (n[i] >= 2) {
                        double m1 = sum1[i] / n[i], m4 = sum4[i] / n[i];
                        spread1[i] += Math.sqrt(Math.max(0, squares1[i] / n[i] - m1 * m1));
                        spread4[i] += Math.sqrt(Math.max(0, squares4[i] / n[i] - m4 * m4));
                        with[i]++;
                    }
                }
            }
            for (int i = 0; i < D; i++) {
                String row = "x, " + v + " visible values, within " + BRANCH_DISTANCES[i];
                record("branches", s.name, row, "sd of x 1 step on", (with[i] > 0) ? spread1[i] / with[i] : Double.NaN);
                record("branches", s.name, row, "sd of x 4 steps on",
                        (with[i] > 0) ? spread4[i] / with[i] : Double.NaN);
                record("branches", s.name, row, "origins with two or more", (double) with[i] / Math.max(1, origins));
            }
        }
    }

    private static List<String> trialNames(Setup s) {
        List<String> names = new ArrayList<>();
        names.add("classical");
        for (Input input : s.inputs) {
            for (int shingle : input.shingles) {
                names.add(input.name + " S=" + shingle);
            }
        }
        return names;
    }

    void run(String[] args) throws Exception {
        ProcessHandle process = ProcessHandle.current();
        String launch = process.info().commandLine()
                .orElseGet(() -> System.getProperty("sun.java.command", "cast_lorenz"));
        System.out.printf("cast_lorenz | launch | pid=%d | %s%n", process.pid(), launch);
        String which = args.length > 0 ? args[0] : "all";
        int seeds = Integer.getInteger("cast.seeds", (QUESTION > 0) ? 10 : 3);
        int first = Integer.getInteger("cast.firstSeed", 1);
        int threads = Integer.getInteger("cast.threads", Runtime.getRuntime().availableProcessors());
        if (QUESTION > 0) {
            checkArgument(
                    System.getProperty("cast.lorenzWarm") == null && System.getProperty("cast.lorenzTest") == null
                            && System.getProperty("cast.lorenzStride") == null,
                    "cast.lorenzQuestion sets the warmup, the test and the stride");
            checkArgument(QUESTION > 2, "the question needs more than 2 values");
            checkArgument(SAMPLE >= QUESTION, "with a question the forest's sample must hold every value given");
        }
        // with a question the only scored origin is t = warm, when values 0 .. warm
        // have been seen
        int warm = (QUESTION > 0) ? QUESTION - 1 : Integer.getInteger("cast.lorenzWarm", 10000);
        int test = (QUESTION > 0) ? QUESTIONS : Integer.getInteger("cast.lorenzTest", 20000);
        int stride = (QUESTION > 0) ? 1 : Integer.getInteger("cast.lorenzStride", 10);
        List<Setup> chosen = new ArrayList<>();
        for (Setup system : setups(which)) {
            for (Noise level : NOISES) {
                chosen.add(system.withNoise(level));
            }
        }
        String tag = System.getProperty("cast.tag", "lorenz_" + which);
        File dir = new File(System.getProperty("cast.out", "cast_runs"), tag);
        checkArgument(dir.isDirectory() || dir.mkdirs(), "cannot create " + dir);
        try (PrintStream header = new PrintStream(new File(dir, "run.txt"))) {
            header.printf("pid %d%nlaunch %s%n", process.pid(), launch);
            header.printf(
                    "cast_lorenz %s%nargs %s%nseeds %d..%d, threads %d, warmup %d, test %d, every %d-th origin,"
                            + " step %.2f, forest %d trees of %d, time decay %.3g, java %s, started %s%n",
                    tag, String.join(" ", args), first, first + seeds - 1, threads, warm, test, stride, DT * EVERY,
                    TREES, SAMPLE, TIME_DECAY, System.getProperty("java.version"), java.time.Instant.now());
            header.printf("probes: horizon %s, shingles %s, observed every %d integration steps, spikes %s,"
                    + " transform %s, delay modes %s, Laplace noise levels (ratios of each coordinate's deviation) %s%n",
                    (HORIZON > 0) ? String.valueOf(HORIZON) : "default", SHINGLES.isEmpty() ? "default" : SHINGLES,
                    EVERY, SPIKES.isEmpty() ? "none" : SPIKES + " in each block of " + RATE, TRANSFORM,
                    (DELAYS.isEmpty() ? "none" : "r = " + DELAYS)
                            + (TRIPLES.isEmpty() ? "" : ", unrotated triples r = " + TRIPLES)
                            + (LOCAL_TEMPERATURE ? ", GM at the local temperature" : "") + ", delay shingles "
                            + DELAY_SHINGLES + ", context " + READ + ", score energy read " + READ_SCORE_ENERGY,
                    java.util.Arrays.stream(NOISES).map(n -> n.label)
                            .collect(java.util.stream.Collectors.joining(", ", "[", "]"))
                            + " (laplace:f and gauss:f, f of each coordinate's variance; a bare number,"
                            + " Laplace, a ratio of standard deviations), " + STREAMS + " noise streams per seed"
                            + ", fills " + java.util.Arrays.toString(FILLS) + ", classical on "
                            + (CLASSICAL_XYZ ? "xyz" : "x"));
            if (QUESTION > 0) {
                header.printf(
                        "question: the first %d values (0 .. %d) given, then %d questions, one value revealed"
                                + " between them; each a forecast of the next %s; AR refit every %d values%n",
                        QUESTION, QUESTION - 1, QUESTIONS, (HORIZON > 0) ? String.valueOf(HORIZON) : "horizon", REFIT);
            }
        }
        PrintStream csv = new PrintStream(new java.io.FileOutputStream(new File(dir, "results.csv")), true);
        PrintStream detail = new PrintStream(new java.io.FileOutputStream(new File(dir, "detail.txt")), true);
        csv.println("experiment,stream,seed,forecaster,metric,value");
        ExecutorService pool = Executors.newFixedThreadPool(Math.max(1, threads));
        List<Future<CastLorenz>> done = new ArrayList<>();
        List<String> selected = ONLY.isEmpty() ? List.of() : java.util.Arrays.asList(ONLY.split(","));
        int trials = 0;
        for (Setup s : chosen) {
            for (String name : trialNames(s)) {
                if (selected.isEmpty() || selected.contains(name)) {
                    trials += seeds * STREAMS;
                }
            }
        }
        AtomicInteger finished = new AtomicInteger(), failures = new AtomicInteger(), started = new AtomicInteger();
        boolean saveStreams = Boolean.getBoolean("cast.lorenzSaveStreams");
        int total = trials;
        List<PrintStream> curveFiles = new ArrayList<>();
        try {
            for (Setup s : chosen) {
                PrintStream curve = new PrintStream(
                        new java.io.FileOutputStream(new File(dir, "lorenz_" + s.name.replace(' ', '_') + ".csv")),
                        true);
                curve.println("target,forecaster,lead,L1,L2,Linf");
                curveFiles.add(curve);
                for (int k = first; k < first + seeds; k++) {
                    int seed = k;
                    // the states of one seed, shared read-only by its trials
                    long generationStart = System.nanoTime();
                    System.out.printf("cast_lorenz %s | %s | seed %d | generate start%n", tag, s.name, seed);
                    double[][] states = s.generate(warm + test + s.horizon + 1, seed);
                    System.out.printf("cast_lorenz %s | %s | seed %d | generate done | %.2f s%n", tag, s.name, seed,
                            (System.nanoTime() - generationStart) / 1e9);
                    if (saveStreams) {
                        saveStream(new File(dir, s.name.replace(' ', '_') + "_clean_seed" + seed + ".csv"), states);
                    }
                    for (int draw = 0; draw < STREAMS; draw++) {
                        final boolean firstSeed = (k == first) && draw == 0;
                        // a stream: its id, its noise seed and the seed offset of its forests and KAF
                        final int id = (STREAMS == 1) ? seed : seed * 1000 + draw;
                        final long noiseSeed = (STREAMS == 1) ? 29 + seed : 29 + seed * 1000L + draw;
                        final long offset = draw * 1000000L;
                        // the same trajectory at every noise level; the noise's deviation from the
                        // values given (with a question) or the warmup
                        double[][] observed = observed(states, warm, (QUESTION > 0) ? QUESTION : warm, seed, noiseSeed,
                                s.noise);
                        List<String> names = trialNames(s);
                        for (int j = 0; j < names.size(); j++) {
                            final String name = names.get(j);
                            if (!selected.isEmpty() && !selected.contains(name)) {
                                continue;
                            }
                            final Input input = (j == 0) ? null : inputOf(s, j);
                            final int shingle = (j == 0) ? 0 : shingleOf(s, j);
                            done.add(pool.submit(() -> {
                                long start = System.nanoTime();
                                System.out.printf(
                                        "cast_lorenz %s | %s | %s | seed %d | started %s | %s"
                                                + " | %d started, %d done/%d%n",
                                        tag, s.name, name, id, java.time.LocalTime.now().withNano(0),
                                        Thread.currentThread().getName(), started.incrementAndGet(), finished.get(),
                                        total);
                                CastLorenz part = new CastLorenz();
                                ByteArrayOutputStream text = new ByteArrayOutputStream();
                                String status = "ok";
                                try (PrintStream out = new PrintStream(text)) {
                                    try {
                                        if (input == null) {
                                            part.classical(s, observed, states, warm, test, stride);
                                        } else {
                                            part.trial(s, input, shingle, observed, states, warm, test, stride,
                                                    seed * 1000L + shingle + offset);
                                        }
                                    } catch (RuntimeException | Error e) {
                                        StringWriter w = new StringWriter();
                                        e.printStackTrace(new PrintWriter(w));
                                        out.printf("%s %s seed %d failed:%n%s%n", s.name, name, id, w);
                                        status = "failed: " + e;
                                        failures.incrementAndGet();
                                        part.records.clear();
                                        part.curves.clear();
                                    }
                                }
                                synchronized (csv) {
                                    for (Object[] r : part.records) {
                                        double v = ((Number) r[4]).doubleValue();
                                        if (Double.isFinite(v)) {
                                            csv.printf("%s,%s,%d,\"%s\",\"%s\",%.6g%n", r[0], r[1], id, r[2], r[3], v);
                                        }
                                    }
                                    if (firstSeed) {
                                        for (String line : part.curves) {
                                            curve.println(line);
                                        }
                                    }
                                    detail.print(text.toString());
                                }
                                System.out.printf("cast_lorenz %s | %s | %s | seed %d | %.0f s | %s | %d/%d%n", tag,
                                        s.name, name, id, (System.nanoTime() - start) / 1e9, status,
                                        finished.incrementAndGet(), total);
                                return part;
                            }));
                        }
                    }
                }
            }
        } finally {
            pool.shutdown();
        }
        checkArgument(!done.isEmpty(), "no trial selected");
        List<Object[]> all = new ArrayList<>();
        for (Future<CastLorenz> f : done) {
            for (Object[] r : f.get().records) {
                all.add(new Object[] { r[0], r[1], r[2], r[3], ((Number) r[4]).doubleValue() });
            }
        }
        csv.close();
        detail.close();
        for (PrintStream c : curveFiles) {
            c.close();
        }
        if (failures.get() > 0) {
            throw new IllegalStateException(failures.get() + " trials failed; see " + new File(dir, "detail.txt"));
        }
        try (PrintStream summary = new PrintStream(new File(dir, "summary.txt"))) {
            summarize(all, seeds * STREAMS, summary);
        }
        System.out.printf("cast_lorenz %s | done | %s%n", tag, dir);
    }

    // the mean and the standard deviation over the seeds of every metric, per
    // experiment, stream and forecaster
    static void summarize(List<Object[]> all, int seeds, PrintStream out) throws Exception {
        Map<String, Map<String, Map<String, List<Double>>>> tables = new LinkedHashMap<>();
        Map<String, List<String>> metricsOf = new LinkedHashMap<>();
        for (Object[] r : all) {
            String table = r[0] + ": " + r[1];
            tables.computeIfAbsent(table, x -> new LinkedHashMap<>())
                    .computeIfAbsent((String) r[2], x -> new LinkedHashMap<>())
                    .computeIfAbsent((String) r[3], x -> new ArrayList<>()).add((double) r[4]);
            List<String> metrics = metricsOf.computeIfAbsent(table, x -> new ArrayList<>());
            if (!metrics.contains((String) r[3])) {
                metrics.add((String) r[3]);
            }
        }
        for (Map.Entry<String, Map<String, Map<String, List<Double>>>> table : tables.entrySet()) {
            List<String> metrics = metricsOf.get(table.getKey());
            out.printf("%n%s, mean and standard deviation over %d seeds%n%-44s", table.getKey(), seeds, "forecaster");
            for (String metric : metrics) {
                out.printf(" %17s", metric);
            }
            out.println();
            for (Map.Entry<String, Map<String, List<Double>>> row : table.getValue().entrySet()) {
                out.printf("%-44s", row.getKey());
                for (String metric : metrics) {
                    List<Double> v = row.getValue().get(metric);
                    double sum = 0, squares = 0;
                    int c = 0;
                    for (double x : (v == null) ? new ArrayList<Double>() : v) {
                        if (Double.isFinite(x)) {
                            sum += x;
                            squares += x * x;
                            c++;
                        }
                    }
                    double mean = sum / Math.max(1, c);
                    double sd = (c > 1) ? Math.sqrt(Math.max(0, (squares - c * mean * mean) / (c - 1))) : Double.NaN;
                    out.printf(" %17s", (c == 0) ? "-" : String.format("%.4f +- %.4f", mean, sd));
                }
                out.println();
            }
        }
    }

    private static void saveStream(File file, double[][] states) throws java.io.IOException {
        try (java.io.BufferedWriter out = java.nio.file.Files.newBufferedWriter(file.toPath())) {
            for (double[] row : states) {
                out.write(Double.toString(row[0]));
                for (int i = 1; i < row.length; i++) {
                    out.write(',');
                    out.write(Double.toString(row[i]));
                }
                out.newLine();
            }
        }
    }

    // the j-th trial of a setup, from 1, in the order of its inputs and shingles
    static Input inputOf(Setup s, int j) {
        int k = 1;
        for (Input input : s.inputs) {
            for (int shingle : input.shingles) {
                if (k++ == j) {
                    return input;
                }
            }
        }
        throw new IllegalArgumentException("no trial " + j);
    }

    static int shingleOf(Setup s, int j) {
        int k = 1;
        for (Input input : s.inputs) {
            for (int shingle : input.shingles) {
                if (k++ == j) {
                    return shingle;
                }
            }
        }
        throw new IllegalArgumentException("no trial " + j);
    }
}
