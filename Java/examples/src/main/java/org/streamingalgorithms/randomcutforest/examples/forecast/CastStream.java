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

import java.io.File;
import java.io.FileOutputStream;
import java.io.PrintStream;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.TreeSet;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.LongToDoubleFunction;

import org.streamingalgorithms.randomcutforest.config.TransformMethod;
import org.streamingalgorithms.randomcutforest.examples.Example;
import org.streamingalgorithms.randomcutforest.imputation.ImputeConfig;
import org.streamingalgorithms.randomcutforest.parkservices.EnergyCast;
import org.streamingalgorithms.randomcutforest.parkservices.EnergyCast.Context;
import org.streamingalgorithms.randomcutforest.parkservices.EnergyCast.Rule;
import org.streamingalgorithms.randomcutforest.parkservices.ForecastDescriptor;
import org.streamingalgorithms.randomcutforest.parkservices.LaggedEnergyCast;
import org.streamingalgorithms.randomcutforest.parkservices.calibration.ErrorHandler;
import org.streamingalgorithms.randomcutforest.parkservices.calibration.ExtrapolatorCorrector;
import org.streamingalgorithms.randomcutforest.parkservices.classical.AirlineModel;
import org.streamingalgorithms.randomcutforest.parkservices.classical.Extrapolator;
import org.streamingalgorithms.randomcutforest.parkservices.classical.HoltWinters;
import org.streamingalgorithms.randomcutforest.parkservices.classical.KAFExtrapolator;
import org.streamingalgorithms.randomcutforest.parkservices.classical.LinearAutoregression;
import org.streamingalgorithms.randomcutforest.parkservices.classical.Lorenz63;
import org.streamingalgorithms.randomcutforest.parkservices.classical.NaiveKAF;
import org.streamingalgorithms.randomcutforest.parkservices.classical.OdeSystem;
import org.streamingalgorithms.randomcutforest.parkservices.classical.ProphetForm;
import org.streamingalgorithms.randomcutforest.parkservices.classical.SeasonalNaive;
import org.streamingalgorithms.randomcutforest.parkservices.classical.SeasonalStream;
import org.streamingalgorithms.randomcutforest.parkservices.classical.Trajectory;
import org.streamingalgorithms.randomcutforest.parkservices.classical.TwoScaleLorenz96;
import org.streamingalgorithms.randomcutforest.parkservices.config.Calibration;
import org.streamingalgorithms.randomcutforest.returntypes.RangeVector;
import org.streamingalgorithms.randomcutforest.tree.ContextTree;
import org.streamingalgorithms.randomcutforest.tree.RandomCutTree;
import org.streamingalgorithms.randomcutforest.tree.TreeReferenceSums;

/**
 * One streaming protocol for every forecaster, and every forecasting table and
 * figure of the paper.
 *
 * <p>
 * <b>The protocol.</b> A stream of blocks (one value, or several coordinates of
 * a state) is observed one block at a time. Every forecaster sees the same
 * observed blocks, in the same order, and nothing else. After the first W
 * blocks (cast.warm) it is asked one question: the next H blocks
 * (cast.horizon). Then it is shown the next cast.stride blocks and asked again,
 * cast.questions times. Every forecaster must answer every question; the run
 * fails otherwise. Every error is against the clean stream. A forecaster is
 * fitted only on blocks it has been shown: a training pair (a shingle and the H
 * blocks after it) enters only once all its blocks have arrived.
 *
 * <p>
 * <b>Changes</b> (cast.noise, a comma list): every level runs on the same clean
 * stream, in lockstep, in one trial, so that a change can be compared with the
 * clean run origin by origin; a level that needs that comparison (spikes,
 * marks, single) needs 0 first. 0, clean; laplace-var:f and gauss-var:f, noise
 * of variance f times each coordinate's variance over the first W clean blocks;
 * laplace-scale:b, Laplace noise of scale b (variance 2 b^2); spikes:R:S, one
 * spike per block of R steps at a uniform position, from half way through the
 * first W blocks, of size S (+S positive, -S negative, S either sign);
 * marks:R:S, the same spikes in the stored continuations alone: the forecasters
 * are fed the clean stream, and every forest reads each mark that arrived at a
 * spike's time with the spike added (EnergyCast.setMarkPerturbation; one value
 * per block, no transform); single:F:G:S, isolated spikes of alternating sign
 * (+S first), one every G steps from step F at a uniform phase within a season,
 * while three seasons and a horizon follow. Seeds, for seed k and draw d: the
 * synthetic streams as the paper's runs drew them (periodic and monthly
 * Random(10 + k); sine, rule and shift Random(b + 100 (k - 1)), b = 1, 2, 3),
 * the Lorenz trajectories from Random(k); spikes and marks Random(12 + k + 1000
 * d), single spikes' phases Random(11 + k + 1000 d), laplace-scale Random(13 +
 * k + 1000 d) as the difference of two exponentials, the variance kinds
 * Random(29 + 1000 k + d); the forests 16 + k + 1000 d; the KAF features 20 + k
 * + 1000 d. With d = 0 these are the seeds of the paper's earlier runners.
 *
 * <p>
 * <b>Streams</b> (the argument): periodic (10 + 5 sin(2 pi t / 24) + 2 sin(4 pi
 * t / 24 + 1) + N(0, 1), season 24), monthly (the same shape over calendar
 * months of 28 to 31 days, declared season 30), taxi (NAB nyc_taxi,
 * half-hourly, season 48, file cast.taxi), sine (10 sin(2 pi t / 60) + N(0,
 * 1)), rule (the next value is 2.5 sin(1.3 x[t-1] - 0.7 x[t-3]) + 0.5 x[t-2]
 * with probability 0.6, else uniform on [-3, 3]), shift (0.002 t + 5 sin(2 pi t
 * / 24) + N(0, 0.25), plus 8 from step 4000), l63 (Lorenz '63 in the shifted
 * coordinates of Giannakis et al., observed every 0.01; inputs x and xyz),
 * l96-5, l96-6.9 and l96-10 (two-scale Lorenz '96, the nine slow variables).
 * For Lorenz spacing runs, cast.spikeEvery sets the grid on which observation
 * spikes can occur, in integration steps. It must be a multiple of
 * cast.lorenzEvery. Use the same grid for both spacings. The single and spikes
 * schedule arguments are in integration steps. With cast.lorenzEvery = k a
 * Lorenz stream is observed every k DT: the trajectory is integrated on the
 * grid of DT for 1 + (cast.length - 1) k steps, additive noise is drawn on that
 * grid and the variance is calibrated over the first 1 + (cast.warm - 1) k
 * states. Every k-th (possibly corrupted) state is kept. Runs at different k
 * whose fine grids have the same length see the same clean state and the same
 * noise at every instant they share. cast.observations (l63 only, a comma list)
 * observes Lorenz '63 under one or more models, each a lane on every noise
 * level, in lockstep: "all" measures x, y and z, each with its own noise (the
 * default); a set of primary coordinates such as "x" or "xy" measures only
 * those, and forms the secondary ones from what is measured through the
 * equations of the shifted system, y = x + x'/sigma, z = -(y' + y)/x and x =
 * (z' + beta z + beta rho)/y, with every derivative a causal second-order
 * difference at the observation spacing (z is singular where x = 0, x where y =
 * 0); with ":sync" ("x:sync") the secondaries are instead the shifted system
 * driven by the primaries, integrated causally from the middle of their clean
 * range (by RK4 in steps of at most 0.0025, the primaries linear between
 * observations), which neither divides nor differences an observation (Pecora
 * and Carroll, 1990; z alone does not drive x and y to the solution, so a model
 * with :sync measures x or y); with ":noisy" ("x:noisy", "x:sync:noisy") each
 * secondary also carries its own noise of the level. A derived value outside
 * the coordinate's clean range over the first W blocks, widened by that range
 * on each side, or not finite, is clipped to it (the "derived" table gives the
 * share so clipped). Every model sees the same noise draw; a model other than
 * all labels its lanes "&lt;level&gt;/&lt;model&gt;". On a Lorenz stream spikes
 * and single spikes hit the measured coordinates alone (l63: x, y and z, or a
 * model's primaries; l96: the slow variables), spikes as one train per
 * coordinate, a single spike one coordinate in turn; a formed coordinate
 * carries a spike only through its primaries. The paired measures of a lane
 * count the spikes that can reach its input (its own measured coordinates, or
 * every primary once it reads a formed one) and compare it with the clean lane
 * of the same model. A spike size written as a multiple of sd
 * (spikes:200:+10sd, single:2000:400:5sd) is that multiple of each coordinate's
 * deviation over the first W clean blocks.
 *
 * <p>
 * <b>Forecasters</b>, all on the same shingle S (cast.shingle) where they read
 * one:
 * <ul>
 * <li>Each coordinate alone (cast.classical): persistence; the quadratic
 * through the last three values; AR(p) (p = cast.arOrder, S by default) fitted
 * by least squares on the last cast.window values every cast.refit steps,
 * iterated; and on a stream with a season, seasonal naive, Holt-Winters and
 * airline SARIMA (window and refit as AR) and the Prophet form (refit every
 * cast.prophetEvery steps).</li>
 * <li>KAF (cast.kaf), the paper's schedules, uncentered, every eigenpair kept,
 * the bandwidth by the median heuristic on the first min(256, n) pairs, one
 * feature seed: Streaming Inference KAF (one fit on the n pairs inside the
 * first W blocks, then fixed); Sketch-Recompute KAF (every pair into the
 * sketch, the weights solved again every cast.kafRefit steps); on a stream of
 * single values, Naive-Recompute KAF (the exact kernel matrix of the last
 * cast.kafFeatures pairs, solved every cast.kafRefit steps); on a stream of
 * blocks, where no exact kernel KAF exists here, "KAF, random features refitted
 * on the last V blocks every R" (V = cast.kafWindow), a new Streaming Inference
 * fit each time. A zero window omits this block-valued fit. Features:
 * cast.kafFeatures, 192 on the seasonal and synthetic streams as in the paper,
 * sqrt(n) ln n on the Lorenz systems.</li>
 * <li>The forest (cast.forest): one EnergyCast (cast.trees trees, sample
 * cast.sample) per transform of cast.transform and fill of cast.fills, read as
 * the readings of cast.readings (the keys of READINGS). Every reading but
 * RCFCaster and those marked [observed] is read from the repaired (ALIGNED)
 * query, on which the Corrector also learns. A reading without support is
 * answered by EnergyCast with IMC in its place; the fallback table gives the
 * share of the questions so answered. Readings that complete a masked block are
 * read from every fill, the others from the first fill of each transform.</li>
 * <li>Input repair alone (cast.repairInputs, default false): also run each
 * classical and KAF forecaster on the causally repaired scalar input. This
 * records the repaired forecasts without an external forecast blend. For
 * injected spikes, report the number of spike inputs and the number replaced at
 * arrival.</li>
 * <li>Anchors (cast.anchors, a comma list of reading keys, the corrections):
 * every classical and KAF forecaster is also fed the repaired input (the first
 * forest's expected value in place of an input it flags, the input otherwise)
 * and read alone ("[name] [repaired]") and corrected by each correction of the
 * first forest through an ExtrapolatorCorrector ("[name] [repaired] + X", with
 * the mean learned weight of the anchor at the tabulated leads); and each
 * forest's IMC is corrected by its own readings ("IMC + X"). Without
 * cast.anchors, each forest's IMC is still corrected by its local Laplace
 * reading ("IMC + Laplace, local"). A corrector learns from every input, from
 * its first issue on, with every actual in its moments.</li>
 * <li>Lagged forests (cast.lags, a comma list of leads): one LaggedEnergyCast
 * per lead h, with forecast horizon h and no transform, fed the stream
 * cast.lagDelay blocks late (0 by default). At each origin the runner reads GM,
 * Laplace, Gauss, their local forms and GMD1 from the current shingle and
 * scores lead h against the clean state h steps later. Local readings can fall
 * back to IMC if the reached leaves lack complete continuations.</li>
 * </ul>
 *
 * <p>
 * <b>Measures</b>, per level, target and forecaster, against the clean stream
 * (in results.csv; in summary.txt the mean and standard deviation over the
 * pooled runs): at the tabulated leads (cast.leads), the RMSE, the mean
 * Euclidean (L2) error and "within", the share of forecasts within 10% of the
 * clean actual (an error at most 0.1 (|actual| + ridge), the ridge 2% of the
 * coordinate's mean |value| over the clean stream); over all leads, the RMSE
 * (the root of the squared errors pooled over the questions, the leads and the
 * target's coordinates), the MAE, the mean L2 error, the mean within and the
 * bias (forecast minus actual); with cast.intervals, the coverage and width of
 * each forest reading's interval as the legacy error handler publishes it
 * (nominal 0.8, SIMPLE calibration; needs cast.stride 1); with cast.paths, the
 * RMSE and within at every lead (experiment "path", in results.csv only).
 * Paired with the clean level: for spikes and marks, the excess of the changed
 * run's RMSE over the clean run's over the origins by the steps since the
 * latest spike (the first season, the second, the third and fourth, later; a
 * season is the declared one, or H); for single spikes, over the origins of the
 * season after each spike, the RMSE of the clean and the changed run ("after"),
 * the root mean square and the largest absolute value of the change of a
 * forecast per unit of spike ("influence 1", "max"), and over the second season
 * ("influence 2"). The cost table gives each forecaster's time per question: an
 * anchored row's is its anchor, its correction's reading and the blend; the
 * Corrector's is the cached read unless cast.timing, which also times an
 * uncached corrected forecast from the observed query and a rebuild of the
 * trees' sums every 50 questions (run it apart: the extra reads are forest
 * traversals).
 *
 * <p>
 * <b>Output</b>, in cast.out/cast.tag: run.txt, every resolved setting;
 * results.csv, one row per seed, draw, table, forecaster and metric;
 * detail.txt, every failure; summary.txt. A property this class does not read,
 * a malformed value, an empty run, a failed trial or a forecaster that did not
 * answer every question stops the run with a non-zero status.
 *
 * <p>
 * Usage: [periodic|monthly|taxi|sine|rule|shift|l63|l96-5|l96-6.9|l96-10].
 */
public class CastStream implements Example {

    public static void main(String[] args) throws Exception {
        new CastStream().run(args);
    }

    @Override
    public String command() {
        return "cast_stream";
    }

    @Override
    public String description() {
        return "One streaming protocol for every forecaster";
    }

    @Override
    public void run() throws Exception {
        run(new String[0]);
    }

    static final Set<String> KNOWN = Set.of("cast.seeds", "cast.firstSeed", "cast.draws", "cast.threads", "cast.out",
            "cast.tag", "cast.taxi", "cast.lorenzEvery", "cast.spikeEvery", "cast.observations", "cast.length",
            "cast.warm", "cast.questions", "cast.stride", "cast.horizon", "cast.leads", "cast.inputs", "cast.noise",
            "cast.shingle", "cast.sample", "cast.trees", "cast.transform", "cast.life", "cast.fills", "cast.refit",
            "cast.window", "cast.arOrder", "cast.prophetEvery", "cast.kafFeatures", "cast.kafRefit", "cast.kafWindow",
            "cast.classical", "cast.kaf", "cast.forest", "cast.readings", "cast.anchors", "cast.lags", "cast.lagDelay",
            "cast.paths", "cast.intervals", "cast.timing", "cast.repairInputs", "cast.bandwidthFraction",
            "cast.extentDial", "cast.gmdSteps", "cast.gmdKappa");

    // ---- strict properties

    static int intProperty(String name, int defaultValue) {
        String v = System.getProperty(name);
        if (v == null) {
            return defaultValue;
        }
        try {
            return Integer.parseInt(v.trim());
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException(name + " must be an integer, not \"" + v + "\"");
        }
    }

    static double doubleProperty(String name, double defaultValue) {
        String v = System.getProperty(name);
        if (v == null) {
            return defaultValue;
        }
        try {
            double d = Double.parseDouble(v.trim());
            checkArgument(Double.isFinite(d), name + " must be finite");
            return d;
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException(name + " must be a number, not \"" + v + "\"");
        }
    }

    static boolean boolProperty(String name, boolean defaultValue) {
        String v = System.getProperty(name);
        if (v == null) {
            return defaultValue;
        }
        checkArgument(v.trim().equals("true") || v.trim().equals("false"),
                name + " must be true or false, not \"" + v + "\"");
        return v.trim().equals("true");
    }

    static String stringProperty(String name, String defaultValue) {
        String v = System.getProperty(name, defaultValue);
        checkArgument(v != null && !v.trim().isEmpty(), name + " cannot be empty");
        return v.trim();
    }

    static int[] intList(String name, String defaultValue) {
        String v = stringProperty(name, defaultValue);
        try {
            return Arrays.stream(v.split(",")).map(String::trim).mapToInt(Integer::parseInt).toArray();
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException(name + " must be a comma list of integers, not \"" + v + "\"");
        }
    }

    // ---- the forest's readings

    /**
     * A reading of a forest: its key in cast.readings, its row name and its call.
     */
    static final class Reading {
        final String key, name;
        final Rule rule;
        final Context context;
        // whether it completes a masked block, and so depends on the fill
        final boolean filled;

        Reading(String key, String name, Rule rule, Context context, boolean filled) {
            this.key = key;
            this.name = name;
            this.rule = rule;
            this.context = context;
            this.filled = filled;
        }
    }

    static final Reading[] READINGS = { new Reading("rcfcaster", "RCFCaster", Rule.IMPUTE, Context.LEGACY, true),
            new Reading("imc", "IMC", Rule.IMPUTE, Context.ALIGNED, true),
            new Reading("imc-observed", "IMC [observed]", Rule.IMPUTE, Context.OBSERVED, true),
            new Reading("gm", "GM", Rule.PROBE, Context.ALIGNED, false),
            new Reading("gm-observed", "GM [observed]", Rule.PROBE, Context.OBSERVED, false),
            new Reading("gm-plain", "GM, no score energy", Rule.PROBE, Context.ALIGNED, false),
            new Reading("gm-iterated", "GM, iterated", Rule.PROBE_ITERATED, Context.ALIGNED, false),
            new Reading("corrector", "Corrector", Rule.CORRECTED, Context.ALIGNED, true),
            new Reading("laplace", "Laplace", Rule.LAPLACE, Context.ALIGNED, false),
            new Reading("gauss", "Gauss", Rule.GAUSS, Context.ALIGNED, false),
            new Reading("laplace-local", "Laplace, local", Rule.LAPLACE_LOCAL, Context.ALIGNED, false),
            new Reading("gauss-local", "Gauss, local", Rule.GAUSS_LOCAL, Context.ALIGNED, false),
            new Reading("laplace-local-trees", "Laplace, local, tree list", Rule.LAPLACE_LOCAL, Context.ALIGNED, false),
            new Reading("gmd1", "GMD1", Rule.GMD1, Context.ALIGNED, false),
            new Reading("gmd2", "GMD2", Rule.GMD2, Context.ALIGNED, false),
            new Reading("neighbours", "neighbours", Rule.NEIGHBOR, Context.ALIGNED, false),
            new Reading("analog", "analog", Rule.ANALOG, Context.ALIGNED, false),
            new Reading("analog-0.05", "analog, tau 0.05", Rule.ANALOG, Context.ALIGNED, false),
            new Reading("analog-1", "analog, tau 1", Rule.ANALOG, Context.ALIGNED, false),
            new Reading("laplace-prefix", "Laplace, prefix + IMC", Rule.LAPLACE_PREFIX, Context.ALIGNED, false),
            new Reading("laplace-mature", "Laplace, mature + IMC", Rule.LAPLACE_MATURE, Context.ALIGNED, false) };

    static final int IMC = readingIndex("imc"), CORRECTOR = readingIndex("corrector"),
            LAPLACE_LOCAL = readingIndex("laplace-local");

    static int readingIndex(String key) {
        for (int i = 0; i < READINGS.length; i++) {
            if (READINGS[i].key.equals(key)) {
                return i;
            }
        }
        throw new IllegalArgumentException("no reading " + key + "; the readings are " + readingKeys());
    }

    static String readingKeys() {
        StringBuilder b = new StringBuilder();
        for (Reading r : READINGS) {
            b.append(b.length() > 0 ? ", " : "").append(r.key);
        }
        return b.toString();
    }

    // one reading of a forest; the settings it changes are restored
    static RangeVector read(EnergyCast f, Reading r, int H) {
        switch (r.key) {
        case "gm-plain":
            f.setReadScoreEnergy(false);
            try {
                return f.forecast(r.rule, H, r.context, 1.0).rangeVector;
            } finally {
                f.setReadScoreEnergy(true);
            }
        case "laplace-local-trees":
            f.setPointList(EnergyCast.PointList.TREES);
            try {
                return f.forecast(r.rule, H, r.context, 1.0).rangeVector;
            } finally {
                f.setPointList(EnergyCast.PointList.ALL);
            }
        case "analog-0.05":
        case "analog-1": {
            double fraction = f.getAnalogFraction();
            f.setAnalogFraction(r.key.equals("analog-1") ? 1.0 : 0.05);
            try {
                return f.forecast(r.rule, H, r.context, 1.0).rangeVector;
            } finally {
                f.setAnalogFraction(fraction);
            }
        }
        default:
            return f.forecast(r.rule, H, r.context, 1.0).rangeVector;
        }
    }

    // ---- the settings of one run, resolved

    static final class Config {
        String stream;
        int seeds, firstSeed, draws, threads;
        int length, warm, questions, stride, horizon, shingle, sample, trees, life;
        // integration steps of DT per observation (cast.lorenzEvery); 0 when unset
        int lorenzEvery, spikeEvery;
        // the observation models of Lorenz '63 (cast.observations), each a lane on
        // every level
        Observation[] observations;
        int[] leads;
        String[] inputs;
        Noise[] noises;
        TransformMethod[] transforms;
        ImputeConfig.Combination[] fills;
        int refit, window, arOrder, prophetEvery;
        int kafFeatures, kafRefit, kafWindow;
        boolean classical, kaf, forest, paths, intervals, timing, repairInputs;
        int[] readings; // indices into READINGS
        int[] anchors; // the corrections of the anchors, indices into READINGS
        int[] lags;
        int lagDelay;
        double bandwidthFraction, extentDial, gmdKappa;
        int gmdSteps;
        String taxi;

        boolean repairsScalarInput() {
            return repairInputs || anchors.length > 0;
        }

        // the stream's declared season (0 for none) and the Prophet form's seasons
        int season;
        double[] prophetPeriods;
        int[] prophetOrders;
        int prophetWindow;

        // the coordinates of the state that spikes may hit: the measured ones (Lorenz
        // '63's x, y and z, Lorenz '96's slow variables, a stream's value)
        int[] spiked() {
            return stream.equals("l63") ? range(3) : stream.startsWith("l96") ? range(9) : range(1);
        }

        // the season of the paired measures: the declared one, or H
        int pairSeason() {
            return (season > 0) ? season : horizon;
        }

        void print(PrintStream out, String tag, String[] args) {
            out.printf("cast_stream %s%nargs %s%n", tag, String.join(" ", args));
            out.printf("stream %s, inputs %s, %d seeds from %d, %d noise draws per seed, threads %d%n", stream,
                    String.join(",", inputs), seeds, firstSeed, draws, threads);
            out.printf(
                    "protocol: the first %d blocks given, then %d questions, %d blocks shown between them;"
                            + " each question asks for the next %d blocks; errors against the clean stream%n",
                    warm, questions, stride, horizon);
            out.printf("stream length %d, tabulated leads %s, paths %s%n", length, Arrays.toString(leads), paths);
            if (lorenzEvery > 0) {
                out.printf("Lorenz observation spacing %.3f; trajectory and observation noise on %.3f grid%n",
                        DT * lorenzEvery, DT);
                if (spikeEvery > 0) {
                    out.printf("Matched observation spikes on the %.3f grid%n", DT * spikeEvery);
                }
            }
            StringBuilder n = new StringBuilder();
            for (Noise noise : noises) {
                n.append(n.length() > 0 ? ", " : "").append(noise.label);
            }
            out.printf("levels, in lockstep on the same clean stream: %s; paired measures over seasons of %d%n", n,
                    pairSeason());
            out.printf("seeds for seed k, draw d: forests 16 + k + 1000 d, KAF features 20 + k + 1000 d, spikes and"
                    + " marks 12 + k + 1000 d, single spikes 11 + k + 1000 d, Laplace scale 13 + k + 1000 d,"
                    + " variance kinds 29 + 1000 k + d%n");
            out.printf(
                    "classical %s: AR order %d, window %d, refit every %d, season %d, Prophet form every %d"
                            + " (periods %s, orders %s, window %d)%n",
                    classical, arOrder, window, refit, season, prophetEvery, Arrays.toString(prophetPeriods),
                    Arrays.toString(prophetOrders), prophetWindow);
            out.printf(
                    "KAF %s: Streaming Inference, Sketch-Recompute and %s; shingle %d, features %s, every"
                            + " eigenpair, solved every %d, uncentered, bandwidth by the median heuristic%n",
                    kaf,
                    "Naive-Recompute (exact kernel of the last " + kafFeatures
                            + " pairs) on single values, or the random features refitted on the last " + kafWindow
                            + " blocks on blocks",
                    shingle, (kafFeatures > 0) ? String.valueOf(kafFeatures) : "sqrt(n) ln n", kafRefit);
            StringBuilder t = new StringBuilder();
            for (TransformMethod m : transforms) {
                t.append(t.length() > 0 ? "," : "").append(m);
            }
            StringBuilder r = new StringBuilder();
            for (int i : readings) {
                r.append(r.length() > 0 ? ", " : "").append(READINGS[i].name);
            }
            out.printf(
                    "forest %s: shingle %d, %d trees of %d, transforms %s, time decay %s, fills %s, bandwidth"
                            + " fraction %s, extent dial %s, GMD budget %d steps of %s; readings %s%n",
                    forest, shingle, trees, sample, t, (life > 0) ? "1/" + life : "the default", Arrays.toString(fills),
                    bandwidthFraction, extentDial, gmdSteps, gmdKappa, r);
            StringBuilder a = new StringBuilder();
            for (int i : anchors) {
                a.append(a.length() > 0 ? ", " : "").append(READINGS[i].name);
            }
            out.printf("repair inputs without requiring anchors: %s%n", repairInputs);
            out.printf("anchors: %s%n", (anchors.length == 0) ? "none; IMC + Laplace, local"
                    : "every classical and KAF forecaster on the repaired input, and IMC, corrected by " + a);
            out.printf(
                    "lagged forests (LaggedEnergyCast) at leads %s: each fed %d blocks late, forecast horizon its"
                            + " lead, transform NONE, %d trees of %d, queried at the current shingle and scored"
                            + " against the clean target at origin + lead%n",
                    Arrays.toString(lags), lagDelay, trees, sample);
            if (observations.length > 1 || !observations[0].all()) {
                StringBuilder o = new StringBuilder();
                for (Observation observation : observations) {
                    o.append(o.length() > 0 ? ", " : "").append(observation.label);
                }
                out.printf("observations of Lorenz '63, each a lane on every level: %s; secondary coordinates from the"
                        + " equations of the system, derivatives by causal second-order differences at %.3f, clipped to"
                        + " the clean range over the first %d blocks widened by it on each side%n", o,
                        DT * Math.max(1, lorenzEvery), warm);
            }
            out.printf("intervals %s, timing %s%n", intervals, timing);
        }
    }

    // ---- changes of the observed stream

    /** What one level shows the forecasters, and what the forests' marks read. */
    static final class Change {
        double[][] observed;
        LongToDoubleFunction marks; // added to the marks the forests read, or null
        int[] spikeAt = new int[0]; // sorted
        double[] spikeSize = new double[0];
    }

    /** One level of cast.noise. */
    static final class Noise {
        final String label, kind;
        final double value; // the variance fraction, the Laplace scale or the spike size
        final int rate; // spikes and marks: one per block of rate steps; single: the gap
        final int sign; // spikes and marks: +1, -1, 0 for either
        final int first; // single: the first block
        // spikes, marks and single: the size is value times the coordinate's standard
        // deviation over the first W clean blocks (S written as, say, +10sd)
        final boolean relative;

        Noise(String spec) {
            label = spec.trim();
            String[] p = label.split(":");
            try {
                if (p.length == 1) {
                    checkArgument(Double.parseDouble(p[0]) == 0, "a bare noise level must be 0");
                    kind = "clean";
                    value = 0;
                    rate = 0;
                    sign = 0;
                    first = 0;
                    relative = false;
                } else if (p[0].equals("laplace-var") || p[0].equals("gauss-var") || p[0].equals("laplace-scale")) {
                    checkArgument(p.length == 2, "noise " + label + ": kind:value");
                    kind = p[0];
                    value = Double.parseDouble(p[1]);
                    checkArgument(value >= 0 && Double.isFinite(value), "noise " + label + " must be finite, >= 0");
                    rate = 0;
                    sign = 0;
                    first = 0;
                    relative = false;
                } else if (p[0].equals("spikes") || p[0].equals("marks")) {
                    checkArgument(p.length == 3, p[0] + ":R:S");
                    kind = p[0];
                    rate = Integer.parseInt(p[1]);
                    checkArgument(rate > 0, "the spike rate must be positive");
                    sign = p[2].startsWith("+") ? 1 : p[2].startsWith("-") ? -1 : 0;
                    relative = p[2].endsWith("sd");
                    value = Math.abs(Double.parseDouble(relative ? p[2].substring(0, p[2].length() - 2) : p[2]));
                    first = 0;
                } else if (p[0].equals("single")) {
                    checkArgument(p.length == 4, "single:F:G:S");
                    kind = "single";
                    first = Integer.parseInt(p[1]);
                    rate = Integer.parseInt(p[2]);
                    relative = p[3].endsWith("sd");
                    value = Math.abs(Double.parseDouble(relative ? p[3].substring(0, p[3].length() - 2) : p[3]));
                    checkArgument(first >= 0 && rate > 0 && value > 0, "single:F:G:S with F >= 0, G > 0, S > 0");
                    sign = 0;
                } else {
                    throw new IllegalArgumentException("noise " + label
                            + ": 0, laplace-var:f, gauss-var:f, laplace-scale:b, spikes:R:S, marks:R:S or single:F:G:S"
                            + " (S may be written as a multiple of the coordinate's deviation, such as +10sd)");
                }
            } catch (NumberFormatException e) {
                throw new IllegalArgumentException("noise " + label + " is malformed");
            }
        }

        boolean clean() {
            return kind.equals("clean");
        }

        // compared with the clean level origin by origin
        boolean paired() {
            return kind.equals("spikes") || kind.equals("marks") || kind.equals("single");
        }

        // this level's change of the clean states, for seed k and draw d
        Change apply(double[][] clean, Config c, int k, int d) {
            return apply(clean, c, k, d, c.warm, c.spiked());
        }

        Change apply(double[][] clean, Config c, int k, int d, int warm) {
            return apply(clean, c, k, d, warm, c.spiked());
        }

        // the deviation of coordinate j over the first warm clean blocks
        static double deviation(double[][] clean, int j, int warm) {
            int m = Math.min(warm, clean.length);
            double mean = 0, squares = 0;
            for (int t = 0; t < m; t++) {
                mean += clean[t][j] / m;
            }
            for (int t = 0; t < m; t++) {
                squares += (clean[t][j] - mean) * (clean[t][j] - mean) / m;
            }
            return Math.sqrt(squares);
        }

        /**
         * This level's change of the clean states; spikes, marks and single spikes go
         * to the coordinates spiked alone (a single spike to one of them, in turn).
         */
        Change apply(double[][] clean, Config c, int k, int d, int warm, int[] spiked) {
            int n = clean.length, L = clean[0].length;
            int eventStep = Math.max(1, c.spikeEvery);
            int eventCount = 1 + (n - 1) / eventStep;
            boolean[] hit = new boolean[L];
            double[] size = new double[L];
            for (int j : spiked) {
                hit[j] = true;
                size[j] = relative ? value * deviation(clean, j, warm) : value;
            }
            Change change = new Change();
            double[][] y = new double[n][];
            for (int t = 0; t < n; t++) {
                y[t] = clean[t].clone();
            }
            change.observed = y;
            if (kind.equals("clean")) {
                return change;
            }
            if (kind.equals("spikes") || kind.equals("marks")) {
                Random random = new Random(12 + k + 1000L * d);
                TreeSet<Integer> times = new TreeSet<>();
                for (int j = 0; j < L; j++) {
                    int interval = rate / eventStep;
                    for (int block = warm / 2 / eventStep; block < eventCount; block += interval) {
                        long slot = (long) block + random.nextInt(interval);
                        long t = slot * eventStep;
                        // the sign is drawn either way, so the times do not depend on it
                        boolean up = random.nextBoolean();
                        if (t < n && hit[j]) {
                            y[(int) t][j] += (sign > 0 || (sign == 0 && up)) ? size[j] : -size[j];
                            times.add((int) t);
                        }
                    }
                }
                change.spikeAt = times.stream().mapToInt(Integer::intValue).toArray();
                change.spikeSize = new double[change.spikeAt.length];
                Arrays.fill(change.spikeSize, value);
                if (kind.equals("marks")) {
                    final double[] delta = new double[n];
                    for (int t = 0; t < n; t++) {
                        delta[t] = y[t][0] - clean[t][0];
                    }
                    change.marks = time -> (time >= 0 && time < n) ? delta[(int) time] : 0;
                    for (int t = 0; t < n; t++) {
                        y[t] = clean[t].clone();
                    }
                }
                return change;
            }
            if (kind.equals("single")) {
                int integrationStep = Math.max(1, c.lorenzEvery);
                int m = (int) ((long) c.pairSeason() * integrationStep / eventStep);
                int H = (int) ((long) c.horizon * integrationStep / eventStep);
                Random phase = new Random(11 + k + 1000L * d);
                List<Integer> at = new ArrayList<>();
                for (int t = first / eventStep; t + 3L * m + H < eventCount; t += rate / eventStep) {
                    at.add((t + phase.nextInt(m)) * eventStep);
                }
                change.spikeAt = new int[at.size()];
                change.spikeSize = new double[at.size()];
                for (int i = 0; i < at.size(); i++) {
                    int j = spiked[i % spiked.length];
                    change.spikeAt[i] = at.get(i);
                    change.spikeSize[i] = (i % 2 == 0) ? size[j] : -size[j];
                    y[change.spikeAt[i]][j] += change.spikeSize[i];
                }
                return change;
            }
            if (kind.equals("laplace-scale")) {
                // the difference of two exponentials of mean b, as the paper's runs drew it
                Random random = new Random(13 + k + 1000L * d);
                for (int j = 0; j < L; j++) {
                    for (int t = 0; t < n; t++) {
                        double e1 = -Math.log(1 - random.nextDouble()), e2 = -Math.log(1 - random.nextDouble());
                        y[t][j] += value * (e1 - e2);
                    }
                }
                return change;
            }
            Random random = new Random(29 + 1000L * k + d);
            for (int j = 0; j < L; j++) {
                int m = Math.min(warm, n);
                double mean = 0, squares = 0;
                for (int t = 0; t < m; t++) {
                    mean += clean[t][j] / m;
                }
                for (int t = 0; t < m; t++) {
                    squares += (clean[t][j] - mean) * (clean[t][j] - mean) / m;
                }
                double deviation = Math.sqrt(value * squares);
                double b = deviation / Math.sqrt(2);
                for (int t = 0; t < n; t++) {
                    if (kind.equals("gauss-var")) {
                        y[t][j] += deviation * random.nextGaussian();
                    } else {
                        double u = random.nextDouble() - 0.5;
                        y[t][j] -= b * Math.signum(u) * Math.log(1 - 2 * Math.abs(u));
                    }
                }
            }
            return change;
        }
    }

    /**
     * One observation model of Lorenz '63 (cast.observations): which coordinates
     * are measured (primary), and how the others (secondary) are formed from them.
     */
    static final class Observation {
        static final String NAMES = "xyz";
        final String label;
        final boolean[] primary = new boolean[3];
        final boolean noisy; // the secondaries also carry their own noise
        // the secondaries integrated as the system driven by the primaries, not
        // solved from their derivatives
        final boolean sync;

        Observation(String spec) {
            label = spec.trim();
            String[] p = label.split(":");
            boolean n = false, y = false;
            for (int i = 1; i < p.length; i++) {
                checkArgument((p[i].equals("noisy") && !n) || (p[i].equals("sync") && !y), "observation " + label
                        + ": all, or primary coordinates such as x or xy, optionally :sync and :noisy");
                n |= p[i].equals("noisy");
                y |= p[i].equals("sync");
            }
            noisy = n;
            sync = y;
            if (p[0].equals("all")) {
                checkArgument(p.length == 1, "observation all has no secondary coordinates to form");
                Arrays.fill(primary, true);
                return;
            }
            checkArgument(!p[0].isEmpty(), "observation " + label + " names no primary coordinate");
            for (char ch : p[0].toCharArray()) {
                int j = NAMES.indexOf(ch);
                checkArgument(j >= 0 && !primary[j],
                        "observation " + label + ": the primary coordinates are distinct" + " letters of xyz");
                primary[j] = true;
            }
            checkArgument(!all(), "observation " + label + " measures every coordinate: write all");
            if (sync) {
                // driven by z alone, x and y do not synchronize (Pecora and Carroll, 1990)
                checkArgument(primary[0] || primary[1], "observation " + label + ": driven by z alone the system"
                        + " does not forget its start; measure x or y");
                return;
            }
            boolean[] known = primary.clone();
            while (step(known) >= 0) {
                // each step forms one more coordinate
            }
            checkArgument(known[0] && known[1] && known[2], "observation " + label + ": the equations of Lorenz '63"
                    + " give the other coordinates from x, or from y and z");
        }

        boolean all() {
            return primary[0] && primary[1] && primary[2];
        }

        int[] primaries() {
            int[] p = new int[(primary[0] ? 1 : 0) + (primary[1] ? 1 : 0) + (primary[2] ? 1 : 0)];
            for (int j = 0, i = 0; j < 3; j++) {
                if (primary[j]) {
                    p[i++] = j;
                }
            }
            return p;
        }

        // the label of a lane: the level, and the model unless every coordinate is
        // measured
        String level(Noise noise) {
            return all() ? noise.label : noise.label + "/" + label;
        }

        // the next secondary coordinate the known ones give, marked known; -1 when none
        static int step(boolean[] known) {
            if (!known[1] && known[0]) {
                known[1] = true; // y = x + x' / sigma
                return 1;
            }
            if (!known[2] && known[0] && known[1]) {
                known[2] = true; // z = -(y' + y) / x
                return 2;
            }
            if (!known[0] && known[1] && known[2]) {
                known[0] = true; // x = (z' + beta z + beta rho) / y
                return 0;
            }
            return -1;
        }

        // the causal second-order difference of s at t, the first values standing in
        // before it
        static double derivative(double[] s, int t, double dt) {
            return (3 * s[t] - 4 * s[Math.max(0, t - 1)] + s[Math.max(0, t - 2)]) / (2 * dt);
        }

        /**
         * The states as this model observes them: the primary coordinates of observed
         * as they are, each secondary one formed from what is observed (and, when
         * noisy, plus its own noise, observed - clean), then clipped to its clean range
         * over the first warm blocks widened by that range on each side. Writes into
         * clipped[j] the number of blocks of secondary j clipped or not finite, and -1
         * for a primary j.
         */
        double[][] apply(double[][] observed, double[][] clean, int warm, double dt, Lorenz63 system, long[] clipped) {
            int n = observed.length;
            double[][] s = new double[3][n];
            double[] floor = new double[3], ceiling = new double[3], middle = new double[3];
            for (int j = 0; j < 3; j++) {
                clipped[j] = primary[j] ? -1 : 0;
                double lo = Double.POSITIVE_INFINITY, hi = Double.NEGATIVE_INFINITY;
                for (int t = 0; t < Math.min(warm, n); t++) {
                    lo = Math.min(lo, clean[t][j]);
                    hi = Math.max(hi, clean[t][j]);
                }
                floor[j] = lo - (hi - lo);
                ceiling[j] = hi + (hi - lo);
                middle[j] = (lo + hi) / 2;
                if (primary[j]) {
                    for (int t = 0; t < n; t++) {
                        s[j][t] = observed[t][j];
                    }
                }
            }
            if (sync) {
                synchronize(s, observed, clean, dt, system, floor, ceiling, middle, clipped);
            } else {
                boolean[] known = primary.clone();
                for (int j = step(known); j >= 0; j = step(known)) {
                    double[] x = s[0], y = s[1], z = s[2];
                    for (int t = 0; t < n; t++) {
                        double v;
                        if (j == 1) {
                            v = x[t] + derivative(x, t, dt) / system.sigma;
                        } else if (j == 2) {
                            v = -(derivative(y, t, dt) + y[t]) / x[t];
                        } else {
                            v = (derivative(z, t, dt) + system.beta * z[t] + system.beta * system.rho) / y[t];
                        }
                        if (noisy) {
                            v += observed[t][j] - clean[t][j];
                        }
                        if (Double.isNaN(v)) {
                            v = (t > 0) ? s[j][t - 1] : middle[j];
                            clipped[j]++;
                        } else if (v < floor[j] || v > ceiling[j]) {
                            v = Math.max(floor[j], Math.min(ceiling[j], v));
                            clipped[j]++;
                        }
                        s[j][t] = v;
                    }
                }
            }
            double[][] states = new double[n][3];
            for (int t = 0; t < n; t++) {
                for (int j = 0; j < 3; j++) {
                    states[t][j] = s[j][t];
                }
            }
            return states;
        }

        /**
         * The secondaries as the system driven by the primaries: from the middle of
         * their clean range, integrated over each observation interval by RK4 in steps
         * of at most 0.0025, the primaries linear between their observed values
         * (causal: the state at t uses the primaries up to t). Neither divides nor
         * differences an observation; an error in the start or in one observation
         * decays at the driven system's rate. The integrated state is kept in its
         * clipping range; the reported value adds the secondary's own noise when noisy.
         */
        private void synchronize(double[][] s, double[][] observed, double[][] clean, double dt, Lorenz63 system,
                double[] floor, double[] ceiling, double[] middle, long[] clipped) {
            int n = s[0].length, steps = (int) Math.ceil(dt / 0.0025 - 1e-9);
            double h = dt / steps;
            double[] state = new double[3], at = new double[3], k1 = new double[3], k2 = new double[3],
                    k3 = new double[3], k4 = new double[3];
            for (int j = 0; j < 3; j++) {
                state[j] = primary[j] ? s[j][0] : middle[j];
            }
            for (int t = 0; t < n; t++) {
                if (t > 0) {
                    for (int i = 0; i < steps; i++) {
                        double a = (double) i / steps, b = (i + 0.5) / steps, e = (i + 1.0) / steps;
                        field(system, state, s, t, a, null, 0, at, k1);
                        field(system, state, s, t, b, k1, h / 2, at, k2);
                        field(system, state, s, t, b, k2, h / 2, at, k3);
                        field(system, state, s, t, e, k3, h, at, k4);
                        for (int j = 0; j < 3; j++) {
                            if (!primary[j]) {
                                state[j] += h / 6 * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]);
                            }
                        }
                    }
                }
                for (int j = 0; j < 3; j++) {
                    if (primary[j]) {
                        state[j] = s[j][t];
                        continue;
                    }
                    if (!(state[j] >= floor[j] && state[j] <= ceiling[j])) {
                        state[j] = Double.isNaN(state[j]) ? middle[j]
                                : Math.max(floor[j], Math.min(ceiling[j], state[j]));
                        clipped[j]++;
                    }
                    s[j][t] = state[j] + (noisy ? observed[t][j] - clean[t][j] : 0);
                }
            }
        }

        // the vector field at state + h k (secondaries), the primaries at the fraction
        // f
        // of the interval ending at t
        private void field(Lorenz63 system, double[] state, double[][] s, int t, double f, double[] k, double h,
                double[] at, double[] into) {
            for (int j = 0; j < 3; j++) {
                at[j] = primary[j] ? (1 - f) * s[j][t - 1] + f * s[j][t] : state[j] + ((k == null) ? 0 : h * k[j]);
            }
            system.derivative(at, into);
        }
    }

    // ---- streams

    static final double DT = 0.01;

    // the clean states of seed k, n of them, each a full state (one value for a
    // stream of values)
    static double[][] generate(Config c, int k) throws Exception {
        return generate(c, k, c.length);
    }

    private static double[][] generate(Config c, int k, int n) throws Exception {
        double[] v = null;
        switch (c.stream) {
        case "periodic":
            v = SeasonalStream.periodic(24, n, 1.0, new Random(10 + k));
            break;
        case "monthly":
            v = SeasonalStream.calendarMonths(n, 1.0, new Random(10 + k));
            break;
        case "sine": {
            Random r = new Random(1 + 100L * (k - 1));
            v = new double[n];
            for (int t = 0; t < n; t++) {
                v[t] = 10 * Math.sin(2 * Math.PI * t / 60) + r.nextGaussian();
            }
            break;
        }
        case "rule": {
            Random r = new Random(2 + 100L * (k - 1));
            v = new double[n];
            for (int t = 3; t < n; t++) {
                v[t] = (r.nextDouble() < 0.6) ? 2.5 * Math.sin(1.3 * v[t - 1] - 0.7 * v[t - 3]) + 0.5 * v[t - 2]
                        : -3 + 6 * r.nextDouble();
            }
            break;
        }
        case "shift": {
            Random r = new Random(3 + 100L * (k - 1));
            v = new double[n];
            for (int t = 0; t < n; t++) {
                v[t] = 0.002 * t + 5 * Math.sin(2 * Math.PI * t / 24) + 0.5 * r.nextGaussian() + ((t >= 4000) ? 8 : 0);
            }
            break;
        }
        case "taxi": {
            List<String> lines = Files.readAllLines(Paths.get(c.taxi));
            checkArgument(lines.size() - 1 >= n, c.taxi + " has " + (lines.size() - 1) + " values, fewer than " + n);
            v = new double[n];
            for (int t = 0; t < n; t++) {
                v[t] = Double.parseDouble(lines.get(t + 1).split(",")[1]);
            }
            break;
        }
        default:
            break;
        }
        if (v != null) {
            double[][] x = new double[n][1];
            for (int t = 0; t < n; t++) {
                x[t][0] = v[t];
            }
            return x;
        }
        OdeSystem system;
        double[] initial;
        Random random = new Random(k);
        if (c.stream.equals("l63")) {
            system = new Lorenz63(Lorenz63.Coordinates.SHIFTED);
            initial = new double[] { 1, 1, 1 };
            for (int i = 0; i < 3; i++) {
                initial[i] += random.nextGaussian();
            }
        } else {
            TwoScaleLorenz96 l96 = new TwoScaleLorenz96(forcing(c.stream));
            system = l96;
            initial = new double[l96.dimension()];
            for (int i = 0; i < initial.length; i++) {
                initial[i] = random.nextGaussian();
            }
        }
        Trajectory trajectory = new Trajectory(system, initial, DT, 999);
        double[][] x = new double[n][system.dimension()];
        for (int t = 0; t < n; t++) {
            trajectory.next(x[t]);
        }
        return x;
    }

    private static double[][] subsample(double[][] fine, int every) {
        if (every == 1) {
            return fine;
        }
        double[][] sampled = new double[1 + (fine.length - 1) / every][];
        for (int t = 0; t < sampled.length; t++) {
            sampled[t] = fine[t * every];
        }
        return sampled;
    }

    static double forcing(String stream) {
        switch (stream) {
        case "l96-5":
            return 5;
        case "l96-6.9":
            return 6.9;
        case "l96-10":
            return 10;
        default:
            throw new IllegalArgumentException("no stream " + stream);
        }
    }

    // an input: the coordinates of the state it reads, as one block, and its
    // targets
    static final class Input {
        final String name;
        final int[] coordinates;
        final String[] targets;
        final int[][] targetAt; // per target, positions within the block

        Input(String name, int[] coordinates, String[] targets, int[][] targetAt) {
            this.name = name;
            this.coordinates = coordinates;
            this.targets = targets;
            this.targetAt = targetAt;
        }
    }

    static int[] range(int n) {
        int[] r = new int[n];
        for (int i = 0; i < n; i++) {
            r[i] = i;
        }
        return r;
    }

    static Input input(String stream, String name) {
        if (stream.equals("l63")) {
            if (name.equals("x")) {
                return new Input("x", new int[] { 0 }, new String[] { "x" }, new int[][] { { 0 } });
            }
            checkArgument(name.equals("xyz"), "Lorenz '63 inputs are x and xyz");
            return new Input("xyz", range(3), new String[] { "x", "xyz" }, new int[][] { { 0 }, range(3) });
        }
        if (stream.startsWith("l96")) {
            checkArgument(name.equals("slow"), "the Lorenz '96 input is slow");
            return new Input("slow", range(9), new String[] { "slow" }, new int[][] { range(9) });
        }
        checkArgument(name.equals("value"), "the input of a stream of values is value");
        return new Input("value", new int[] { 0 }, new String[] { "value" }, new int[][] { { 0 } });
    }

    // ---- forecasters of a block stream

    interface Forecaster {
        String name();

        void update(double[] block);

        boolean ready();

        // the next H blocks, laid out block by block
        void forecast(double[] into);
    }

    static final class Persistence implements Extrapolator {
        double last = Double.NaN;

        public String name() {
            return "persistence";
        }

        public void update(double value) {
            last = value;
        }

        public boolean ready() {
            return !Double.isNaN(last);
        }

        public void extrapolate(int horizon, double[] into) {
            Arrays.fill(into, 0, horizon, last);
        }
    }

    static final class Quadratic implements Extrapolator {
        final double[] last = new double[3];
        long count;

        public String name() {
            return "quadratic, last 3 values";
        }

        public void update(double value) {
            last[2] = last[1];
            last[1] = last[0];
            last[0] = value;
            count++;
        }

        public boolean ready() {
            return count >= 3;
        }

        public void extrapolate(int horizon, double[] into) {
            for (int h = 1; h <= horizon; h++) {
                into[h - 1] = last[0] * (h + 1) * (h + 2) / 2.0 - last[1] * h * (h + 2) + last[2] * h * (h + 1) / 2.0;
            }
        }
    }

    // one extrapolator per coordinate of the block
    static Forecaster eachAlone(List<Extrapolator> perCoordinate, int H) {
        int L = perCoordinate.size();
        double[] path = new double[H];
        return new Forecaster() {
            public String name() {
                return perCoordinate.get(0).name();
            }

            public void update(double[] block) {
                for (int c = 0; c < L; c++) {
                    perCoordinate.get(c).update(block[c]);
                }
            }

            public boolean ready() {
                for (Extrapolator e : perCoordinate) {
                    if (!e.ready()) {
                        return false;
                    }
                }
                return true;
            }

            public void forecast(double[] into) {
                for (int c = 0; c < L; c++) {
                    perCoordinate.get(c).extrapolate(H, path);
                    for (int h = 0; h < H; h++) {
                        into[h * L + c] = path[h];
                    }
                }
            }
        };
    }

    static Forecaster kaf(KAFExtrapolator k, int H) {
        return new Forecaster() {
            public String name() {
                return k.name();
            }

            public void update(double[] block) {
                k.update(block);
            }

            public boolean ready() {
                return k.ready();
            }

            public void forecast(double[] into) {
                k.extrapolate(H, into);
            }
        };
    }

    /**
     * KAF on a stream of blocks, refitted from scratch, bandwidth included, every
     * refit steps on the latest window blocks: a new Streaming Inference fit on
     * that window's pairs. Random features, not the exact kernel.
     */
    static final class WindowKaf implements Forecaster {
        final int block, shingle, horizon, window, features, rank, refit;
        final long seed;
        final double[][] last;
        long count, fittedAt, fed;
        KAFExtrapolator fitted;

        WindowKaf(int block, int shingle, int horizon, int window, int features, int rank, int refit, long seed) {
            checkArgument(window - shingle - horizon + 1 > 1, "the KAF window is too short for its pairs");
            checkArgument(refit > 0, "the window KAF refits at least every step");
            this.block = block;
            this.shingle = shingle;
            this.horizon = horizon;
            this.window = window;
            this.features = features;
            this.rank = rank;
            this.refit = refit;
            this.seed = seed;
            this.last = new double[window][];
        }

        public String name() {
            return "KAF, random features refitted on the last " + window + " blocks every " + refit;
        }

        public void update(double[] values) {
            last[(int) (count % window)] = values.clone();
            count++;
        }

        public boolean ready() {
            return count >= window;
        }

        public void forecast(double[] into) {
            if (fitted == null || count - fittedAt >= refit) {
                int pairs = window - shingle - horizon + 1;
                fitted = new KAFExtrapolator(name(), block, shingle, horizon, features, rank, pairs, 0, true,
                        Double.NaN, false, Math.min(KAFExtrapolator.DEFAULT_WARMUP, pairs), seed);
                for (long i = count - window; i < count; i++) {
                    fitted.update(last[(int) (i % window)]);
                }
                fittedAt = count;
            } else {
                // between refits the model is fixed, and its query moves on with the stream
                for (long i = Math.max(fed, count - window); i < count; i++) {
                    fitted.update(last[(int) (i % window)]);
                }
            }
            fed = count;
            fitted.extrapolate(horizon, into);
        }
    }

    static Extrapolator named(Extrapolator e, String name) {
        return new Extrapolator() {
            public String name() {
                return name;
            }

            public void update(double value) {
                e.update(value);
            }

            public boolean ready() {
                return e.ready();
            }

            public void extrapolate(int horizon, double[] into) {
                e.extrapolate(horizon, into);
            }
        };
    }

    // the classical and KAF forecasters of a block of L values
    static List<Forecaster> plainForecasters(Config c, int L, long kafSeed) {
        int H = c.horizon, S = c.shingle;
        List<Forecaster> plain = new ArrayList<>();
        if (c.classical) {
            List<List<Extrapolator>> columns = new ArrayList<>();
            for (int k = 0; k < (c.season > 0 ? 7 : 3); k++) {
                columns.add(new ArrayList<>());
            }
            for (int i = 0; i < L; i++) {
                columns.get(0).add(new Persistence());
                columns.get(1).add(new Quadratic());
                columns.get(2)
                        .add(named(new LinearAutoregression(c.arOrder, c.window, c.refit), "AR(" + c.arOrder + ")"));
                if (c.season > 0) {
                    columns.get(3).add(new SeasonalNaive(c.season));
                    columns.get(4).add(new HoltWinters(c.season, c.window, c.refit));
                    columns.get(5).add(new AirlineModel(c.season, c.window, c.refit));
                    columns.get(6)
                            .add(new ProphetForm(c.prophetPeriods, c.prophetOrders, c.prophetWindow, c.prophetEvery));
                }
            }
            for (List<Extrapolator> column : columns) {
                plain.add(eachAlone(column, H));
            }
        }
        if (c.kaf) {
            int pairs = c.warm - S - H + 1;
            checkArgument(pairs > 1,
                    "the first " + c.warm + " blocks hold no KAF pairs at shingle " + S + " and horizon " + H);
            int features = (c.kafFeatures > 0) ? c.kafFeatures : KAFExtrapolator.featuresFor(pairs);
            int warmup = Math.min(KAFExtrapolator.DEFAULT_WARMUP, pairs);
            plain.add(kaf(new KAFExtrapolator("Streaming Inference KAF", L, S, H, features, features,
                    Math.max(warmup, pairs), 0, true, Double.NaN, false, warmup, kafSeed), H));
            plain.add(kaf(new KAFExtrapolator("Sketch-Recompute KAF", L, S, H, features, features, pairs, c.kafRefit,
                    false, Double.NaN, false, warmup, kafSeed), H));
            if (L == 1) {
                List<Extrapolator> naive = new ArrayList<>();
                naive.add(named(
                        new NaiveKAF(S, H, features, c.kafRefit, features, Double.NaN, KAFExtrapolator.DEFAULT_WARMUP),
                        "Naive-Recompute KAF"));
                plain.add(eachAlone(naive, H));
            } else if (c.kafWindow > 0) {
                plain.add(new WindowKaf(L, S, H, c.kafWindow, features, features, c.kafRefit, kafSeed));
            }
        }
        return plain;
    }

    // ---- errors

    /** The errors of one forecaster at one target, lead by lead. */
    static final class Acc {
        final int H, width;
        final double[] squares, abs, signed, l2, near, covered, spread;
        long origins, banded;
        double lastMsq; // the last question's mean squared error over its leads and coordinates

        Acc(int H, int width) {
            this.H = H;
            this.width = width;
            squares = new double[H];
            abs = new double[H];
            signed = new double[H];
            l2 = new double[H];
            near = new double[H];
            covered = new double[H];
            spread = new double[H];
        }

        void add(double[] f, int L, int[] at, double[][] clean, int t, double[] ridge) {
            double msq = 0;
            for (int h = 0; h < H; h++) {
                double[] actual = clean[t + h + 1];
                double s = 0;
                for (int i = 0; i < at.length; i++) {
                    double truth = actual[at[i]];
                    double e = f[h * L + at[i]] - truth;
                    s += e * e;
                    abs[h] += Math.abs(e);
                    signed[h] += e;
                    near[h] += (Math.abs(e) <= 0.1 * (Math.abs(truth) + ridge[at[i]])) ? 1 : 0;
                }
                squares[h] += s;
                l2[h] += Math.sqrt(s);
                msq += s;
            }
            lastMsq = msq / (H * (double) width);
            origins++;
        }

        void band(RangeVector published, int L, int[] at, double[][] clean, int t) {
            for (int h = 0; h < H; h++) {
                for (int i = 0; i < at.length; i++) {
                    int idx = h * L + at[i];
                    double truth = clean[t + h + 1][at[i]];
                    covered[h] += (truth >= published.lower[idx] && truth <= published.upper[idx]) ? 1 : 0;
                    spread[h] += published.upper[idx] - published.lower[idx];
                }
            }
            banded++;
        }

        double rmse(int h) {
            return Math.sqrt(squares[h] / (origins * (double) width));
        }

        double meanL2(int h) {
            return l2[h] / origins;
        }

        double within(int h) {
            return near[h] / (origins * (double) width);
        }

        static double sum(double[] v) {
            double s = 0;
            for (double x : v) {
                s += x;
            }
            return s;
        }

        double perAll(double[] v) {
            return sum(v) / (origins * (double) H * width);
        }
    }

    /**
     * The paired measures of one forecaster and target, changed level against
     * clean.
     */
    static final class Pair {
        final double[] dirty = new double[4], clean = new double[4];
        final long[] count = new long[4];
        double afterClean, afterSpiked, inf1, inf2, max;
        long after, n1, n2;
    }

    static final String[] BINS = { "excess 1st", "excess 2nd", "excess 3rd-4th", "excess later" };

    // ---- the rows every level scores

    static final int PLAIN = 0, REPAIRED = 1, ANCHORED = 2, READING = 3, IMC_ANCHOR = 4;

    static final class Row {
        final String name;
        final int kind, a, x; // a: plain or forest index; x: reading or correction index

        Row(String name, int kind, int a, int x) {
            this.name = name;
            this.kind = kind;
            this.a = a;
            this.x = x;
        }
    }

    static final int[] LAG_READINGS = { readingIndex("gm"), readingIndex("laplace"), readingIndex("gauss"),
            readingIndex("laplace-local"), readingIndex("gauss-local"), readingIndex("gmd1") };

    final List<Object[]> records = new ArrayList<>();

    void record(String experiment, String table, String row, String metric, double value) {
        records.add(new Object[] { experiment, table, row, metric, value });
    }

    /** One trial: one input of one seed and draw, every level in lockstep. */
    final class Trial {
        final Config c;
        final Input input;
        final double[][] cleanBlock;
        final double[] ridge;
        final int H, S, L, Q, M, G, P;
        final int k, draw;
        final long forestSeed, kafSeed;
        final List<Row> rows = new ArrayList<>();
        final String config;
        final int[] imcCorrections;
        final Lane[] lanes;

        Trial(Config c, Input input, double[][] clean, int k, int draw) {
            this.c = c;
            this.input = input;
            this.k = k;
            this.draw = draw;
            H = c.horizon;
            S = c.shingle;
            L = input.coordinates.length;
            Q = c.questions;
            M = c.forest ? c.transforms.length * c.fills.length : 0;
            G = c.lags.length;
            forestSeed = 16 + k + 1000L * draw;
            kafSeed = 20 + k + 1000L * draw;
            config = input.name + " S=" + S;
            int n = clean.length;
            cleanBlock = new double[n][L];
            for (int t = 0; t < n; t++) {
                for (int i = 0; i < L; i++) {
                    cleanBlock[t][i] = clean[t][input.coordinates[i]];
                }
            }
            ridge = new double[L];
            for (int i = 0; i < L; i++) {
                double sum = 0;
                for (int t = 0; t < n; t++) {
                    sum += Math.abs(cleanBlock[t][i]);
                }
                ridge[i] = 0.02 * sum / n;
            }
            imcCorrections = (c.anchors.length > 0) ? c.anchors : new int[] { LAPLACE_LOCAL };
            // the rows: plain, repaired, anchored, then per forest its readings and IMC's
            // corrections
            List<Forecaster> names = plainForecasters(c, L, kafSeed);
            P = names.size();
            for (int a = 0; a < P; a++) {
                rows.add(new Row(names.get(a).name(), PLAIN, a, -1));
            }
            if (c.repairsScalarInput() && P > 0) {
                for (int a = 0; a < P; a++) {
                    rows.add(new Row(names.get(a).name() + " [repaired]", REPAIRED, a, -1));
                }
                for (int a = 0; a < P; a++) {
                    for (int x : c.anchors) {
                        rows.add(new Row(names.get(a).name() + " [repaired] + " + READINGS[x].name, ANCHORED, a, x));
                    }
                }
            }
            for (int m = 0; m < M; m++) {
                for (int x : c.readings) {
                    if (fillOf(m) == 0 || READINGS[x].filled) {
                        rows.add(new Row(READINGS[x].name + suffix(m, READINGS[x].filled), READING, m, x));
                    }
                }
                for (int x : imcCorrections) {
                    rows.add(new Row("IMC + " + READINGS[x].name + suffix(m, true), IMC_ANCHOR, m, x));
                }
            }
            lanes = new Lane[c.noises.length * c.observations.length];
        }

        int fillOf(int m) {
            return m % c.fills.length;
        }

        TransformMethod transformOf(int m) {
            return c.transforms[m / c.fills.length];
        }

        String suffix(int m, boolean filled) {
            String s = "";
            if (filled && c.fills.length > 1) {
                s += " " + c.fills[fillOf(m)];
            }
            if (c.transforms.length > 1) {
                s += " [" + transformOf(m).name().toLowerCase() + "]";
            }
            return s;
        }

        void run(double[][] clean) {
            run(clean, null);
        }

        void run(double[][] clean, double[][] fine) {
            int O = c.observations.length;
            for (int l = 0; l < c.noises.length; l++) {
                Noise noise = c.noises[l];
                Change change = applyNoise(noise, clean, fine, c.spiked());
                for (int o = 0; o < O; o++) {
                    Observation observation = c.observations[o];
                    // a spike is an error of one measurement: it hits the primary coordinates alone
                    Change measured = (noise.paired() && !observation.all())
                            ? applyNoise(noise, clean, fine, observation.primaries())
                            : change;
                    if (noise.paired() && clean[0].length > 1) {
                        measured = spikesOn(measured, clean, relevant(observation));
                    }
                    if (observation.all()) {
                        lanes[l * O + o] = new Lane(noise, measured, observation.level(noise), null);
                        continue;
                    }
                    Change seen = new Change();
                    long[] clipped = new long[3];
                    seen.observed = observation.apply(measured.observed, clean, c.warm, DT * Math.max(1, c.lorenzEvery),
                            new Lorenz63(Lorenz63.Coordinates.SHIFTED), clipped);
                    seen.spikeAt = measured.spikeAt;
                    seen.spikeSize = measured.spikeSize;
                    lanes[l * O + o] = new Lane(noise, seen, observation.level(noise), clipped);
                }
            }
            int lastQuestion = c.warm - 1 + (Q - 1) * c.stride;
            long nextProgress = System.nanoTime() + 30_000_000_000L;
            for (int t = 0; t <= lastQuestion; t++) {
                if ((t & 63) == 0 && System.nanoTime() - nextProgress >= 0) {
                    System.out.printf("cast_stream | %s | stream replay | %d/%d input blocks consumed%n",
                            Thread.currentThread().getName(), t, lastQuestion + 1);
                    nextProgress = System.nanoTime() + 30_000_000_000L;
                }
                boolean question = t >= c.warm - 1 && (t - (c.warm - 1)) % c.stride == 0;
                for (Lane lane : lanes) {
                    lane.step(t, question);
                }
                if (question) {
                    // each lane against the clean lane of its own observation model
                    for (int l = O; l < lanes.length; l++) {
                        if (lanes[l].noise.paired()) {
                            pair(lanes[l % O], lanes[l], t);
                        }
                    }
                }
            }
            for (Lane lane : lanes) {
                lane.check();
            }
            for (Lane lane : lanes) {
                lane.record();
            }
        }

        Change applyNoise(Noise noise, double[][] clean, double[][] fine, int[] coordinates) {
            if (fine == null || noise.clean()) {
                return noise.apply(clean, c, k, draw, c.warm, coordinates);
            }
            int fineWarm = 1 + (c.warm - 1) * c.lorenzEvery;
            Change change = noise.apply(fine, c, k, draw, fineWarm, coordinates);
            change.observed = subsample(change.observed, c.lorenzEvery);
            // The caller rebuilds spike indices on the observed grid in spikesOn.
            return change;
        }

        // the measured coordinates whose spikes can reach this input under the model:
        // the input's own, and every primary once the input reads a formed coordinate
        int[] relevant(Observation observation) {
            boolean formed = false;
            for (int j : input.coordinates) {
                formed |= j < 3 && !observation.primary[j];
            }
            if (formed) {
                return observation.primaries();
            }
            return input.coordinates;
        }

        // the spikes of a change at the given coordinates alone: the times at which one
        // of them differs from the clean state, and the largest such difference
        Change spikesOn(Change change, double[][] clean, int[] coordinates) {
            List<Integer> at = new ArrayList<>();
            List<Double> size = new ArrayList<>();
            for (int t = 0; t < clean.length; t++) {
                double d = 0;
                for (int j : coordinates) {
                    double e = change.observed[t][j] - clean[t][j];
                    d = (Math.abs(e) > Math.abs(d)) ? e : d;
                }
                if (d != 0) {
                    at.add(t);
                    size.add(d);
                }
            }
            Change restricted = new Change();
            restricted.observed = change.observed;
            restricted.marks = change.marks;
            restricted.spikeAt = at.stream().mapToInt(Integer::intValue).toArray();
            restricted.spikeSize = size.stream().mapToDouble(Double::doubleValue).toArray();
            return restricted;
        }

        // the changed level against the clean one at the same origin
        void pair(Lane clean, Lane changed, int t) {
            int m = c.pairSeason();
            Change ch = changed.change;
            if (changed.noise.kind.equals("single")) {
                int j = Arrays.binarySearch(ch.spikeAt, t);
                if (j < 0) {
                    j = -j - 2; // the latest spike at or before t
                }
                if (j < 0 || t - ch.spikeAt[j] >= 2 * m) {
                    return;
                }
                int since = t - ch.spikeAt[j];
                double size = Math.abs(ch.spikeSize[j]);
                for (int r = 0; r < rows.size(); r++) {
                    double[] f0 = clean.current[r], f1 = changed.current[r];
                    for (int g = 0; g < input.targets.length; g++) {
                        Pair p = changed.pairs[r][g];
                        for (int h = 0; h < H; h++) {
                            for (int i : input.targetAt[g]) {
                                double truth = cleanBlock[t + h + 1][i];
                                double inf = (f1[h * L + i] - f0[h * L + i]) / size;
                                if (since < m) {
                                    double e0 = f0[h * L + i] - truth, e1 = f1[h * L + i] - truth;
                                    p.afterClean += e0 * e0;
                                    p.afterSpiked += e1 * e1;
                                    p.after++;
                                    p.inf1 += inf * inf;
                                    p.n1++;
                                    p.max = Math.max(p.max, Math.abs(inf));
                                } else {
                                    p.inf2 += inf * inf;
                                    p.n2++;
                                }
                            }
                        }
                    }
                }
                return;
            }
            int since = changed.since[t];
            if (since < 0) {
                return;
            }
            int bin = (since < m) ? 0 : (since < 2 * m) ? 1 : (since < 4 * m) ? 2 : 3;
            for (int r = 0; r < rows.size(); r++) {
                for (int g = 0; g < input.targets.length; g++) {
                    Pair p = changed.pairs[r][g];
                    p.dirty[bin] += changed.acc[r][g].lastMsq;
                    p.clean[bin] += clean.acc[r][g].lastMsq;
                    p.count[bin]++;
                }
            }
        }

        /** One level: its observed stream and every forecaster on it. */
        final class Lane {
            final Noise noise;
            final Change change;
            final String label;
            final double[][] block;
            final int[] since; // steps since the latest spike at or before t, -1 before the first
            final List<Forecaster> plain, repaired;
            final double[] repairedBlock;
            long repairs, spikeInputs, repairedSpikes;
            final EnergyCast[] forests;
            final ForecastDescriptor[] desc;
            final long[] processNanos, rebuildNanos;
            long rebuilds;
            final LaggedEnergyCast[] lagged;
            final double[][][] lagSquares, lagL2;
            final long[][] lagAnswered, lagFallbacks, lagNanos;
            final float[] shingle;
            final ExtrapolatorCorrector[][] anchorCorr, imcCorr;
            final float[][][] anchorInto, imcInto;
            final long[][] anchorBlend, imcBlend;
            boolean anchorsIssued;
            final boolean[] imcIssued;
            final double[][] repF;
            final float[][] repFloat;
            final long[] repNanos;
            // the forests' readings at this step: values, time of the read, fallback
            final RangeVector[][] cache;
            final long[][] stamp, took;
            final boolean[][] fell;
            final int[] prefixLengths;
            final ErrorHandler[][] handler;
            final RangeVector[][] published;
            final Acc[][] acc;
            final Pair[][] pairs;
            final double[][] current;
            final long[] nanos, fallbacks, answered;
            final long[][] prefixLengthCounts;
            final double[][] weights;
            final long[] weighed;

            // per secondary coordinate, the blocks whose derived value was clipped; null
            // when all are measured
            final long[] clipped;

            Lane(Noise noise, Change change, String level, long[] clipped) {
                this.noise = noise;
                this.change = change;
                this.clipped = clipped;
                label = c.stream + ", noise " + level;
                int n = change.observed.length;
                block = new double[n][L];
                for (int t = 0; t < n; t++) {
                    for (int i = 0; i < L; i++) {
                        block[t][i] = change.observed[t][input.coordinates[i]];
                    }
                }
                since = new int[n];
                int latest = -1, next = 0;
                for (int t = 0; t < n; t++) {
                    while (next < change.spikeAt.length && change.spikeAt[next] <= t) {
                        latest = change.spikeAt[next++];
                    }
                    since[t] = (latest < 0) ? -1 : t - latest;
                }
                plain = plainForecasters(c, L, kafSeed);
                boolean repair = c.repairsScalarInput() && P > 0 && M > 0;
                boolean anchors = repair && c.anchors.length > 0;
                repaired = repair ? plainForecasters(c, L, kafSeed) : null;
                repairedBlock = new double[L];
                forests = new EnergyCast[M];
                desc = new ForecastDescriptor[M];
                processNanos = new long[M];
                rebuildNanos = new long[M];
                for (int m = 0; m < M; m++) {
                    var builder = EnergyCast.builder().imputeConfig(ImputeConfig.of(c.fills[fillOf(m)]))
                            .dimensions(S * L).shingleSize(S).numberOfTrees(c.trees).sampleSize(c.sample)
                            .randomSeed(forestSeed).forecastHorizon(H).transformMethod(transformOf(m))
                            .errorHorizon(Math.min(1024, Math.max(c.sample, 2 * H)));
                    if (c.life > 0) {
                        builder.timeDecay(1.0 / c.life);
                    }
                    forests[m] = EnergyCast.build(builder, Rule.CORRECTED);
                    forests[m].setCorrection(Context.ALIGNED);
                    forests[m].setBandwidthFraction(c.bandwidthFraction);
                    forests[m].setExtentDial(c.extentDial);
                    forests[m].setGmdBudget(c.gmdSteps, c.gmdKappa);
                    if (change.marks != null) {
                        forests[m].setMarkPerturbation(change.marks);
                    }
                }
                lagged = new LaggedEnergyCast[G];
                for (int g = 0; g < G; g++) {
                    var builder = EnergyCast.builder().dimensions(S * L).shingleSize(S).numberOfTrees(c.trees)
                            .sampleSize(c.sample).randomSeed(forestSeed).forecastHorizon(c.lags[g])
                            .transformMethod(TransformMethod.NONE)
                            .errorHorizon(Math.min(1024, Math.max(c.sample, 2 * c.lags[g])));
                    if (c.life > 0) {
                        builder.timeDecay(1.0 / c.life);
                    }
                    lagged[g] = LaggedEnergyCast.build(builder, Rule.PROBE, c.lags[g]);
                    if (change.marks != null) {
                        lagged[g].setMarkPerturbation(change.marks);
                    }
                }
                int R = LAG_READINGS.length, T = input.targets.length;
                lagSquares = new double[G][R][T];
                lagL2 = new double[G][R][T];
                lagAnswered = new long[G][R];
                lagFallbacks = new long[G][R];
                lagNanos = new long[G][R];
                shingle = new float[S * L];
                int X = c.anchors.length, Y = imcCorrections.length;
                anchorCorr = new ExtrapolatorCorrector[anchors ? P : 0][X];
                anchorInto = new float[anchors ? P : 0][X][H * L];
                anchorBlend = new long[anchors ? P : 0][X];
                for (ExtrapolatorCorrector[] a : anchorCorr) {
                    for (int x = 0; x < X; x++) {
                        a[x] = corrector();
                    }
                }
                imcCorr = new ExtrapolatorCorrector[M][Y];
                imcInto = new float[M][Y][H * L];
                imcBlend = new long[M][Y];
                imcIssued = new boolean[M];
                for (ExtrapolatorCorrector[] a : imcCorr) {
                    for (int x = 0; x < Y; x++) {
                        a[x] = corrector();
                    }
                }
                repF = new double[repair ? P : 0][H * L];
                repFloat = new float[anchors ? P : 0][H * L];
                repNanos = new long[repair ? P : 0];
                cache = new RangeVector[M][READINGS.length];
                stamp = new long[M][READINGS.length];
                took = new long[M][READINGS.length];
                fell = new boolean[M][READINGS.length];
                prefixLengths = new int[M];
                for (long[] s : stamp) {
                    Arrays.fill(s, -1);
                }
                handler = new ErrorHandler[M][READINGS.length];
                published = new RangeVector[M][READINGS.length];
                if (c.intervals) {
                    for (int m = 0; m < M; m++) {
                        for (int x : c.readings) {
                            if (fillOf(m) == 0 || READINGS[x].filled) {
                                handler[m][x] = ErrorHandler.builder().dimensions(S * L).shingleSize(S)
                                        .forecastHorizon(H).errorHorizon(forests[m].getErrorHorizon()).percentile(0.1)
                                        .useRCF(false).build();
                                published[m][x] = new RangeVector(H * L);
                            }
                        }
                    }
                }
                int F = rows.size();
                acc = new Acc[F][T];
                pairs = new Pair[F][T];
                for (int r = 0; r < F; r++) {
                    for (int g = 0; g < T; g++) {
                        acc[r][g] = new Acc(H, input.targetAt[g].length);
                        pairs[r][g] = new Pair();
                    }
                }
                current = new double[F][H * L];
                nanos = new long[F];
                fallbacks = new long[F];
                answered = new long[F];
                prefixLengthCounts = new long[F][];
                for (int r = 0; r < F; r++) {
                    Row row = rows.get(r);
                    if (row.kind == READING && EnergyCast.readsContinuationPrefix(READINGS[row.x].rule)) {
                        prefixLengthCounts[r] = new long[H + 1];
                    }
                }
                weights = new double[F][H];
                weighed = new long[F];
            }

            ExtrapolatorCorrector corrector() {
                return ExtrapolatorCorrector.builder().inputLength(L).forecastHorizon(H)
                        .errorHorizon(Math.max(c.sample, 2 * H)).minimumErrors(EnergyCast.MIN_ERRORS_TO_CORRECT)
                        .build();
            }

            // a reading of forest m at step t, read once per step
            RangeVector get(int m, int x, int t) {
                if (stamp[m][x] != t) {
                    long start = System.nanoTime();
                    RangeVector v = read(forests[m], READINGS[x], H);
                    took[m][x] = System.nanoTime() - start;
                    fell[m][x] = forests[m].lastForecastFellBack();
                    if (EnergyCast.readsContinuationPrefix(READINGS[x].rule)) {
                        prefixLengths[m] = forests[m].getLastContinuationPrefixLength();
                    }
                    if (cache[m][x] == null) {
                        cache[m][x] = new RangeVector(v);
                    } else {
                        copy(v, cache[m][x]);
                    }
                    stamp[m][x] = t;
                }
                return cache[m][x];
            }

            void step(int t, boolean question) {
                double[] b = block[t];
                // Each lagged forest is queried with the current shingle.
                for (int g = 0; g < G; g++) {
                    if (t - c.lagDelay >= 0) {
                        lagged[g].process(block[t - c.lagDelay], t - c.lagDelay);
                    }
                    if (question) {
                        int h = c.lags[g];
                        for (int i = 0; i < S; i++) {
                            for (int j = 0; j < L; j++) {
                                shingle[i * L + j] = (float) block[t - S + 1 + i][j];
                            }
                        }
                        lagged[g].setQuery(shingle);
                        for (int r = 0; r < LAG_READINGS.length; r++) {
                            long start = System.nanoTime();
                            Reading reading = READINGS[LAG_READINGS[r]];
                            float[] v = lagged[g].forecast(reading.rule, h, Context.OBSERVED, 1.0).rangeVector.values;
                            lagNanos[g][r] += System.nanoTime() - start;
                            lagFallbacks[g][r] += lagged[g].lastForecastFellBack() ? 1 : 0;
                            lagAnswered[g][r]++;
                            for (int q = 0; q < input.targets.length; q++) {
                                double sq = 0;
                                for (int i : input.targetAt[q]) {
                                    double e = v[(h - 1) * L + i] - cleanBlock[t + h][i];
                                    sq += e * e;
                                }
                                lagSquares[g][r][q] += sq;
                                lagL2[g][r][q] += Math.sqrt(sq);
                            }
                        }
                    }
                }
                for (Forecaster f : plain) {
                    f.update(b);
                }
                // the correctors settle this input before they issue again
                if (anchorsIssued) {
                    for (ExtrapolatorCorrector[] a : anchorCorr) {
                        for (ExtrapolatorCorrector x : a) {
                            x.update(b, true);
                        }
                    }
                }
                for (int m = 0; m < M; m++) {
                    if (imcIssued[m]) {
                        for (ExtrapolatorCorrector x : imcCorr[m]) {
                            x.update(b, true);
                        }
                    }
                    long start = System.nanoTime();
                    desc[m] = forests[m].process(b, t);
                    if (question) {
                        processNanos[m] += System.nanoTime() - start;
                    }
                    if (c.intervals) {
                        for (ErrorHandler e : handler[m]) {
                            if (e != null && e.getSequenceIndex() > 0) {
                                e.updateActuals(b, desc[m].getPostDeviations());
                            }
                        }
                    }
                }
                // the repaired input: the first forest's expected value of an input it flags
                if (repaired != null) {
                    System.arraycopy(b, 0, repairedBlock, 0, L);
                    ForecastDescriptor d = desc[0];
                    boolean spike = c.repairInputs && since[t] == 0;
                    if (spike) {
                        spikeInputs++;
                    }
                    if (d.getAnomalyGrade() > 0 && d.getRelativeIndex() == 0 && d.isExpectedValuesPresent()) {
                        repairedBlock[0] = d.getExpectedValuesList()[0][0];
                        repairs++;
                        if (spike) {
                            repairedSpikes++;
                        }
                    }
                    for (Forecaster f : repaired) {
                        f.update(repairedBlock);
                    }
                }
                // each forest's IMC corrected by its own readings, at every step
                for (int m = 0; m < M; m++) {
                    if (!forests[m].getForest().isOutputReady()) {
                        continue;
                    }
                    float[] imc = get(m, IMC, t).values;
                    for (int y = 0; y < imcCorrections.length; y++) {
                        float[] x = get(m, imcCorrections[y], t).values;
                        long start = System.nanoTime();
                        imcCorr[m][y].issue(imc, x, imcInto[m][y]);
                        imcBlend[m][y] = System.nanoTime() - start;
                    }
                    imcIssued[m] = true;
                }
                // the anchors on the repaired input, corrected by the first forest
                boolean anchorsReady = repaired != null && forests[0].getForest().isOutputReady();
                for (int a = 0; anchorsReady && a < P; a++) {
                    anchorsReady = repaired.get(a).ready();
                }
                if (anchorsReady) {
                    for (int a = 0; a < P; a++) {
                        long start = System.nanoTime();
                        repaired.get(a).forecast(repF[a]);
                        repNanos[a] = System.nanoTime() - start;
                        if (c.anchors.length > 0) {
                            for (int i = 0; i < H * L; i++) {
                                repFloat[a][i] = (float) repF[a][i];
                            }
                        }
                        for (int y = 0; y < c.anchors.length; y++) {
                            float[] x = get(0, c.anchors[y], t).values;
                            start = System.nanoTime();
                            anchorCorr[a][y].issue(repFloat[a], x, anchorInto[a][y]);
                            anchorBlend[a][y] = System.nanoTime() - start;
                        }
                    }
                    anchorsIssued = true;
                }
                // the intervals: every reading issued to its handler at every step
                if (c.intervals) {
                    for (int m = 0; m < M; m++) {
                        if (!forests[m].getForest().isOutputReady()) {
                            continue;
                        }
                        double[] last = forests[m].getPreprocessor()
                                .getShingledInput(forests[m].getPreprocessor().getShingleSize() - 1);
                        for (int x = 0; x < READINGS.length; x++) {
                            if (handler[m][x] == null) {
                                continue;
                            }
                            copy(get(m, x, t), published[m][x]);
                            handler[m][x].calibrate(last, Calibration.SIMPLE, published[m][x]);
                            handler[m][x].updateForecasts(published[m][x]);
                        }
                    }
                }
                if (!question) {
                    return;
                }
                // the question: every row's forecast, scored
                for (int r = 0; r < rows.size(); r++) {
                    Row row = rows.get(r);
                    double[] f = current[r];
                    switch (row.kind) {
                    case PLAIN: {
                        Forecaster p = plain.get(row.a);
                        if (!p.ready()) {
                            continue;
                        }
                        long start = System.nanoTime();
                        p.forecast(f);
                        nanos[r] += System.nanoTime() - start;
                        break;
                    }
                    case REPAIRED:
                        if (!anchorsReady) {
                            continue;
                        }
                        System.arraycopy(repF[row.a], 0, f, 0, H * L);
                        nanos[r] += repNanos[row.a];
                        break;
                    case ANCHORED: {
                        if (!anchorsReady) {
                            continue;
                        }
                        int y = indexOf(c.anchors, row.x);
                        toDouble(anchorInto[row.a][y], f);
                        nanos[r] += repNanos[row.a] + took[0][row.x] + anchorBlend[row.a][y];
                        fallbacks[r] += fell[0][row.x] ? 1 : 0;
                        weigh(r, anchorCorr[row.a][y]);
                        break;
                    }
                    case READING: {
                        int m = row.a;
                        if (!forests[m].getForest().isOutputReady()) {
                            continue;
                        }
                        toDouble(get(m, row.x, t).values, f);
                        nanos[r] += took[m][row.x];
                        fallbacks[r] += (READINGS[row.x].rule != Rule.IMPUTE && fell[m][row.x]) ? 1 : 0;
                        if (prefixLengthCounts[r] != null) {
                            prefixLengthCounts[r][prefixLengths[m]]++;
                        }
                        if (c.timing && row.x == CORRECTOR) {
                            // an uncached corrected forecast, from the observed query
                            long start = System.nanoTime();
                            forests[m].forecast(Rule.CORRECTED, H, Context.OBSERVED, 1.0);
                            nanos[r] += System.nanoTime() - start - took[m][row.x];
                        }
                        break;
                    }
                    default: { // IMC_ANCHOR
                        int m = row.a;
                        if (!imcIssued[m]) {
                            continue;
                        }
                        int y = indexOf(imcCorrections, row.x);
                        toDouble(imcInto[m][y], f);
                        nanos[r] += took[m][IMC] + took[m][row.x] + imcBlend[m][y];
                        fallbacks[r] += fell[m][row.x] ? 1 : 0;
                        weigh(r, imcCorr[m][y]);
                        break;
                    }
                    }
                    answered[r]++;
                    for (int g = 0; g < input.targets.length; g++) {
                        acc[r][g].add(f, L, input.targetAt[g], cleanBlock, t, ridge);
                        if (c.intervals && row.kind == READING && published[row.a][row.x] != null) {
                            acc[r][g].band(published[row.a][row.x], L, input.targetAt[g], cleanBlock, t);
                        }
                    }
                }
                if (c.timing && answered.length > 0 && (answered[0] % 50) == 1) {
                    // the trees' sums rebuilt from scratch, which the forest never does; nothing
                    // changes
                    for (int m = 0; m < M; m++) {
                        long start = System.nanoTime();
                        for (RandomCutTree tree : TreeReferenceSums.trees(forests[m].getForest())) {
                            ((ContextTree) tree).refreshAll();
                        }
                        rebuildNanos[m] += System.nanoTime() - start;
                    }
                    rebuilds++;
                }
            }

            void weigh(int r, ExtrapolatorCorrector corrector) {
                for (int h = 0; h < H; h++) {
                    double w = 0;
                    for (int j = 0; j < L; j++) {
                        w += corrector.getWeight(h, j) / L;
                    }
                    weights[r][h] += w;
                }
                weighed[r]++;
            }

            // every forecaster must have answered every question
            void check() {
                for (int g = 0; g < G; g++) {
                    for (int r = 0; r < LAG_READINGS.length; r++) {
                        if (lagAnswered[g][r] != Q) {
                            throw new IllegalStateException(
                                    READINGS[LAG_READINGS[r]].name + ", lag " + c.lags[g] + " [" + config + "] at "
                                            + label + " answered " + lagAnswered[g][r] + " of " + Q + " questions");
                        }
                    }
                }
                for (int r = 0; r < rows.size(); r++) {
                    if (answered[r] != Q) {
                        throw new IllegalStateException(rows.get(r).name + " [" + config + "] at " + label
                                + " answered " + answered[r] + " of " + Q + " questions");
                    }
                }
            }

            void record() {
                for (int r = 0; r < rows.size(); r++) {
                    Row row = rows.get(r);
                    String name = row.name + " [" + config + "]";
                    for (int g = 0; g < input.targets.length; g++) {
                        String table = label + " target " + input.targets[g];
                        Acc e = acc[r][g];
                        for (int h : c.leads) {
                            CastStream.this.record("error", table, name, "RMSE h=" + h, e.rmse(h - 1));
                        }
                        for (int h : c.leads) {
                            CastStream.this.record("error", table, name, "L2 h=" + h, e.meanL2(h - 1));
                        }
                        for (int h : c.leads) {
                            CastStream.this.record("error", table, name, "within h=" + h, e.within(h - 1));
                        }
                        CastStream.this.record("error", table, name, "RMSE, all leads", Math.sqrt(e.perAll(e.squares)));
                        CastStream.this.record("error", table, name, "MAE, all leads", e.perAll(e.abs));
                        CastStream.this.record("error", table, name, "L2, all leads",
                                Acc.sum(e.l2) / (e.origins * (double) H));
                        CastStream.this.record("error", table, name, "within, all leads", e.perAll(e.near));
                        CastStream.this.record("error", table, name, "bias, all leads", e.perAll(e.signed));
                        if (e.banded > 0) {
                            double c0 = e.banded * (double) H * e.width;
                            CastStream.this.record("interval", table, name, "coverage, all leads",
                                    Acc.sum(e.covered) / c0);
                            CastStream.this.record("interval", table, name, "width, all leads", Acc.sum(e.spread) / c0);
                        }
                        if (c.paths) {
                            for (int h = 1; h <= H; h++) {
                                CastStream.this.record("path", table, name, "RMSE h=" + h, e.rmse(h - 1));
                                CastStream.this.record("path", table, name, "within h=" + h, e.within(h - 1));
                            }
                        }
                        Pair p = pairs[r][g];
                        if (noise.paired() && !noise.kind.equals("single")) {
                            for (int bin = 0; bin < BINS.length; bin++) {
                                if (p.count[bin] > 0) {
                                    CastStream.this.record("excess", table, name, BINS[bin],
                                            Math.sqrt(p.dirty[bin] / p.count[bin])
                                                    - Math.sqrt(p.clean[bin] / p.count[bin]));
                                }
                            }
                        }
                        if (noise.kind.equals("single") && p.after > 0) {
                            CastStream.this.record("influence", table, name, "after, clean",
                                    Math.sqrt(p.afterClean / p.after));
                            CastStream.this.record("influence", table, name, "after, spiked",
                                    Math.sqrt(p.afterSpiked / p.after));
                            CastStream.this.record("influence", table, name, "influence 1", Math.sqrt(p.inf1 / p.n1));
                            CastStream.this.record("influence", table, name, "max", p.max);
                            if (p.n2 > 0) {
                                CastStream.this.record("influence", table, name, "influence 2",
                                        Math.sqrt(p.inf2 / p.n2));
                            }
                        }
                    }
                    CastStream.this.record("cost", label, name, "forecast ms", nanos[r] / 1e6 / Q);
                    if (row.kind == READING || row.kind == ANCHORED || row.kind == IMC_ANCHOR) {
                        // the share of the questions at which the reading (the correction's
                        // reading) answered with IMC instead
                        String metric = EnergyCast.readsContinuationPrefix(READINGS[row.x].rule) ? "share using any IMC"
                                : "share answered by IMC";
                        CastStream.this.record("fallback", label, name, metric, fallbacks[r] / (double) Q);
                    }
                    if (prefixLengthCounts[r] != null) {
                        long reaching = 0;
                        for (int h = H; h > 0; h--) {
                            reaching += prefixLengthCounts[r][h];
                            CastStream.this.record("support", label, name, "analog share h=" + h,
                                    reaching / (double) Q);
                        }
                    }
                    if (weighed[r] > 0) {
                        for (int h : c.leads) {
                            CastStream.this.record("weight", label, name, "anchor weight h=" + h,
                                    weights[r][h - 1] / weighed[r]);
                        }
                    }
                }
                for (int m = 0; m < M; m++) {
                    String name = "forest" + suffix(m, true) + " [" + config + "]";
                    CastStream.this.record("cost", label, name, "forecast ms", processNanos[m] / 1e6 / Q);
                    if (c.timing && rebuilds > 0) {
                        CastStream.this.record("rebuild", label, name, "sums rebuilt ms",
                                rebuildNanos[m] / 1e6 / rebuilds);
                    }
                }
                if (repaired != null) {
                    String name = "forest" + suffix(0, true) + " [" + config + "]";
                    CastStream.this.record("repair", label, name, "inputs repaired", repairs);
                    if (c.repairInputs && spikeInputs > 0) {
                        CastStream.this.record("repair", label, name, "injected spike inputs", spikeInputs);
                        CastStream.this.record("repair", label, name, "spike inputs repaired", repairedSpikes);
                    }
                }
                for (int j = 0; clipped != null && j < clipped.length; j++) {
                    if (clipped[j] >= 0) {
                        CastStream.this.record("derived", label,
                                "derived " + Observation.NAMES.charAt(j) + " [" + config + "]", "share clipped",
                                clipped[j] / (double) change.observed.length);
                    }
                }
                for (int g = 0; g < G; g++) {
                    int h = c.lags[g];
                    for (int r = 0; r < LAG_READINGS.length; r++) {
                        String name = READINGS[LAG_READINGS[r]].name + ", lag " + h + " [" + config + "]";
                        for (int q = 0; q < input.targets.length; q++) {
                            String table = label + " target " + input.targets[q];
                            CastStream.this.record("error", table, name, "RMSE h=" + h,
                                    Math.sqrt(lagSquares[g][r][q] / (Q * (double) input.targetAt[q].length)));
                            CastStream.this.record("error", table, name, "L2 h=" + h, lagL2[g][r][q] / Q);
                        }
                        CastStream.this.record("cost", label, name, "forecast ms", lagNanos[g][r] / 1e6 / Q);
                        CastStream.this.record("fallback", label, name, "share answered by IMC",
                                lagFallbacks[g][r] / (double) Q);
                    }
                }
            }
        }
    }

    static int indexOf(int[] list, int x) {
        for (int i = 0; i < list.length; i++) {
            if (list[i] == x) {
                return i;
            }
        }
        throw new IllegalStateException("no " + x);
    }

    static void copy(RangeVector from, RangeVector into) {
        System.arraycopy(from.values, 0, into.values, 0, into.values.length);
        System.arraycopy(from.upper, 0, into.upper, 0, into.upper.length);
        System.arraycopy(from.lower, 0, into.lower, 0, into.lower.length);
    }

    static void toDouble(float[] v, double[] into) {
        for (int i = 0; i < into.length; i++) {
            into[i] = v[i];
        }
    }

    // ---- the run

    void run(String[] args) throws Exception {
        ProcessHandle process = ProcessHandle.current();
        String launch = process.info().commandLine()
                .orElseGet(() -> System.getProperty("sun.java.command", "cast_stream"));
        System.out.printf("cast_stream | launch | pid=%d | %s%n", process.pid(), launch);
        for (String key : System.getProperties().stringPropertyNames()) {
            checkArgument(!key.startsWith("cast.") || KNOWN.contains(key), "unknown property " + key);
        }
        checkArgument(args.length == 1,
                "usage: CastStream [periodic|monthly|taxi|sine|rule|shift|l63|l96-5|l96-6.9|l96-10]");
        Config c = new Config();
        c.stream = args[0];
        boolean lorenz = c.stream.equals("l63") || c.stream.startsWith("l96");
        boolean values = Set.of("periodic", "monthly", "taxi", "sine", "rule", "shift").contains(c.stream);
        checkArgument(values || lorenz, "no stream " + c.stream);
        if (c.stream.startsWith("l96")) {
            forcing(c.stream);
        }
        boolean taxi = c.stream.equals("taxi");
        c.season = Map.of("periodic", 24, "monthly", 30, "taxi", 48, "sine", 60, "shift", 24).getOrDefault(c.stream, 0);
        c.prophetPeriods = c.stream.equals("monthly") ? new double[] { 30.5 }
                : taxi ? new double[] { 48, 336 } : (c.season > 0) ? new double[] { c.season } : new double[0];
        c.prophetOrders = c.stream.equals("monthly") ? new int[] { 5 }
                : taxi ? new int[] { 4, 3 } : (c.season > 0) ? new int[] { 4 } : new int[0];
        c.prophetWindow = taxi ? 3 * 336 : 10 * Math.max(1, c.season);
        c.taxi = stringProperty("cast.taxi", "nyc_taxi.csv");
        c.seeds = intProperty("cast.seeds", 10);
        c.firstSeed = intProperty("cast.firstSeed", 1);
        c.draws = intProperty("cast.draws", 1);
        c.threads = intProperty("cast.threads", Runtime.getRuntime().availableProcessors());
        c.warm = intProperty("cast.warm", lorenz ? 300 : taxi ? 2000 : 1500);
        c.horizon = intProperty("cast.horizon", lorenz ? 16
                : Map.of("taxi", 48, "monthly", 31, "periodic", 24, "sine", 6, "rule", 3, "shift", 6).get(c.stream));
        c.shingle = intProperty("cast.shingle", lorenz ? 16
                : Map.of("taxi", 48, "monthly", 24, "periodic", 24, "sine", 16, "rule", 6, "shift", 24).get(c.stream));
        c.stride = intProperty("cast.stride", 1);
        if (System.getProperty("cast.lorenzEvery") != null) {
            c.lorenzEvery = intProperty("cast.lorenzEvery", 1);
            checkArgument(lorenz && c.lorenzEvery > 0,
                    "cast.lorenzEvery is a positive number of integration steps, on a Lorenz stream");
        }
        c.spikeEvery = intProperty("cast.spikeEvery", 0);
        checkArgument(c.spikeEvery == 0 || (c.lorenzEvery > 0 && c.spikeEvery > 0 && c.spikeEvery % c.lorenzEvery == 0),
                "cast.spikeEvery must be a positive multiple of cast.lorenzEvery");
        int defaultLength = lorenz ? 0 : taxi ? Files.readAllLines(Paths.get(c.taxi)).size() - 1 : 6000;
        int defaultQuestions = lorenz ? 100 : (defaultLength - c.horizon - c.warm) / c.stride + 1;
        c.questions = intProperty("cast.questions", defaultQuestions);
        c.length = intProperty("cast.length",
                lorenz ? c.warm + (c.questions - 1) * c.stride + c.horizon + 1 : defaultLength);
        c.leads = intList("cast.leads", "1," + c.horizon);
        c.inputs = stringProperty("cast.inputs", c.stream.equals("l63") ? "x,xyz" : lorenz ? "slow" : "value")
                .split(",");
        String[] noiseSpecs = stringProperty("cast.noise", "0").split(",");
        c.noises = new Noise[noiseSpecs.length];
        for (int i = 0; i < noiseSpecs.length; i++) {
            c.noises[i] = new Noise(noiseSpecs[i]);
            Noise noise = c.noises[i];
            if (c.lorenzEvery > 0 && noise.paired()) {
                checkArgument(c.spikeEvery > 0 && !noise.kind.equals("marks"),
                        "spaced observation spikes require cast.spikeEvery; marks require unspaced observations");
                checkArgument(noise.first % c.spikeEvery == 0 && noise.rate % c.spikeEvery == 0,
                        "spike schedule times must be multiples of cast.spikeEvery");
                checkArgument((long) c.horizon * c.lorenzEvery % c.spikeEvery == 0,
                        "forecast horizon must span whole spike grid intervals");
            }
        }
        String[] observationSpecs = stringProperty("cast.observations", "all").split(",");
        c.observations = new Observation[observationSpecs.length];
        Set<String> observationLabels = new TreeSet<>();
        for (int i = 0; i < observationSpecs.length; i++) {
            c.observations[i] = new Observation(observationSpecs[i]);
            checkArgument(observationLabels.add(c.observations[i].label),
                    "cast.observations: " + c.observations[i].label + " twice");
        }
        if (c.observations.length > 1 || !c.observations[0].all()) {
            checkArgument(c.stream.equals("l63"), "cast.observations is for l63");
            for (Noise noise : c.noises) {
                checkArgument(!noise.kind.equals("marks"),
                        "cast.observations observes the stream; marks perturb the" + " stored continuations");
            }
        }
        c.sample = intProperty("cast.sample", lorenz ? c.warm : 256);
        c.trees = intProperty("cast.trees", 50);
        c.life = intProperty("cast.life", 0);
        String[] transforms = stringProperty("cast.transform", "NORMALIZE").split(",");
        c.transforms = new TransformMethod[transforms.length];
        for (int i = 0; i < transforms.length; i++) {
            try {
                c.transforms[i] = TransformMethod.valueOf(transforms[i].trim());
            } catch (IllegalArgumentException e) {
                throw new IllegalArgumentException("cast.transform: no transform " + transforms[i]);
            }
        }
        String[] fills = stringProperty("cast.fills", "MEDIAN").split(",");
        c.fills = new ImputeConfig.Combination[fills.length];
        for (int i = 0; i < fills.length; i++) {
            try {
                c.fills[i] = ImputeConfig.Combination.valueOf(fills[i].trim());
            } catch (IllegalArgumentException e) {
                throw new IllegalArgumentException("cast.fills: no fill " + fills[i]);
            }
        }
        c.refit = intProperty("cast.refit", (c.season > 0) ? c.season : 1);
        c.window = intProperty("cast.window", (c.season > 0) ? 10 * c.season : c.warm);
        c.arOrder = intProperty("cast.arOrder", c.shingle);
        c.prophetEvery = intProperty("cast.prophetEvery", 1);
        c.kafFeatures = intProperty("cast.kafFeatures", lorenz ? 0 : 192);
        c.kafRefit = intProperty("cast.kafRefit", c.refit);
        c.kafWindow = intProperty("cast.kafWindow", c.warm);
        c.classical = boolProperty("cast.classical", true);
        c.kaf = boolProperty("cast.kaf", true);
        c.forest = boolProperty("cast.forest", true);
        c.paths = boolProperty("cast.paths", false);
        c.intervals = boolProperty("cast.intervals", false);
        c.timing = boolProperty("cast.timing", false);
        c.repairInputs = boolProperty("cast.repairInputs", false);
        String[] readings = stringProperty("cast.readings",
                "rcfcaster,imc,gm,corrector,laplace,gauss,laplace-local,gauss-local,gmd1").split(",");
        TreeSet<Integer> chosen = new TreeSet<>(); // in the order of READINGS
        for (String r : readings) {
            chosen.add(readingIndex(r.trim()));
        }
        c.readings = chosen.stream().mapToInt(Integer::intValue).toArray();
        String anchors = System.getProperty("cast.anchors", "").trim();
        List<Integer> corrections = new ArrayList<>();
        for (String r : anchors.isEmpty() ? new String[0] : anchors.split(",")) {
            int x = readingIndex(r.trim());
            checkArgument(!READINGS[x].filled, "cast.anchors: " + r + " completes a masked block; a correction"
                    + " reads the stored continuations");
            checkArgument(!corrections.contains(x), "cast.anchors: " + r + " twice");
            corrections.add(x);
        }
        c.anchors = corrections.stream().mapToInt(Integer::intValue).toArray();
        String lags = System.getProperty("cast.lags", "").trim();
        c.lags = lags.isEmpty() ? new int[0] : intList("cast.lags", lags);
        c.lagDelay = intProperty("cast.lagDelay", 0);
        c.bandwidthFraction = doubleProperty("cast.bandwidthFraction", 0.05);
        c.extentDial = doubleProperty("cast.extentDial", 0.1);
        c.gmdSteps = intProperty("cast.gmdSteps", -1);
        c.gmdKappa = doubleProperty("cast.gmdKappa", 1.0);
        // the settings must make sense together
        checkArgument(c.lagDelay >= 0, "cast.lagDelay is a number of blocks, 0 or more");
        for (int h : c.lags) {
            checkArgument(h >= 1 && h <= c.horizon, "the lags must be leads in [1, " + c.horizon + "]");
        }
        checkArgument(c.seeds > 0 && c.draws > 0 && c.threads > 0, "seeds, draws and threads must be positive");
        checkArgument(c.warm > 2 && c.questions > 0 && c.stride > 0 && c.horizon > 0 && c.shingle > 0,
                "warm, questions, stride, horizon and shingle must be positive (warm above 2)");
        checkArgument(c.warm - 1 + (c.questions - 1) * c.stride + c.horizon < c.length,
                "the last question's horizon runs past the stream's " + c.length + " blocks");
        for (int h : c.leads) {
            checkArgument(h >= 1 && h <= c.horizon, "the tabulated leads must be in [1, " + c.horizon + "]");
        }
        checkArgument(c.window > c.arOrder + 1, "the window must be longer than the AR order plus 1");
        checkArgument(c.window <= c.warm, "the classical window must lie within the first blocks given");
        checkArgument(!c.kaf || (c.kafWindow >= 0 && c.kafWindow <= c.warm),
                "the KAF window must lie within the first blocks given, or be zero to omit the block refit");
        checkArgument(c.refit > 0 && c.kafRefit > 0 && c.prophetEvery > 0, "refit periods must be positive");
        checkArgument(c.classical || c.kaf || c.forest || c.lags.length > 0, "no forecaster");
        checkArgument(!c.repairsScalarInput() || c.forest, "input repair needs the forest");
        checkArgument(!c.intervals || c.stride == 1, "the intervals learn from a forecast at every step: stride 1");
        checkArgument(!c.timing || c.forest, "cast.timing times the forest");
        boolean paired = false, marks = false;
        for (int i = 0; i < c.noises.length; i++) {
            paired |= c.noises[i].paired();
            marks |= c.noises[i].kind.equals("marks");
            checkArgument(i == 0 || !c.noises[i].clean(), "0 can only be the first level");
        }
        checkArgument(!paired || c.noises[0].clean(), "spikes, marks and single need 0 as the first level");
        checkArgument(!marks || c.stride == 1, "the mark comparison reads every origin: stride 1");
        if (marks) {
            for (TransformMethod m : c.transforms) {
                checkArgument(m == TransformMethod.NONE, "marks are added in the forest's space: transform NONE");
            }
        }
        List<Input> inputs = new ArrayList<>();
        for (String name : c.inputs) {
            Input in = input(c.stream, name.trim());
            checkArgument(!c.forest || c.shingle > 1 || in.coordinates.length > 1,
                    "the forest needs a shingle above 1 or a block of several values");
            checkArgument(!c.repairsScalarInput() || in.coordinates.length == 1, "input repair needs a scalar input");
            for (Noise noise : c.noises) {
                checkArgument(in.coordinates.length == 1 || !noise.kind.equals("marks"),
                        "marks are for a stream of values");
            }
            inputs.add(in);
        }

        String tag = stringProperty("cast.tag", "stream_" + c.stream);
        File dir = new File(stringProperty("cast.out", "cast_runs"), tag);
        checkArgument(dir.isDirectory() || dir.mkdirs(), "cannot create " + dir);
        try (PrintStream header = new PrintStream(new File(dir, "run.txt"))) {
            header.printf("pid %d%nlaunch %s%n", process.pid(), launch);
            c.print(header, tag, args);
            header.printf("java %s, started %s%n", System.getProperty("java.version"), java.time.Instant.now());
        }
        PrintStream csv = new PrintStream(new FileOutputStream(new File(dir, "results.csv")), true);
        PrintStream detail = new PrintStream(new FileOutputStream(new File(dir, "detail.txt")), true);
        csv.println("experiment,table,seed,draw,forecaster,metric,value");
        ExecutorService pool = Executors.newFixedThreadPool(c.threads);
        List<Future<CastStream>> done = new ArrayList<>();
        AtomicInteger finished = new AtomicInteger(), failures = new AtomicInteger(), started = new AtomicInteger();
        int total = c.seeds * c.draws * inputs.size();
        try {
            for (int k = c.firstSeed; k < c.firstSeed + c.seeds; k++) {
                final int seed = k;
                long generationStart = System.nanoTime();
                System.out.printf("cast_stream %s | %s | seed %d | generate start%n", tag, c.stream, seed);
                final double[][] fine = c.lorenzEvery == 0 ? null
                        : generate(c, seed, Math.addExact(1, Math.multiplyExact(c.length - 1, c.lorenzEvery)));
                final double[][] clean = fine == null ? generate(c, seed) : subsample(fine, c.lorenzEvery);
                System.out.printf("cast_stream %s | %s | seed %d | generate done | %.2f s%n", tag, c.stream, seed,
                        (System.nanoTime() - generationStart) / 1e9);
                for (int d = 0; d < c.draws; d++) {
                    final int draw = d;
                    for (Input input : inputs) {
                        done.add(pool.submit(() -> {
                            long start = System.nanoTime();
                            System.out.printf(
                                    "cast_stream %s | %s | seed %d draw %d | started %s | %s | %d started, %d done/%d%n",
                                    tag, input.name, seed, draw, java.time.LocalTime.now().withNano(0),
                                    Thread.currentThread().getName(), started.incrementAndGet(), finished.get(), total);
                            CastStream part = new CastStream();
                            String status = "ok";
                            try {
                                part.new Trial(c, input, clean, seed, draw).run(clean, fine);
                                if (part.records.isEmpty()) {
                                    throw new IllegalStateException("the trial recorded nothing");
                                }
                            } catch (RuntimeException | Error e) {
                                StringWriter w = new StringWriter();
                                e.printStackTrace(new PrintWriter(w));
                                synchronized (detail) {
                                    detail.printf("%s %s seed %d draw %d failed:%n%s%n", c.stream, input.name, seed,
                                            draw, w);
                                }
                                status = "failed: " + e;
                                failures.incrementAndGet();
                                part.records.clear();
                            }
                            synchronized (csv) {
                                for (Object[] r : part.records) {
                                    csv.printf("%s,\"%s\",%d,%d,\"%s\",\"%s\",%.6g%n", r[0], r[1], seed, draw, r[2],
                                            r[3], ((Number) r[4]).doubleValue());
                                }
                            }
                            System.out.printf("cast_stream %s | %s | seed %d draw %d | %.0f s | %s | %d/%d%n", tag,
                                    input.name, seed, draw, (System.nanoTime() - start) / 1e9, status,
                                    finished.incrementAndGet(), total);
                            return part;
                        }));
                    }
                }
            }
        } finally {
            pool.shutdown();
        }
        checkArgument(!done.isEmpty(), "no trial ran");
        List<Object[]> all = new ArrayList<>();
        for (Future<CastStream> f : done) {
            all.addAll(f.get().records);
        }
        csv.close();
        detail.close();
        if (failures.get() > 0) {
            System.out.printf("cast_stream %s | FAILED | %d of %d trials | %s%n", tag, failures.get(), total,
                    new File(dir, "detail.txt"));
            throw new IllegalStateException(
                    failures.get() + " of " + total + " trials failed; see " + new File(dir, "detail.txt"));
        }
        try (PrintStream summary = new PrintStream(new File(dir, "summary.txt"))) {
            summarize(all, c.seeds, c.draws, c.questions, summary);
        }
        System.out.printf("cast_stream %s | done | %s%n", tag, dir);
    }

    // the mean and standard deviation over the pooled runs; every row of a table
    // must have every required metric it reports from every run. A recovery
    // bin can be absent in some runs. Paths are in results.csv only.
    static void summarize(List<Object[]> all, int seeds, int draws, int questions, PrintStream out) {
        Map<String, Map<String, Map<String, List<Double>>>> tables = new LinkedHashMap<>();
        Map<String, List<String>> metricsOf = new LinkedHashMap<>();
        for (Object[] r : all) {
            if ("path".equals(r[0])) {
                continue;
            }
            String table = r[0] + ": " + r[1];
            tables.computeIfAbsent(table, x -> new LinkedHashMap<>())
                    .computeIfAbsent((String) r[2], x -> new LinkedHashMap<>())
                    .computeIfAbsent((String) r[3], x -> new ArrayList<>()).add(((Number) r[4]).doubleValue());
            List<String> metrics = metricsOf.computeIfAbsent(table, x -> new ArrayList<>());
            if (!metrics.contains((String) r[3])) {
                metrics.add((String) r[3]);
            }
        }
        int runs = seeds * draws;
        for (Map.Entry<String, Map<String, Map<String, List<Double>>>> table : tables.entrySet()) {
            List<String> metrics = metricsOf.get(table.getKey());
            out.printf("%n%s; mean and standard deviation over %d runs (%d seeds x %d draws), %d questions each%n%-56s",
                    table.getKey(), runs, seeds, draws, questions, "forecaster");
            for (String metric : metrics) {
                out.printf(" %19s", metric);
            }
            out.println();
            for (Map.Entry<String, Map<String, List<Double>>> row : table.getValue().entrySet()) {
                out.printf("%-56s", row.getKey());
                for (String metric : metrics) {
                    List<Double> v = row.getValue().get(metric);
                    if (v == null) {
                        // a row that does not report this metric (a lagged forest reports its own lead)
                        out.printf(" %19s", "-");
                        continue;
                    }
                    String key = table.getKey();
                    boolean optional = key.startsWith("excess: ") || key.startsWith("influence: ");
                    int count = v.size();
                    checkArgument(count == runs || (optional && count < runs),
                            key + ", " + row.getKey() + ", " + metric + ": " + count + " of " + runs + " runs");
                    double sum = 0, squares = 0;
                    for (double x : v) {
                        checkArgument(Double.isFinite(x),
                                table.getKey() + ", " + row.getKey() + ", " + metric + " is not finite in a run");
                        sum += x;
                        squares += x * x;
                    }
                    double mean = sum / count;
                    double sd = (count > 1) ? Math.sqrt(Math.max(0, (squares - count * mean * mean) / (count - 1)))
                            : Double.NaN;
                    String coverage = (count == runs) ? "" : String.format(" (%d/%d)", count, runs);
                    out.printf(" %19s", String.format("%.4f +- %.4f%s", mean, sd, coverage));
                }
                out.println();
            }
        }
    }
}