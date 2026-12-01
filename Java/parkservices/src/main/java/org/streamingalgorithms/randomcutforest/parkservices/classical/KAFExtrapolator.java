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

package org.streamingalgorithms.randomcutforest.parkservices.classical;

import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;
import static org.streamingalgorithms.randomcutforest.CommonUtils.checkState;

import java.util.Arrays;

/**
 * Streaming kernel analog forecasting on a scalar stream: StreamingKAF with the
 * last shingle values as the input and the next horizon values as the
 * responses, one pair per step once its responses have arrived. The input is
 * the delay vector the forest's shingle holds, so the two read the same
 * history.
 * <p>
 * The input is a block-valued stream (a block of one is the scalar stream): a
 * pair is the last shingle blocks and the horizon blocks after them, trained on
 * only once all of them have arrived. Four numbers set the schedule, each on
 * its own: the bandwidth warmup (the first warmup pairs set gamma = 1 / median
 * |x_i - x_j|^2 by the median heuristic, unless gamma is given), the pairs
 * before the first fit (firstFit, at least warmup), the steps between later
 * fits (refitEvery, 0 for none), and whether training stops at the first fit
 * (frozen). Between fits it forecasts from the latest fit. Features and
 * responses are centered only when asked (centered); the named schedules are
 * uncentered, as in the paper. Reading the same query width as the forest's
 * shingle does not mean training on the same data as the forest. Allocates the
 * model, and the scratch of the median heuristic, once, at the end of the
 * bandwidth warmup.
 * <p>
 * Assumptions: those of StreamingKAF, a stationary stream whose shingles
 * revisit the training support, and no anomalies in the training pairs: the fit
 * is least squares, and a spike enters G and the sketch with full weight.
 * <p>
 * The schedule is set by three numbers: the pairs before the first fit, the
 * steps between later fits (0 for none), and whether training stops at the
 * first fit. Two named schedules, both uncentered as in the paper:
 * <ul>
 * <li>streamingInference: one pass over the first pairs, one fit, then the
 * model is fixed; the algorithm of Giannakis et al. (2023) run on a
 * stream.</li>
 * <li>sketchRecompute: every pair enters the sketch as it matures, and the
 * weights are solved again every refitEvery steps from the sketch so far.</li>
 * </ul>
 * The seven-argument constructor keeps the schedule of the version 10 runs:
 * centered, first fit at the warmup, refit every refitEvery steps.
 * <p>
 * A vector stream ({@link #vector}) has blocks of a fixed size: the input is
 * the last shingle blocks, the responses the next horizon blocks, both laid out
 * block by block, and {@link #update(double[])} adds one block; a block of one
 * is the scalar stream.
 */
public final class KAFExtrapolator implements Extrapolator {
    public static final int DEFAULT_WARMUP = 256;

    final int shingle, horizon, features, rank, refitEvery, warmup, firstFit, block;
    final boolean centered, frozen;
    final String name;
    final long seed;
    final History history;
    final double[] input, response, forecast;
    double gamma;
    StreamingKAF model;
    long sinceFit;

    /**
     * @param shingle    the number of past values in an input
     * @param horizon    the number of future values forecast
     * @param features   the number of random features
     * @param rank       the number of eigendirections kept
     * @param refitEvery the number of steps between fits
     * @param gamma      the inverse squared bandwidth, or NaN for the median
     *                   heuristic on the first DEFAULT_WARMUP inputs
     * @param seed       the seed of the features
     */
    public KAFExtrapolator(int shingle, int horizon, int features, int rank, int refitEvery, double gamma, long seed) {
        this(shingle, horizon, features, rank, refitEvery, gamma, true, DEFAULT_WARMUP, seed);
    }

    public KAFExtrapolator(int shingle, int horizon, int features, int rank, int refitEvery, double gamma,
            boolean centered, int warmup, long seed) {
        this("streaming KAF", shingle, horizon, features, rank, warmup, refitEvery, false, gamma, centered, warmup,
                seed);
    }

    /**
     * @param name       the name of the forecaster
     * @param firstFit   the number of pairs before the first fit, at least warmup
     * @param refitEvery the number of steps between later fits; 0 for none
     * @param frozen     whether training stops at the first fit
     * @param warmup     the number of first inputs that set the bandwidth
     */
    public KAFExtrapolator(String name, int shingle, int horizon, int features, int rank, int firstFit, int refitEvery,
            boolean frozen, double gamma, boolean centered, int warmup, long seed) {
        this(name, 1, shingle, horizon, features, rank, firstFit, refitEvery, frozen, gamma, centered, warmup, seed);
    }

    /** As above, for a stream of blocks of the given size. */
    public KAFExtrapolator(String name, int block, int shingle, int horizon, int features, int rank, int firstFit,
            int refitEvery, boolean frozen, double gamma, boolean centered, int warmup, long seed) {
        checkArgument(block > 0 && shingle > 0 && horizon > 0 && refitEvery >= 0 && warmup > 1,
                "sizes must be positive");
        checkArgument(firstFit >= warmup, "the first fit needs the warmup's pairs");
        checkArgument(Double.isNaN(gamma) || gamma > 0 && Double.isFinite(gamma),
                "gamma must be positive and finite, or NaN");
        checkArgument(features > 0 && rank > 0 && rank <= features, "the rank must be in [1, features]");
        this.name = name;
        this.firstFit = firstFit;
        this.frozen = frozen;
        this.shingle = shingle;
        this.horizon = horizon;
        this.features = features;
        this.rank = rank;
        this.refitEvery = refitEvery;
        this.warmup = warmup;
        this.centered = centered;
        this.seed = seed;
        this.gamma = gamma;
        this.block = block;
        history = new History((warmup + shingle + horizon) * block);
        input = new double[shingle * block];
        response = new double[horizon * block];
        forecast = new double[horizon * block];
    }

    /**
     * Streaming Inference KAF (frozen after its first fit) or Sketch-Recompute KAF
     * (refitEvery > 0) on a stream of blocks; uncentered, gamma by the median rule.
     */
    public static KAFExtrapolator vector(boolean frozen, int block, int shingle, int horizon, int features, int rank,
            int firstFit, int refitEvery, long seed) {
        return new KAFExtrapolator(frozen ? "Streaming Inference KAF" : "Sketch-Recompute KAF", block, shingle, horizon,
                features, rank, frozen ? firstFit : DEFAULT_WARMUP, frozen ? 0 : refitEvery, frozen, Double.NaN, false,
                DEFAULT_WARMUP, seed);
    }

    /** One pass over the first firstFit pairs, one fit, then fixed; uncentered. */
    public static KAFExtrapolator streamingInference(int shingle, int horizon, int features, int rank, int firstFit,
            long seed) {
        return new KAFExtrapolator("Streaming Inference KAF", shingle, horizon, features, rank, firstFit, 0, true,
                Double.NaN, false, DEFAULT_WARMUP, seed);
    }

    /**
     * Every pair into the sketch as it matures, the weights solved every refitEvery
     * steps; uncentered.
     */
    public static KAFExtrapolator sketchRecompute(int shingle, int horizon, int features, int rank, int refitEvery,
            long seed) {
        checkArgument(refitEvery > 0, "the weights must be solved again");
        return new KAFExtrapolator("Sketch-Recompute KAF", shingle, horizon, features, rank, DEFAULT_WARMUP, refitEvery,
                false, Double.NaN, false, DEFAULT_WARMUP, seed);
    }

    /**
     * The number of random features for about n pairs, sqrt(n) ln(n), as in the
     * paper.
     */
    public static int featuresFor(int n) {
        checkArgument(n > 1, "n must exceed 1");
        return (int) Math.ceil(Math.sqrt(n) * Math.log(n));
    }

    @Override
    public String name() {
        return name;
    }

    public double gamma() {
        return gamma;
    }

    public StreamingKAF model() {
        return model;
    }

    @Override
    public void update(double value) {
        checkArgument(block == 1, "a block stream takes blocks");
        checkArgument(Double.isFinite(value), "values must be finite");
        history.add(value);
        step();
    }

    /** Adds one block of a block stream. */
    public void update(double[] values) {
        checkArgument(values.length == block, "incorrect block");
        for (double v : values) {
            checkArgument(Double.isFinite(v), "values must be finite");
        }
        for (double v : values) {
            history.add(v);
        }
        step();
    }

    private void step() {
        long pairs = history.count / block - shingle - horizon + 1; // pairs whose responses have all arrived
        if (pairs < warmup) {
            return;
        }
        if (model == null) {
            // pair i: input at values i .. i + shingle - 1, responses the next horizon
            if (Double.isNaN(gamma)) {
                gamma = medianHeuristic();
            }
            model = new StreamingKAF(shingle * block, horizon * block, features, rank, gamma, centered, seed);
            for (int i = 0; i < warmup; i++) {
                pair(warmup - 1 - i);
                model.train(input, response);
            }
        } else {
            if (frozen && model.fitted()) {
                return;
            }
            pair(0);
            model.train(input, response);
        }
        if (!model.fitted()) {
            if (pairs >= firstFit) {
                model.fit();
                sinceFit = 0;
            }
        } else if (refitEvery > 0 && ++sinceFit >= refitEvery) {
            model.fit();
            sinceFit = 0;
        }
    }

    // the pair whose responses end back steps before the newest block, block by
    // block, the coordinates of a block in order
    void pair(int back) {
        for (int j = 0; j < horizon; j++) {
            for (int l = 0; l < block; l++) {
                response[j * block + l] = history.back((back + horizon - 1 - j) * block + block - 1 - l);
            }
        }
        for (int j = 0; j < shingle; j++) {
            for (int l = 0; l < block; l++) {
                input[j * block + l] = history.back((back + horizon + shingle - 1 - j) * block + block - 1 - l);
            }
        }
    }

    double medianHeuristic() {
        double[][] x = new double[warmup][shingle * block];
        for (int i = 0; i < warmup; i++) {
            pair(warmup - 1 - i);
            System.arraycopy(input, 0, x[i], 0, shingle * block);
        }
        double[] d2 = new double[warmup * (warmup - 1) / 2];
        int c = 0;
        for (int i = 0; i < warmup; i++) {
            for (int j = 0; j < i; j++) {
                double sum = 0;
                for (int k = 0; k < shingle * block; k++) {
                    double e = x[i][k] - x[j][k];
                    sum += e * e;
                }
                d2[c++] = sum;
            }
        }
        Arrays.sort(d2);
        double median = d2[d2.length / 2];
        checkArgument(median > 0, "the first inputs coincide; give gamma");
        return 1 / median;
    }

    @Override
    public boolean ready() {
        return model != null && model.fitted();
    }

    @Override
    public void extrapolate(int h, double[] into) {
        checkState(ready(), "KAF has not been fitted; check ready()");
        checkArgument(h > 0 && h <= horizon, "the horizon exceeds the model's");
        checkArgument(into.length >= h * block, "into must hold h blocks");
        for (int j = 0; j < shingle; j++) {
            for (int l = 0; l < block; l++) {
                input[j * block + l] = history.back((shingle - 1 - j) * block + block - 1 - l);
            }
        }
        model.forecast(input, forecast);
        System.arraycopy(forecast, 0, into, 0, h * block);
    }
}
