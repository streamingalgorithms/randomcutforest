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

package org.streamingalgorithms.randomcutforest.examples;

import static org.streamingalgorithms.randomcutforest.CommonUtils.toDoubleArray;
import static org.streamingalgorithms.randomcutforest.examples.datasets.MultiDimData.multiDimData;

import java.awt.Color;
import java.awt.event.KeyEvent;
import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

import org.streamingalgorithms.randomcutforest.config.Precision;
import org.streamingalgorithms.randomcutforest.examples.datasets.MultiDimData;
import org.streamingalgorithms.randomcutforest.examples.plot.GifWriter;
import org.streamingalgorithms.randomcutforest.examples.plot.KeysLayer;
import org.streamingalgorithms.randomcutforest.examples.plot.Layer;
import org.streamingalgorithms.randomcutforest.examples.plot.Layers;
import org.streamingalgorithms.randomcutforest.examples.plot.Plot2D;
import org.streamingalgorithms.randomcutforest.imputation.ImputeConfig;
import org.streamingalgorithms.randomcutforest.imputation.ImputeConfig.Combination;
import org.streamingalgorithms.randomcutforest.parkservices.EnergyCast;
import org.streamingalgorithms.randomcutforest.parkservices.EnergyCast.Rule;
import org.streamingalgorithms.randomcutforest.parkservices.ForecastDescriptor;
import org.streamingalgorithms.randomcutforest.parkservices.RCFCaster;
import org.streamingalgorithms.randomcutforest.parkservices.config.Calibration;
import org.streamingalgorithms.randomcutforest.returntypes.RangeVector;

/**
 * RCFCaster and EnergyCast on the stream of RCFCastExample, drawn together:
 * each model's published forecast and calibrated interval at every step, with
 * the running error of each published point against what arrived. The two
 * models have the same configuration and seed; EnergyCast publishes the rule of
 * the system property energycast.rule (CORRECTED by default; PROBE, IMPUTE or
 * PROBE_ITERATED also work). The fill of EnergyCast's masked completion starts
 * at the system property energycast.fill (MEDIAN by default; TYPICAL, NET or
 * ENERGY_NET), and the key m moves it to the next: the model is rebuilt with
 * that {@link ImputeConfig} and the stream seen so far is replayed into it, so
 * the drawing continues as if it had been built so (the replay takes a few
 * seconds). Behind the current step, a strip at the bottom draws the coverage
 * of each model's published intervals at every lead time, lead one at the
 * current step and the horizon farthest left, with guides at 0, 0.8 and 1; the
 * numbers at the top left are the same over all lead times. Keys: d data, 1
 * RCFCaster, 2 EnergyCast, m fill, space pause, right arrow step.
 */
public class EnergyCastExample implements Example {

    public static void main(String[] args) throws Exception {
        new EnergyCastExample().run();
    }

    @Override
    public String command() {
        return "energy_cast";
    }

    @Override
    public String description() {
        return "RCFCaster and EnergyCast, side by side on one stream";
    }

    // the same settings on an RCFCaster builder or on EnergyCast.builder()
    static RCFCaster.Builder builder(RCFCaster.Builder builder, int dimensions, int shingleSize, int forecastHorizon,
            long seed) {
        return builder.dimensions(dimensions).randomSeed(seed).numberOfTrees(50).shingleSize(shingleSize)
                .sampleSize(256).internalShinglingEnabled(true).precision(Precision.FLOAT_32).anomalyRate(0.01)
                .outputAfter(64).calibration(Calibration.SIMPLE).transformDecay(0.02).forecastHorizon(forecastHorizon)
                .initialAcceptFraction(0.125).useRCFCallibration(true);
    }

    // the EnergyCast of the example, its masked completion filled as the
    // combination says
    static EnergyCast energyCast(Combination fill, Rule rule, int dimensions, int shingleSize, int forecastHorizon,
            long seed) {
        return EnergyCast.build(builder(EnergyCast.builder().imputeConfig(ImputeConfig.of(fill)), dimensions,
                shingleSize, forecastHorizon, seed), rule);
    }

    // whether a model's descriptor carries a forecast to score and draw
    static boolean ready(RCFCaster model, ForecastDescriptor d, int block) {
        return model.getForest().isOutputReady() && d.getTimedForecast().rangeVector.values.length >= block;
    }

    /**
     * The running error of published points, and the coverage of published
     * intervals, over all lead times and at each.
     */
    static final class Score {
        final int horizon, block, dim;
        final float[][] value, lower, upper;
        // per lead time k + 1: the published points settled and those inside their
        // interval
        final long[] countAt, coveredAt;
        long issued, count, covered;
        double squares;

        Score(int horizon, int block, int dim) {
            this.horizon = horizon;
            this.block = block;
            this.dim = dim;
            value = new float[horizon][];
            lower = new float[horizon][];
            upper = new float[horizon][];
            countAt = new long[horizon];
            coveredAt = new long[horizon];
        }

        // the forecasts issued 1..horizon steps ago, at the step each made for now
        void settle(float[] actual) {
            for (int k = 0; k < horizon && k < issued; k++) {
                int slot = (int) ((issued - 1 - k) % horizon);
                int idx = k * block + dim;
                double e = actual[dim] - value[slot][idx];
                squares += e * e;
                count++;
                int inside = (actual[dim] >= lower[slot][idx] && actual[dim] <= upper[slot][idx]) ? 1 : 0;
                covered += inside;
                countAt[k]++;
                coveredAt[k] += inside;
            }
        }

        // the coverage at lead time k + 1, NaN before any point of that lead settled
        double coverage(int k) {
            return (countAt[k] == 0) ? Double.NaN : (double) coveredAt[k] / countAt[k];
        }

        void issue(RangeVector f) {
            int slot = (int) (issued % horizon);
            value[slot] = Arrays.copyOf(f.values, f.values.length);
            lower[slot] = Arrays.copyOf(f.lower, f.lower.length);
            upper[slot] = Arrays.copyOf(f.upper, f.upper.length);
            issued++;
        }

        String text() {
            return (count == 0) ? "-"
                    : String.format("RMSE %.1f, coverage %.2f", Math.sqrt(squares / count), (double) covered / count);
        }
    }

    @Override
    public void run() throws Exception {
        int sampleSize = 256;
        int dataSize = 2 * sampleSize;
        int baseDimensions = 2;
        int vizDim = 0;
        int forecastHorizon = 15;
        int shingleSize = 20;
        long seed = 2023L;
        Rule rule = Rule.valueOf(System.getProperty("energycast.rule", "CORRECTED"));

        float[][] fulldata = new float[2 * dataSize][];
        double shiftForViz = 200;
        MultiDimData first = multiDimData(dataSize, 50, 50, 5, seed, baseDimensions, 0.01, true);
        MultiDimData second = multiDimData(dataSize, 70, 30, 5, seed + 1, baseDimensions, 0.01, true);
        for (int i = 0; i < dataSize; i++) {
            fulldata[i] = Arrays.copyOf(first.data[i], baseDimensions);
            fulldata[i][0] += shiftForViz;
            fulldata[dataSize + i] = Arrays.copyOf(second.data[i], baseDimensions);
            fulldata[dataSize + i][0] += shiftForViz;
        }

        int dimensions = baseDimensions * shingleSize;
        RCFCaster caster = builder(RCFCaster.builder(), dimensions, shingleSize, forecastHorizon, seed + 1).build();
        Combination[] fills = Combination.values();
        AtomicReference<Combination> wanted = new AtomicReference<>(
                Combination.valueOf(System.getProperty("energycast.fill", "MEDIAN")));
        Combination fill = wanted.get();
        EnergyCast energy = energyCast(fill, rule, dimensions, shingleSize, forecastHorizon, seed + 1);

        boolean livePlot = !java.awt.GraphicsEnvironment.isHeadless();
        boolean saveGif = true;
        int frameEvery = 3;
        int frameDelayMs = 8;
        int N = fulldata.length;
        double ymin = Double.MAX_VALUE, ymax = -Double.MAX_VALUE;
        for (float[] point : fulldata) {
            ymin = Math.min(ymin, point[vizDim]);
            ymax = Math.max(ymax, point[vizDim]);
        }
        double pad = 0.25 * (ymax - ymin);
        ymin -= pad;
        ymax += pad;
        Plot2D plot = livePlot
                ? Plot2D.openRect("RCFCaster and EnergyCast " + rule, 0, N + forecastHorizon, ymin, ymax, 1100, 620)
                : Plot2D.offscreenRect(0, N + forecastHorizon, ymin, ymax);
        GifWriter gif = saveGif ? new GifWriter(new File("energy_cast.gif"), 40, true) : null;

        AtomicBoolean showData = new AtomicBoolean(true);
        AtomicBoolean showCaster = new AtomicBoolean(true);
        AtomicBoolean showEnergy = new AtomicBoolean(true);
        if (livePlot) {
            plot.bindKey(KeyEvent.VK_D, "energycast.data", () -> showData.set(!showData.get()));
            plot.bindKey(KeyEvent.VK_1, "energycast.caster", () -> showCaster.set(!showCaster.get()));
            plot.bindKey(KeyEvent.VK_2, "energycast.energy", () -> showEnergy.set(!showEnergy.get()));
            plot.bindKey(KeyEvent.VK_M, "energycast.fill",
                    () -> wanted.updateAndGet(f -> fills[(f.ordinal() + 1) % fills.length]));
        }
        KeysLayer keys = new KeysLayer(KeysLayer.Corner.BOTTOM_LEFT).add("space", "pause", null).add("→", "step", null)
                .add("d", "data", KeysLayer.onOff(showData::get))
                .add("1", "RCFCaster", KeysLayer.onOff(showCaster::get))
                .add("2", "EnergyCast", KeysLayer.onOff(showEnergy::get))
                .add("m", "fill", () -> wanted.get().toString());

        double[][] dataLine = new double[N][2];
        for (int j = 0; j < N; j++) {
            dataLine[j][0] = j;
            dataLine[j][1] = fulldata[j][vizDim];
        }
        Color cData = Color.BLACK;
        Color cCaster = new Color(31, 119, 180);
        Color cEnergy = new Color(230, 120, 20);
        Color cNow = new Color(110, 110, 110);
        Color cGuide = new Color(170, 170, 170);
        // the coverage strip: coverage c at height stripLow + c * stripHeight, the
        // lead times over stripWidth steps behind the current one
        double stripLow = ymin + 0.02 * (ymax - ymin), stripHeight = 0.14 * (ymax - ymin);
        int stripWidth = 8 * forecastHorizon;

        Score casterScore = new Score(forecastHorizon, baseDimensions, vizDim);
        Score energyScore = new Score(forecastHorizon, baseDimensions, vizDim);
        long casterNanos = 0, energyNanos = 0;
        for (int current = 0; current < N; current++) {
            if (wanted.get() != fill) {
                // rebuilt with the next fill, and the stream seen so far replayed into it
                fill = wanted.get();
                long r0 = System.nanoTime();
                energy = energyCast(fill, rule, dimensions, shingleSize, forecastHorizon, seed + 1);
                energyScore = new Score(forecastHorizon, baseDimensions, vizDim);
                for (int t = 0; t < current; t++) {
                    ForecastDescriptor e = energy.process(toDoubleArray(fulldata[t]), t);
                    if (ready(energy, e, baseDimensions)) {
                        energyScore.settle(fulldata[t]);
                        energyScore.issue(e.getTimedForecast().rangeVector);
                    }
                }
                energyNanos = System.nanoTime() - r0;
                System.out.printf("[t=%4d] EnergyCast rebuilt with fill %s, %d steps replayed in %.0f ms%n", current,
                        fill, current, energyNanos / 1e6);
            }
            double[] input = toDoubleArray(fulldata[current]);
            long t0 = System.nanoTime();
            ForecastDescriptor c = caster.process(input, current);
            long t1 = System.nanoTime();
            ForecastDescriptor e = energy.process(input, current);
            long t2 = System.nanoTime();
            casterNanos += t1 - t0;
            energyNanos += t2 - t1;

            // each model is scored from the step it publishes
            boolean casterReady = ready(caster, c, baseDimensions);
            boolean energyReady = ready(energy, e, baseDimensions);
            if (casterReady) {
                casterScore.settle(fulldata[current]);
                casterScore.issue(c.getTimedForecast().rangeVector);
            }
            if (energyReady) {
                energyScore.settle(fulldata[current]);
                energyScore.issue(e.getTimedForecast().rangeVector);
            }
            if (!casterReady || !energyReady || current % frameEvery != 0) {
                continue;
            }

            List<Layer> scene = new ArrayList<>();
            scene.add(Layers.when(showData::get, Layers.polyline(dataLine, cData, false, 0, 1.0f)));
            scene.add(Layers.when(showCaster::get,
                    forecastLayer(c.getTimedForecast().rangeVector, current, baseDimensions, vizDim, cCaster)));
            scene.add(Layers.when(showEnergy::get,
                    forecastLayer(e.getTimedForecast().rangeVector, current, baseDimensions, vizDim, cEnergy)));
            int width = Math.min(stripWidth, current);
            scene.add(guideLayer(current, width, stripLow, stripHeight, forecastHorizon, cGuide));
            scene.add(Layers.when(showCaster::get,
                    coverageLayer(casterScore, current, width, stripLow, stripHeight, cCaster)));
            scene.add(Layers.when(showEnergy::get,
                    coverageLayer(energyScore, current, width, stripLow, stripHeight, cEnergy)));
            scene.add(Layers.vline(current, cNow, 1.5f));
            String energyName = "EnergyCast " + rule + ", " + fill;
            scene.add(Layers.label(8, ymax - 0.05 * (ymax - ymin), "RCFCaster: " + casterScore.text(), cCaster));
            scene.add(Layers.label(8, ymax - 0.10 * (ymax - ymin), energyName + ": " + energyScore.text(), cEnergy));
            scene.add(Layers.legend(new String[] { "Data", "RCFCaster", energyName, "Coverage by lead time" },
                    new Color[] { cData, cCaster, cEnergy, cGuide }, new Layers.Swatch[] { Layers.Swatch.LINE,
                            Layers.Swatch.BOX, Layers.Swatch.BOX, Layers.Swatch.LINE }));
            scene.add(keys);
            if (livePlot) {
                javax.swing.SwingUtilities.invokeLater(() -> {
                    plot.render(scene);
                    plot.paintImmediately(0, 0, plot.getWidth(), plot.getHeight());
                });
                Thread.sleep(frameDelayMs);
            }
            if (gif != null) {
                gif.writeFrame(plot.renderImage(1000, 560, scene));
            }
            if (livePlot) {
                plot.awaitResume();
            }
            if (current % 128 == 0) {
                System.out.printf("[t=%4d] RCFCaster %s, %.2f ms/step | EnergyCast %s %s %s, %.2f ms/step%n", current,
                        casterScore.text(), casterNanos / 1e6 / (current + 1), rule, fill, energyScore.text(),
                        energyNanos / 1e6 / (current + 1));
            }
        }
        System.out.printf("published points at every horizon, dimension %d: RCFCaster %s | EnergyCast %s %s %s%n",
                vizDim, casterScore.text(), rule, fill, energyScore.text());
        System.out.println("coverage by lead time (RCFCaster, EnergyCast):");
        for (int k = 0; k < forecastHorizon; k++) {
            System.out.printf("  lead %2d: %.2f %.2f%n", k + 1, casterScore.coverage(k), energyScore.coverage(k));
        }
        if (gif != null) {
            gif.close();
            System.out.println("wrote energy_cast.gif");
        }
    }

    // the step at which lead time k + 1 is drawn in the strip: lead one at the
    // current step, the horizon width steps behind it
    static double leadAt(int k, int horizon, int current, int width) {
        return current - (horizon > 1 ? (double) k * width / (horizon - 1) : 0);
    }

    // the coverage of a model's published intervals at each lead time, in the strip
    static Layer coverageLayer(Score score, int current, int width, double stripLow, double stripHeight, Color color) {
        List<double[]> points = new ArrayList<>();
        for (int k = score.horizon - 1; k >= 0; k--) {
            double c = score.coverage(k);
            if (!Double.isNaN(c)) {
                points.add(new double[] { leadAt(k, score.horizon, current, width), stripLow + c * stripHeight });
            }
        }
        Layer line = Layers.polyline(points.toArray(new double[0][]), color, false, 0, 2.0f);
        Layer dots = Layers.weightedDots(points.toArray(new double[0][]), new double[points.size()], color, 2.5, 0);
        return (g, frame) -> {
            line.draw(g, frame);
            dots.draw(g, frame);
        };
    }

    // the strip's guides at coverage 0, 0.8 and 1, and the ends of its lead axis
    static Layer guideLayer(int current, int width, double stripLow, double stripHeight, int horizon, Color color) {
        List<Layer> parts = new ArrayList<>();
        double left = current - width;
        for (double guide : new double[] { 0, 0.8, 1 }) {
            double y = stripLow + guide * stripHeight;
            parts.add(Layers.dashedPolyline(new double[][] { { left, y }, { current, y } }, color, 1f,
                    new float[] { 3f, 3f }));
        }
        parts.add(Layers.label(left, stripLow + stripHeight, "coverage 1", color));
        parts.add(Layers.label(left, stripLow + 0.8 * stripHeight - 0.12 * stripHeight, "0.8", color));
        parts.add(Layers.label(left, stripLow, "0  lead " + horizon + " ... lead 1", color));
        return (g, frame) -> {
            for (Layer part : parts) {
                part.draw(g, frame);
            }
        };
    }

    // a published forecast: its interval as a band and its point as a line
    static Layer forecastLayer(RangeVector forecast, int current, int block, int dim, Color color) {
        int horizon = forecast.values.length / block;
        double[] x = new double[horizon], lo = new double[horizon], hi = new double[horizon];
        double[][] line = new double[horizon][2];
        for (int i = 0; i < horizon; i++) {
            int k = i * block + dim;
            x[i] = current + 1 + i;
            lo[i] = forecast.lower[k];
            hi[i] = forecast.upper[k];
            line[i][0] = x[i];
            line[i][1] = forecast.values[k];
        }
        Layer band = Layers.band(x, lo, hi, color, 70);
        Layer point = Layers.polyline(line, color, false, 0, 2.0f);
        return (g, frame) -> {
            band.draw(g, frame);
            point.draw(g, frame);
        };
    }
}
