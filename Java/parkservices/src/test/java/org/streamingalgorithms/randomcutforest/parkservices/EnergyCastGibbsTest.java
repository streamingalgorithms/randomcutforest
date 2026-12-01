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

package org.streamingalgorithms.randomcutforest.parkservices;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;

import org.junit.jupiter.api.Test;
import org.streamingalgorithms.randomcutforest.config.TransformMethod;
import org.streamingalgorithms.randomcutforest.parkservices.EnergyCast.Context;
import org.streamingalgorithms.randomcutforest.parkservices.EnergyCast.Rule;
import org.streamingalgorithms.randomcutforest.returntypes.RangeVector;

/**
 * GML1, the Hellinger reading, and the local temperature of EnergyCast: with
 * one tree GML1 is that tree's reading, as GML2 is; it lies among the marks
 * within its range; the local temperature is at most the default; the score
 * energy is set before the first input; and with it on, the readings without it
 * are those of a forest without it.
 */
public class EnergyCastGibbsTest {

    static final int S = 24, H = 24;

    static EnergyCast forecaster(long seed) {
        EnergyCast e = EnergyCast.build(EnergyCast.builder().dimensions(S).shingleSize(S).numberOfTrees(30)
                .sampleSize(256).randomSeed(seed).forecastHorizon(H).transformMethod(TransformMethod.NONE),
                Rule.CORRECTED);
        e.setCorrection(Context.ALIGNED);
        return e;
    }

    // a season of 24 with noise of deviation 1
    static double[] stream(int n, long seed) {
        Random random = new Random(seed);
        double[] x = new double[n];
        for (int t = 0; t < n; t++) {
            x[t] = 10 * Math.sin(2 * Math.PI * t / 24.0) + random.nextGaussian();
        }
        return x;
    }

    @Test
    public void withOneTreeGML1IsGML2() {
        EnergyCast e = EnergyCast.build(EnergyCast.builder().dimensions(S).shingleSize(S).numberOfTrees(1)
                .sampleSize(256).randomSeed(5).forecastHorizon(H).transformMethod(TransformMethod.NONE),
                Rule.CORRECTED);
        e.setCorrection(Context.ALIGNED);
        double[] x = stream(1300, 6);
        for (int t = 0; t < x.length; t++) {
            e.process(new double[] { x[t] }, t);
            if (t >= 1000 && t % 50 == 0) {
                float[] probe = e.forecast(Rule.PROBE, H, Context.ALIGNED, 1.0).rangeVector.values;
                float[] gml1 = e.forecast(Rule.GML1, H, Context.ALIGNED, 1.0).rangeVector.values;
                for (int k = 0; k < H; k++) {
                    assertEquals(probe[k], gml1[k], 1e-4 * Math.max(1, Math.abs(probe[k])), "step " + k + " at " + t);
                }
            }
        }
    }

    @Test
    public void gml1AndTheAnalogsLieAmongTheMarksWithinTheirRanges() {
        EnergyCast e = forecaster(7);
        double[] x = stream(1500, 8);
        double low = Double.MAX_VALUE, high = -Double.MAX_VALUE;
        for (int t = 0; t < x.length; t++) {
            e.process(new double[] { x[t] }, t);
            low = Math.min(low, x[t]);
            high = Math.max(high, x[t]);
            if (t >= 1000 && t % 50 == 0) {
                for (Rule rule : new Rule[] { Rule.GML1, Rule.ANALOG, Rule.NEIGHBOR }) {
                    RangeVector m = e.forecast(rule, H, Context.ALIGNED, 1.0).rangeVector;
                    for (int k = 0; k < H; k++) {
                        assertTrue(m.values[k] >= low && m.values[k] <= high, rule + " step " + k + " at " + t);
                        assertTrue(m.lower[k] <= m.values[k] && m.values[k] <= m.upper[k],
                                rule + " step " + k + " at " + t);
                    }
                }
            }
        }
    }

    @Test
    public void theLocalTemperatureIsAtMostTheDefault() {
        EnergyCast e = forecaster(9);
        double[] x = stream(1500, 10);
        for (int t = 0; t < x.length; t++) {
            e.process(new double[] { x[t] }, t);
            if (t >= 1000 && t % 100 == 0) {
                e.forecast(Rule.GML1, H, Context.ALIGNED, 1.0);
                double global = e.getLastTemperature();
                e.setLocalTemperature(true);
                e.forecast(Rule.GML1, H, Context.ALIGNED, 1.0);
                double local = e.getLastTemperature();
                e.forecast(Rule.PROBE, H, Context.ALIGNED, 1.0);
                e.setLocalTemperature(false);
                assertTrue(global > 0 && local > 0 && local <= global, global + " " + local);
            }
        }
    }

    @Test
    public void theScoreEnergyIsSetBeforeTheFirstInput() {
        EnergyCast e = forecaster(3);
        assertTrue(e.isScoreEnergy()); // the default
        e.setScoreEnergy(false);
        e.setScoreEnergy(true);
        for (int t = 0; t < 2 * S; t++) { // past the first shingle, so the forest has updates
            e.process(new double[] { t % 7 }, t);
        }
        assertThrows(IllegalArgumentException.class, () -> e.setScoreEnergy(false));
    }

    @Test
    public void withTheScoreEnergyOnTheReadingsWithoutItAreThoseOfAForestWithoutIt() {
        EnergyCast on = forecaster(21), off = forecaster(21);
        on.setScoreEnergy(true);
        off.setScoreEnergy(false);
        double[] x = stream(1400, 22);
        Random random = new Random(23);
        for (int t = 0; t < x.length; t++) {
            double y = x[t] + ((random.nextInt(100) == 0) ? 30 : 0);
            on.process(new double[] { y }, t);
            off.process(new double[] { y }, t);
            if (t >= 1000 && t % 50 == 0) {
                on.setReadScoreEnergy(false);
                for (Rule rule : new Rule[] { Rule.PROBE, Rule.GML1 }) {
                    float[] a = on.forecast(rule, H, Context.ALIGNED, 1.0).rangeVector.values;
                    float[] b = off.forecast(rule, H, Context.ALIGNED, 1.0).rangeVector.values;
                    for (int k = 0; k < H; k++) {
                        assertEquals(b[k], a[k], 1e-4 * Math.max(1, Math.abs(b[k])), rule + " step " + k + " at " + t);
                    }
                }
                on.setReadScoreEnergy(true);
            }
        }
    }
}
