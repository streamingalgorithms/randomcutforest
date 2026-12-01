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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;

import org.junit.jupiter.api.Test;
import org.streamingalgorithms.randomcutforest.config.TransformMethod;
import org.streamingalgorithms.randomcutforest.parkservices.EnergyCast.Context;
import org.streamingalgorithms.randomcutforest.parkservices.EnergyCast.Rule;
import org.streamingalgorithms.randomcutforest.returntypes.RangeVector;

/**
 * The point readings of EnergyCast, LAPLACE and GAUSS and their local forms:
 * they lie among the marks within their ranges; at a temperature far above
 * every distance all copies weigh alike, so both are the plain mean of the
 * copies, as the analog is at such a temperature; and a reading does not depend
 * on what was read before it at the same input (the shared pass over the copies
 * and the neighbors' temperature are read again when another reading has used
 * the scratch).
 */
public class EnergyCastPointReadingsTest {

    static final int S = 24, H = 24;
    static final Rule[] POINT = { Rule.LAPLACE, Rule.GAUSS, Rule.LAPLACE_LOCAL, Rule.GAUSS_LOCAL };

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

    static float[] read(EnergyCast e, Rule rule) {
        return e.forecast(rule, H, Context.ALIGNED, 1.0).rangeVector.values;
    }

    @Test
    public void thePointReadingsLieAmongTheMarksWithinTheirRanges() {
        EnergyCast e = forecaster(11);
        double[] x = stream(1500, 12);
        double low = Double.MAX_VALUE, high = -Double.MAX_VALUE;
        for (int t = 0; t < x.length; t++) {
            e.process(new double[] { x[t] }, t);
            low = Math.min(low, x[t]);
            high = Math.max(high, x[t]);
            if (t >= 1000 && t % 50 == 0) {
                for (Rule rule : POINT) {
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
    public void atAVeryHighTemperatureBothAreThePlainMeanOfTheCopies() {
        EnergyCast e = forecaster(13);
        e.setBandwidthFraction(1e9);
        e.setAnalogFraction(1e18);
        double[] x = stream(1300, 14);
        for (int t = 0; t < x.length; t++) {
            e.process(new double[] { x[t] }, t);
            if (t >= 1000 && t % 100 == 0) {
                float[] plain = read(e, Rule.ANALOG);
                float[] laplace = read(e, Rule.LAPLACE);
                float[] gauss = read(e, Rule.GAUSS);
                for (int k = 0; k < H; k++) {
                    double tolerance = 1e-4 * Math.max(1, Math.abs(plain[k]));
                    assertEquals(plain[k], laplace[k], tolerance, "LAPLACE step " + k + " at " + t);
                    assertEquals(plain[k], gauss[k], tolerance, "GAUSS step " + k + " at " + t);
                }
            }
        }
    }

    @Test
    public void aReadingDoesNotDependOnWhatWasReadBeforeIt() {
        // two forecasters with the same seed and input are the same forest; one
        // reads each point reading alone, the other after readings that use the
        // same scratch
        EnergyCast alone = forecaster(15), after = forecaster(15);
        double[] x = stream(1300, 16);
        for (int t = 0; t < x.length; t++) {
            alone.process(new double[] { x[t] }, t);
            after.process(new double[] { x[t] }, t);
            if (t >= 1000 && t % 100 == 0) {
                for (Rule rule : POINT) {
                    float[] expected = read(alone, rule);
                    read(after, Rule.NEIGHBOR);
                    read(after, Rule.LAPLACE);
                    read(after, Rule.ANALOG);
                    read(after, Rule.GAUSS_LOCAL);
                    assertArrayEquals(expected, read(after, rule), rule + " at " + t);
                }
            }
        }
    }
}
