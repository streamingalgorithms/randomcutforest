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
 * EnergyCast on its own forest, a ContextStore with ContextTrees: it is built
 * from its own builder; GMD1 with no steps is IMPUTE and its limit lies among
 * the marks; one step moves it at most kappa; GMD2's limit is the local Laplace
 * reading; and a perturbation of the marks moves the readings and leaves
 * IMPUTE.
 */
public class EnergyCastContextTest {

    static final int S = 12, H = 6;

    static EnergyCast forecaster(long seed) {
        EnergyCast e = EnergyCast.build(EnergyCast.builder().dimensions(S).shingleSize(S).numberOfTrees(20)
                .sampleSize(128).randomSeed(seed).forecastHorizon(H).transformMethod(TransformMethod.NONE),
                Rule.CORRECTED);
        e.setCorrection(Context.ALIGNED);
        return e;
    }

    static double[] stream(int n, long seed) {
        Random random = new Random(seed);
        double[] x = new double[n];
        for (int t = 0; t < n; t++) {
            x[t] = 10 + 5 * Math.sin(2 * Math.PI * t / 12.0) + 0.5 * random.nextGaussian();
        }
        return x;
    }

    @Test
    public void builtFromItsOwnBuilder() {
        assertThrows(IllegalArgumentException.class, () -> EnergyCast.build(RCFCaster.builder().dimensions(S)
                .shingleSize(S).forecastHorizon(H).transformMethod(TransformMethod.NONE), Rule.CORRECTED));
    }

    @Test
    public void theAgreementReadings() {
        EnergyCast e = forecaster(5);
        double[] x = stream(1200, 6);
        double low = Double.MAX_VALUE, high = -Double.MAX_VALUE;
        int checks = 0;
        for (int t = 0; t < x.length; t++) {
            e.process(new double[] { x[t] }, t);
            low = Math.min(low, x[t]);
            high = Math.max(high, x[t]);
            if (t >= 800 && t % 40 == 0) {
                checks++;
                e.setGmdBudget(-1, 1.0);
                RangeVector median = e.forecast(Rule.GMD1, H, Context.ALIGNED, 1.0).rangeVector;
                float[] mean = e.forecast(Rule.GMD2, H, Context.ALIGNED, 1.0).rangeVector.values;
                float[] laplace = e.forecast(Rule.LAPLACE_LOCAL, H, Context.ALIGNED, 1.0).rangeVector.values;
                float[] impute = e.forecast(Rule.IMPUTE, H, Context.ALIGNED, 1.0).rangeVector.values;
                e.setGmdBudget(0, 1.0);
                float[] none = e.forecast(Rule.GMD1, H, Context.ALIGNED, 1.0).rangeVector.values;
                e.setGmdBudget(1, 0.25);
                float[] one = e.forecast(Rule.GMD1, H, Context.ALIGNED, 1.0).rangeVector.values;
                for (int k = 0; k < H; k++) {
                    assertTrue(median.values[k] >= low && median.values[k] <= high, "the median among the marks");
                    assertTrue(median.lower[k] <= median.values[k] && median.values[k] <= median.upper[k]);
                    assertEquals(laplace[k], mean[k], 1e-4 * Math.max(1, Math.abs(laplace[k])));
                    assertEquals(impute[k], none[k], 1e-4 * Math.max(1, Math.abs(impute[k])));
                    assertTrue(Math.abs(one[k] - impute[k]) <= 0.25 + 1e-4, "one step moves at most kappa");
                }
            }
        }
        assertTrue(checks > 0);
    }

    @Test
    public void perturbedMarksMoveTheReadingsAndLeaveImpute() {
        EnergyCast plain = forecaster(11), moved = forecaster(11);
        moved.setMarkPerturbation(time -> 3.0);
        double[] x = stream(1000, 12);
        for (int t = 0; t < x.length; t++) {
            plain.process(new double[] { x[t] }, t);
            moved.process(new double[] { x[t] }, t);
            if (t >= 800 && t % 50 == 0) {
                float[] i0 = plain.forecast(Rule.IMPUTE, H, Context.ALIGNED, 1.0).rangeVector.values;
                float[] i1 = moved.forecast(Rule.IMPUTE, H, Context.ALIGNED, 1.0).rangeVector.values;
                for (Rule rule : new Rule[] { Rule.LAPLACE_LOCAL, Rule.GMD1, Rule.NEIGHBOR }) {
                    float[] a = plain.forecast(rule, H, Context.ALIGNED, 1.0).rangeVector.values;
                    float[] b = moved.forecast(rule, H, Context.ALIGNED, 1.0).rangeVector.values;
                    for (int k = 0; k < H; k++) {
                        assertEquals(a[k] + 3.0, b[k], 1e-3 * Math.max(1, Math.abs(a[k])));
                    }
                }
                for (int k = 0; k < H; k++) {
                    assertEquals(i0[k], i1[k], 0);
                }
            }
        }
    }
}
