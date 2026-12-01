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
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;

import org.junit.jupiter.api.Test;
import org.streamingalgorithms.randomcutforest.parkservices.EnergyCast.Rule;
import org.streamingalgorithms.randomcutforest.returntypes.RangeVector;
import org.streamingalgorithms.randomcutforest.returntypes.SampleSummary;

public class EnergyCastTest {

    private static EnergyCast model(Rule rule) {
        return EnergyCast.build(EnergyCast.builder().dimensions(8).shingleSize(8).numberOfTrees(20).sampleSize(128)
                .randomSeed(11).forecastHorizon(4), rule);
    }

    private static double value(Random random, int t) {
        return 10 * Math.sin(2 * Math.PI * t / 40) + random.nextGaussian();
    }

    @Test
    public void theProbeForecastsWithinTheRangeOfTheData() {
        EnergyCast model = model(Rule.PROBE);
        Random random = new Random(3);
        for (int t = 0; t < 1200; t++) {
            model.process(new double[] { value(random, t) }, t);
        }
        RangeVector forecast = model.forecast(Rule.PROBE, 4, true, 1.0).rangeVector;
        for (int i = 0; i < 4; i++) {
            assertTrue(Math.abs(forecast.values[i]) < 15);
            assertTrue(forecast.lower[i] <= forecast.values[i] && forecast.values[i] <= forecast.upper[i]);
        }
        RangeVector iterated = model.forecast(Rule.PROBE_ITERATED, 4, true, 1.0).rangeVector;
        // one step ahead, the direct and the iterated probe read the same marks of the
        // same query
        assertEquals(forecast.values[0], iterated.values[0], 1e-6);
    }

    @Test
    public void theProbeSpreadSplitsWithinAndBetweenTheTrees() {
        EnergyCast model = model(Rule.PROBE);
        Random random = new Random(6);
        for (int t = 0; t < 1200; t++) {
            model.process(new double[] { value(random, t) }, t);
        }
        RangeVector forecast = model.forecast(Rule.PROBE, 4, true, 1.0).rangeVector;
        float[] within = model.getLastWithinSpread();
        float[] between = model.getLastBetweenSpread();
        assertNotNull(within);
        assertNotNull(between);
        assertTrue(model.getLastSupport() > 0);
        double z = EnergyCast.inverseNormal(SampleSummary.DEFAULT_PERCENTILE);
        for (int i = 0; i < 4; i++) {
            // the range is z times the spread, and the spread squared is within squared
            // plus between squared; the inverse transformation scales all three alike
            double spread = (forecast.upper[i] - forecast.lower[i]) / (2 * Math.abs(z));
            double parts = Math.sqrt(within[i] * within[i] + between[i] * between[i]);
            assertEquals(spread, parts, 1e-3 * (1 + spread));
            assertTrue(within[i] > 0 && between[i] > 0);
        }
    }

    @Test
    public void theCorrectorKeepsImputeUntilItHasErrors() {
        EnergyCast model = model(Rule.CORRECTED);
        Random random = new Random(4);
        int ready = -1;
        for (int t = 0; t < 600; t++) {
            model.process(new double[] { value(random, t) }, t);
            if (model.getForest().isOutputReady() && model.getLastImpute() != null) {
                if (ready < 0) {
                    ready = t;
                }
                if (t - ready < EnergyCast.MIN_ERRORS_TO_CORRECT) {
                    assertNotNull(model.getLastImpute());
                    assertArrayEquals(model.getLastImpute().rangeVector.values,
                            model.forecast(Rule.CORRECTED, 4, true, 1.0).rangeVector.values);
                }
            }
        }
        assertTrue(ready >= 0);
    }

    @Test
    public void imputeIsRcfCaster() {
        EnergyCast model = model(Rule.IMPUTE);
        RCFCaster caster = RCFCaster.builder().dimensions(8).shingleSize(8).numberOfTrees(20).sampleSize(128)
                .randomSeed(11).forecastHorizon(4).storeSequenceIndexesEnabled(true).build();
        Random a = new Random(5);
        Random b = new Random(5);
        for (int t = 0; t < 800; t++) {
            ForecastDescriptor x = model.process(new double[] { value(a, t) }, t);
            ForecastDescriptor y = caster.process(new double[] { value(b, t) }, t);
            assertArrayEquals(y.getTimedForecast().rangeVector.values, x.getTimedForecast().rangeVector.values);
        }
    }
}
