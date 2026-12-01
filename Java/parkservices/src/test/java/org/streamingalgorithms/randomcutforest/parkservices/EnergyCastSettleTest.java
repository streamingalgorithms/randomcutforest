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
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;
import org.streamingalgorithms.randomcutforest.parkservices.EnergyCast.Context;
import org.streamingalgorithms.randomcutforest.parkservices.EnergyCast.Rule;

/**
 * The Corrector settles each issued forecast by input time: one forecast issued
 * now and then settles each of its steps once, against its own actual.
 */
public class EnergyCastSettleTest {

    static EnergyCast model(Rule automatic) {
        return EnergyCast.build(EnergyCast.builder().dimensions(4).shingleSize(4).numberOfTrees(20).sampleSize(64)
                .randomSeed(3).forecastHorizon(4), automatic);
    }

    static double value(int t) {
        return 10 + 5 * Math.sin(2 * Math.PI * t / 24);
    }

    @Test
    public void aSporadicForecastSettlesEachStepOnce() {
        EnergyCast model = model(Rule.IMPUTE);
        model.setCorrection(Context.ALIGNED);
        int t = 0;
        for (; t < 300; t++) {
            model.process(new double[] { value(t) }, t);
        }
        for (int k = 0; k < 4; k++) {
            assertEquals(0, model.getCorrectionErrorCount(k), "nothing issued yet");
        }
        model.forecast(Rule.CORRECTED, 4, Context.ALIGNED, 1.0);
        for (int i = 0; i < 3; i++, t++) {
            model.process(new double[] { value(t) }, t);
        }
        // reading another rule settles the newest input without issuing
        model.forecast(Rule.IMPUTE, 4, Context.ALIGNED, 1.0);
        assertEquals(1, model.getCorrectionErrorCount(0));
        assertEquals(1, model.getCorrectionErrorCount(1));
        assertEquals(1, model.getCorrectionErrorCount(2));
        assertEquals(0, model.getCorrectionErrorCount(3));
    }

    @Test
    public void aForecastAtEveryStepSettlesEveryStep() {
        EnergyCast model = model(Rule.CORRECTED);
        model.setCorrection(Context.ALIGNED);
        for (int t = 0; t < 400; t++) {
            model.process(new double[] { value(t) }, t);
        }
        model.forecast(Rule.IMPUTE, 4, Context.ALIGNED, 1.0);
        int first = model.getCorrectionErrorCount(0);
        for (int k = 1; k < 4; k++) {
            assertEquals(first - k, model.getCorrectionErrorCount(k), "step " + k);
        }
    }

    @Test
    public void aCorrectorWithoutTheProbeSaysSo() {
        // a horizon no stored context can have reached yet: the probe has no support
        EnergyCast model = EnergyCast.build(EnergyCast.builder().dimensions(4).shingleSize(4).numberOfTrees(20)
                .sampleSize(64).randomSeed(3).forecastHorizon(64), Rule.CORRECTED);
        model.setCorrection(Context.ALIGNED);
        int t = 0;
        for (; t < 40; t++) {
            model.process(new double[] { value(t) }, t);
        }
        model.forecast(Rule.PROBE, 64, Context.ALIGNED, 1.0);
        assertTrue(model.lastForecastFellBack(), "GM without contexts");
        model.forecast(Rule.CORRECTED, 64, Context.ALIGNED, 1.0);
        assertTrue(model.lastForecastFellBack(), "the Corrector without its probe");
        for (; t < 400; t++) {
            model.process(new double[] { value(t) }, t);
        }
        model.forecast(Rule.CORRECTED, 64, Context.ALIGNED, 1.0);
        assertFalse(model.lastForecastFellBack(), "the Corrector with its probe");
        model.forecast(Rule.PROBE, 64, Context.ALIGNED, 1.0);
        assertFalse(model.lastForecastFellBack(), "GM with contexts");
    }
}
