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

package org.streamingalgorithms.randomcutforest.parkservices.calibration;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;

import org.junit.jupiter.api.Test;

public class ExtrapolatorCorrectorTest {

    /** The projections a test gives at origin t for step k and coordinate j. */
    interface Source {
        float value(long t, int k, int j);
    }

    // the stream the projections aim at, held to float values so that a float
    // projection can be exact
    static double truth(long t, int j) {
        return (float) (10 + 5 * Math.sin(0.3 * t + j) + 0.01 * t);
    }

    // update with the truth at t, then issue the two sources' projections from t
    static float[] step(ExtrapolatorCorrector c, long t, Source anchor, Source correction, boolean include) {
        int d = c.getInputLength(), H = c.getForecastHorizon();
        double[] actual = new double[d];
        for (int j = 0; j < d; j++) {
            actual[j] = truth(t, j);
        }
        c.update(actual, include);
        float[] a = new float[H * d], b = new float[H * d], into = new float[H * d];
        for (int k = 0; k < H; k++) {
            for (int j = 0; j < d; j++) {
                a[k * d + j] = anchor.value(t, k, j);
                b[k * d + j] = correction.value(t, k, j);
            }
        }
        c.issue(a, b, into);
        return into;
    }

    static float[] run(ExtrapolatorCorrector c, long from, long to, Source anchor, Source correction) {
        float[] into = null;
        for (long t = from; t < to; t++) {
            into = step(c, t, anchor, correction, true);
        }
        return into;
    }

    // exact projections of truth(t + k + 1), and the same off by a constant
    static Source exact() {
        return (t, k, j) -> (float) truth(t + k + 1, j);
    }

    static Source offBy(double offset) {
        return (t, k, j) -> (float) (truth(t + k + 1, j) + offset);
    }

    static ExtrapolatorCorrector corrector(int horizon) {
        return ExtrapolatorCorrector.builder().forecastHorizon(horizon).build();
    }

    @Test
    public void builderChecksItsArguments() {
        assertThrows(IllegalArgumentException.class, () -> ExtrapolatorCorrector.builder().build());
        assertThrows(IllegalArgumentException.class,
                () -> ExtrapolatorCorrector.builder().forecastHorizon(2).inputLength(0).build());
        assertThrows(IllegalArgumentException.class,
                () -> ExtrapolatorCorrector.builder().forecastHorizon(2).errorHorizon(1).build());
        assertThrows(IllegalArgumentException.class,
                () -> ExtrapolatorCorrector.builder().forecastHorizon(2).minimumErrors(-1).build());
        ExtrapolatorCorrector c = corrector(2);
        assertThrows(IllegalArgumentException.class, () -> c.update(new double[2], true));
        assertThrows(IllegalArgumentException.class, () -> c.issue(new float[2], new float[3], new float[2]));
        assertThrows(IllegalArgumentException.class, () -> c.getWeight(2, 0));
        ExtrapolatorCorrector two = ExtrapolatorCorrector.builder().forecastHorizon(2).inputLength(2).build();
        assertThrows(IllegalArgumentException.class, () -> two.update(1.0));
    }

    @Test
    public void anchorUntilEnoughErrors() {
        int minimum = ExtrapolatorCorrector.DEFAULT_MINIMUM_ERRORS;
        ExtrapolatorCorrector c = corrector(3);
        // after the update at t, step k has settled t - k errors
        for (long t = 0; t < minimum; t++) {
            float[] into = step(c, t, offBy(1), exact(), true);
            for (int k = 0; k < 3; k++) {
                assertEquals(offBy(1).value(t, k, 0), into[k], 0f);
            }
        }
        float[] into = step(c, minimum, offBy(1), exact(), true);
        assertEquals(minimum, c.getErrorCount(0));
        assertEquals(minimum - 1, c.getErrorCount(1));
        // step 0 has its errors and follows the exact correction; the others do not yet
        assertEquals(exact().value(minimum, 0, 0), into[0], 0f);
        assertEquals(offBy(1).value(minimum, 1, 0), into[1], 0f);
        assertEquals(offBy(1).value(minimum, 2, 0), into[2], 0f);
    }

    @Test
    public void theExactProjectionTakesAllTheWeight() {
        // only projections settled against the actual they were made for are exact,
        // so this also checks the alignment of issues and actuals at every step
        ExtrapolatorCorrector c = corrector(5);
        float[] into = run(c, 0, 200, exact(), offBy(1));
        for (int k = 0; k < 5; k++) {
            assertEquals(1.0, c.getWeight(k, 0), 1e-12);
            assertEquals(exact().value(199, k, 0), into[k], 0f);
        }
        ExtrapolatorCorrector d = corrector(5);
        into = run(d, 0, 200, offBy(1), exact());
        for (int k = 0; k < 5; k++) {
            assertEquals(0.0, d.getWeight(k, 0), 1e-12);
            assertEquals(exact().value(199, k, 0), into[k], 0f);
        }
    }

    @Test
    public void unbiasedIndependentErrorsAreWeightedByTheirVariances() {
        // errors of standard deviation 1 and 2: the anchor's weight is 4 / (1 + 4)
        Random random = new Random(7);
        double[][] noise = new double[2][1];
        ExtrapolatorCorrector c = ExtrapolatorCorrector.builder().forecastHorizon(1).errorHorizon(1_000_000).build();
        for (long t = 0; t < 40000; t++) {
            noise[0][0] = random.nextGaussian();
            noise[1][0] = 2 * random.nextGaussian();
            step(c, t, (s, k, j) -> (float) (truth(s + 1, j) + noise[0][0]),
                    (s, k, j) -> (float) (truth(s + 1, j) + noise[1][0]), true);
        }
        assertEquals(0.8, c.getWeight(0, 0), 0.02);
    }

    @Test
    public void aBiasCountsAsError() {
        // a constant error of 1 against errors of mean 0 and deviation 1: 1 / 2
        Random random = new Random(8);
        ExtrapolatorCorrector c = ExtrapolatorCorrector.builder().forecastHorizon(1).errorHorizon(1_000_000).build();
        for (long t = 0; t < 40000; t++) {
            double e = random.nextGaussian();
            step(c, t, offBy(1), (s, k, j) -> (float) (truth(s + 1, j) + e), true);
        }
        assertEquals(0.5, c.getWeight(0, 0), 0.02);
    }

    @Test
    public void theWeightIsHeldInTheUnitInterval() {
        // errors e and 2e: the unconstrained weights are 2 and -1
        Random random = new Random(9);
        ExtrapolatorCorrector c = corrector(1), d = corrector(1);
        for (long t = 0; t < 500; t++) {
            double e = random.nextGaussian();
            Source once = (s, k, j) -> (float) (truth(s + 1, j) + e);
            Source twice = (s, k, j) -> (float) (truth(s + 1, j) + 2 * e);
            step(c, t, once, twice, true);
            step(d, t, twice, once, true);
        }
        assertEquals(1.0, c.getWeight(0, 0), 1e-12);
        assertEquals(0.0, d.getWeight(0, 0), 1e-12);
    }

    @Test
    public void agreeingProjectionsKeepTheAnchor() {
        ExtrapolatorCorrector c = corrector(2);
        run(c, 0, 100, offBy(3), offBy(3));
        assertEquals(1.0, c.getWeight(0, 0), 1e-12);
        assertEquals(1.0, c.getWeight(1, 0), 1e-12);
    }

    @Test
    public void excludedActualsSettleNothing() {
        ExtrapolatorCorrector c = corrector(2);
        run(c, 0, 100, offBy(1), offBy(2));
        double w0 = c.getWeight(0, 0), w1 = c.getWeight(1, 0);
        int n0 = c.getErrorCount(0), n1 = c.getErrorCount(1);
        c.update(new double[] { 1e6 }, false);
        assertEquals(w0, c.getWeight(0, 0), 0.0);
        assertEquals(w1, c.getWeight(1, 0), 0.0);
        assertEquals(n0, c.getErrorCount(0));
        assertEquals(n1, c.getErrorCount(1));
        // the same actual included moves the counts
        c.update(new double[] { 1e6 }, true);
        assertEquals(n0 + 1, c.getErrorCount(0));
    }

    @Test
    public void coordinatesAreCorrectedApart() {
        ExtrapolatorCorrector c = ExtrapolatorCorrector.builder().forecastHorizon(3).inputLength(2).build();
        // the anchor is exact on coordinate 0 and the correction on coordinate 1
        Source anchor = (t, k, j) -> (float) (truth(t + k + 1, j) + (j == 0 ? 0 : 1));
        Source correction = (t, k, j) -> (float) (truth(t + k + 1, j) + (j == 0 ? 1 : 0));
        float[] into = run(c, 0, 200, anchor, correction);
        for (int k = 0; k < 3; k++) {
            assertEquals(1.0, c.getWeight(k, 0), 1e-12);
            assertEquals(0.0, c.getWeight(k, 1), 1e-12);
            assertEquals(exact().value(199, k, 0), into[2 * k], 0f);
            assertEquals(exact().value(199, k, 1), into[2 * k + 1], 0f);
        }
    }

    @Test
    public void theAnswerMayOverwriteTheAnchor() {
        Random random = new Random(10);
        ExtrapolatorCorrector c = corrector(4), d = corrector(4);
        for (long t = 0; t < 300; t++) {
            double[] actual = { truth(t, 0) };
            c.update(actual, true);
            d.update(actual, true);
            float[] a = new float[4], b = new float[4];
            for (int k = 0; k < 4; k++) {
                a[k] = (float) (truth(t + k + 1, 0) + random.nextGaussian());
                b[k] = (float) (truth(t + k + 1, 0) + 2 * random.nextGaussian());
            }
            float[] apart = new float[4];
            c.issue(a, b, apart);
            d.issue(a, b, a);
            assertArrayEquals(apart, a, 0f);
        }
    }

    @Test
    public void theDiscountForgetsAnOldRegime() {
        ExtrapolatorCorrector c = ExtrapolatorCorrector.builder().forecastHorizon(1).errorHorizon(50).build();
        run(c, 0, 1000, exact(), offBy(1));
        assertEquals(1.0, c.getWeight(0, 0), 1e-12);
        // the projections trade places: after 20 error horizons the old errors
        // weigh exp(-20) of the new
        run(c, 1000, 2000, offBy(1), exact());
        assertTrue(c.getWeight(0, 0) < 1e-6, () -> "weight " + c.getWeight(0, 0));
    }
}
