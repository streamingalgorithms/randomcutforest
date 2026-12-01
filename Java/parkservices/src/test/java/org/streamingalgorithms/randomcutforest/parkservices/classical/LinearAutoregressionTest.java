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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.streamingalgorithms.randomcutforest.parkservices.classical.ExtrapolatorChecks.H;

import java.util.Random;

import org.junit.jupiter.api.Test;

public class LinearAutoregressionTest {

    // y(t) = 1.6 y(t - 1) - 0.9 y(t - 2) + 0.5, a damped oscillation
    static double[] dampedOscillation(int n) {
        double[] y = new double[n];
        y[0] = 5;
        y[1] = -3;
        for (int t = 2; t < n; t++) {
            y[t] = 1.6 * y[t - 1] - 0.9 * y[t - 2] + 0.5;
        }
        return y;
    }

    @Test
    public void isReadyAfterThreeTimesItsOrderPlusOne() {
        LinearAutoregression f = new LinearAutoregression(2, 200, 1);
        assertEquals("linear AR(2)", f.name());
        double[] y = dampedOscillation(20);
        for (int t = 0; t < 8; t++) {
            f.update(y[t]);
            assertFalse(f.ready());
        }
        f.update(y[8]);
        assertTrue(f.ready());
    }

    @Test
    public void recoversTheCoefficientsAndIteratesTheRecursion() {
        double[] y = dampedOscillation(200);
        int n = 60;
        LinearAutoregression f = new LinearAutoregression(2, 200, 1);
        ExtrapolatorChecks.assertFuture(ExtrapolatorChecks.feed(f, t -> y[t], n), t -> y[t], n, 1e-6);
        double[] beta = new double[3];
        f.getCoefficients(beta);
        assertArrayEquals(new double[] { 0.5, 1.6, -0.9 }, beta, 1e-6);
    }

    @Test
    public void estimatesTheCoefficientsOfANoisyProcess() {
        // y(t) = 2 + 0.6 y(t - 1) - 0.3 y(t - 3) + e(t): ordinary least squares on
        // 4000 values is within a few hundredths
        Random random = new Random(8);
        int n = 4000;
        double[] y = new double[n];
        for (int t = 3; t < n; t++) {
            y[t] = 2 + 0.6 * y[t - 1] - 0.3 * y[t - 3] + random.nextGaussian();
        }
        // the first fit is at 3 (p + 1) = 12 values; the second, on all n, at n
        LinearAutoregression f = new LinearAutoregression(3, n, n - 12);
        for (double v : y) {
            f.update(v);
        }
        double[] beta = new double[4];
        f.getCoefficients(beta);
        assertArrayEquals(new double[] { 2, 0.6, 0, -0.3 }, beta, 0.06);
    }

    @Test
    public void projectsTheMeanOfAStationaryProcessFarOut() {
        // the iterated projection of a stable autoregression tends to c / (1 - sum a)
        double[] y = dampedOscillation(200);
        LinearAutoregression f = new LinearAutoregression(2, 200, 1);
        for (int t = 0; t < 100; t++) {
            f.update(y[t]);
        }
        double[] far = f.extrapolate(400);
        assertEquals(0.5 / (1 - 1.6 + 0.9), far[399], 1e-3);
    }

    @Test
    public void projectionsAreConsistentAndTwinsAgree() {
        double[] y = ExtrapolatorChecks.noisy(360, 1, 31);
        ExtrapolatorChecks.assertProjectionsConsistent(new LinearAutoregression(12, 120, 12), y);
        ExtrapolatorChecks.assertTwinsAgree(() -> new LinearAutoregression(12, 120, 12), y);
        ExtrapolatorChecks.assertStaysReady(new LinearAutoregression(12, 120, 12), y);
    }

    @Test
    public void rejectsOrdersAndWindowsItCannotFit() {
        assertThrows(IllegalArgumentException.class, () -> new LinearAutoregression(0, 10, 1));
        assertThrows(IllegalArgumentException.class, () -> new LinearAutoregression(4, 5, 1));
        assertThrows(IllegalArgumentException.class, () -> new LinearAutoregression(2, 10, 0));
    }

    @Test
    public void longerHorizonsThanBeforeGrowTheBuffers() {
        LinearAutoregression f = new LinearAutoregression(2, 200, 1);
        double[] y = dampedOscillation(50);
        for (double v : y) {
            f.update(v);
        }
        double[] first = f.extrapolate(1);
        double[] longer = f.extrapolate(3 * H);
        assertEquals(first[0], longer[0], 0);
    }
}
