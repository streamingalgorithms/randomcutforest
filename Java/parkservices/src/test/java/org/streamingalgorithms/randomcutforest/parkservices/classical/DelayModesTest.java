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

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.Random;

import org.junit.jupiter.api.Test;

/**
 * The delay modes are a rotation of the delays, in the units of the series, and
 * to leading order the level, the slope times the window and the curvature
 * times its square.
 */
public class DelayModesTest {

    @Test
    public void theModesAreARotationOfTheDelays() {
        Random random = new Random(1);
        double[] m = new double[3], n = new double[3];
        for (int trial = 0; trial < 1000; trial++) {
            double a = 50 * random.nextGaussian(), b = 50 * random.nextGaussian(), c = 50 * random.nextGaussian();
            DelayModes.modes(a, b, c, m, 0);
            assertEquals(a, DelayModes.current(m, 0), 1e-12 * (1 + Math.abs(a)), "x(t)");
            assertEquals(b, DelayModes.lagged(m, 0), 1e-12 * (1 + Math.abs(b)), "x(t - r)");
            assertEquals(c, DelayModes.twiceLagged(m, 0), 1e-12 * (1 + Math.abs(c)), "x(t - 2r)");
            // every distance kept
            double p = 50 * random.nextGaussian(), q = 50 * random.nextGaussian(), s = 50 * random.nextGaussian();
            DelayModes.modes(p, q, s, n, 0);
            double delays = (a - p) * (a - p) + (b - q) * (b - q) + (c - s) * (c - s);
            double modes = (m[0] - n[0]) * (m[0] - n[0]) + (m[1] - n[1]) * (m[1] - n[1])
                    + (m[2] - n[2]) * (m[2] - n[2]);
            assertEquals(delays, modes, 1e-10 * (1 + delays), "squared distance");
        }
    }

    // a change of units scales every mode alike; a shift of the series moves the
    // level alone
    @Test
    public void theModesAreInTheUnitsOfTheSeries() {
        double[] m = new double[3], k = new double[3];
        DelayModes.modes(3, -1, 7, m, 0);
        DelayModes.modes(2.54 * 3, 2.54 * -1, 2.54 * 7, k, 0);
        for (int i = 0; i < 3; i++) {
            assertEquals(2.54 * m[i], k[i], 1e-12, "mode " + i);
        }
        DelayModes.modes(3 + 10, -1 + 10, 7 + 10, k, 0);
        assertEquals(m[0] + 10 * Math.sqrt(3), k[0], 1e-12, "level");
        assertEquals(m[1], k[1], 1e-12, "difference");
        assertEquals(m[2], k[2], 1e-12, "bend");
    }

    // x(t) = sin(t): the modes approach sqrt(3) x, sqrt(2) w x' and w^2 x'' /
    // sqrt(6)
    // as the window w = r dt shrinks
    @Test
    public void toLeadingOrderTheModesAreLevelSlopeAndBend() {
        double dt = 1e-3;
        double[] series = new double[4000];
        for (int t = 0; t < series.length; t++) {
            series[t] = Math.sin(t * dt);
        }
        double[] m = new double[3];
        int t = 3000;
        double x = series[t], slope = Math.cos(t * dt), curvature = -Math.sin(t * dt);
        for (int r : new int[] { 1, 5, 20 }) {
            double w = r * dt;
            DelayModes.modes(series, t, r, m, 0);
            assertEquals(Math.sqrt(3) * x, m[0], 2 * w, "level, r = " + r);
            assertEquals(Math.sqrt(2) * w * slope, m[1], 2 * w * w, "difference, r = " + r);
            assertEquals(w * w * curvature / Math.sqrt(6), m[2], 2 * w * w * w, "bend, r = " + r);
        }
    }

    @Test
    public void theDelayIsPositive() {
        assertThrows(IllegalArgumentException.class, () -> DelayModes.modes(new double[5], 3, 0, new double[3], 0));
        assertThrows(IllegalArgumentException.class, () -> DelayModes.modes(new double[5], 5, 1, new double[3], 0));
    }
}
