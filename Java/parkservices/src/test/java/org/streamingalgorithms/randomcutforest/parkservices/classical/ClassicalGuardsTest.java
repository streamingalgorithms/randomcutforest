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
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;

import org.junit.jupiter.api.Test;

/**
 * Wrong parameters and wrong values fail loudly: the generators reject what is
 * not finite, the forecasters reject values that are not finite and refuse to
 * project before they are ready, and the two Lorenz systems are the equations
 * the forecasting paper states.
 */
public class ClassicalGuardsTest {

    @Test
    public void theGeneratorsRejectWhatIsNotFinite() {
        double inf = Double.POSITIVE_INFINITY, nan = Double.NaN;
        Lorenz63.Coordinates standard = Lorenz63.Coordinates.STANDARD;
        assertThrows(IllegalArgumentException.class, () -> new Lorenz63(inf, 28, 8.0 / 3, standard));
        assertThrows(IllegalArgumentException.class, () -> new Lorenz63(10, 28, inf, standard));
        assertThrows(IllegalArgumentException.class, () -> new Lorenz63(10, nan, 8.0 / 3, standard));
        assertThrows(IllegalArgumentException.class, () -> new Lorenz63(0, 28, 8.0 / 3, standard));
        assertThrows(IllegalArgumentException.class, () -> new TwoScaleLorenz96(9, 8, 10, inf, -0.8, 1));
        assertThrows(IllegalArgumentException.class, () -> new TwoScaleLorenz96(9, 8, 10, 0, -0.8, 1));
        assertThrows(IllegalArgumentException.class, () -> new TwoScaleLorenz96(9, 8, nan, 1.0 / 128, -0.8, 1));
        assertThrows(IllegalArgumentException.class, () -> new TwoScaleLorenz96(9, 8, 10, 1.0 / 128, inf, 1));
        assertThrows(IllegalArgumentException.class, () -> new TwoScaleLorenz96(2, 8, 10, 1.0 / 128, -0.8, 1));
        Lorenz63 l63 = new Lorenz63(standard);
        double[] start = { 1, 1, 1 };
        assertThrows(IllegalArgumentException.class, () -> new DormandPrince(l63, start, inf, 1e-8, 0.01));
        assertThrows(IllegalArgumentException.class, () -> new DormandPrince(l63, start, 1e-6, inf, 0.01));
        assertThrows(IllegalArgumentException.class, () -> new DormandPrince(l63, start, 1e-6, 1e-8, nan));
        assertThrows(IllegalArgumentException.class,
                () -> new DormandPrince(l63, new double[] { 1, 1 }, 1e-6, 1e-8, 0.01));
        assertThrows(IllegalArgumentException.class,
                () -> new DormandPrince(l63, new double[] { 1, nan, 1 }, 1e-6, 1e-8, 0.01));
        assertThrows(IllegalArgumentException.class, () -> new Trajectory(l63, start, inf, 0));
        assertThrows(IllegalArgumentException.class, () -> new Trajectory(l63, start, 0.01, -1));
        assertThrows(IllegalArgumentException.class, () -> SeasonalStream.periodic(inf, 10, 0, new Random(1)));
        assertThrows(IllegalArgumentException.class, () -> SeasonalStream.periodic(24, 10, inf, new Random(1)));
        assertThrows(IllegalArgumentException.class, () -> SeasonalStream.calendarMonths(10, nan, new Random(1)));
    }

    @Test
    public void theUniformEquilibriumIsStationaryAndGuarded() {
        for (double forcing : new double[] { 5, 6.9, 10 }) {
            TwoScaleLorenz96 l96 = new TwoScaleLorenz96(forcing);
            double[] e = l96.equilibrium(), d = new double[l96.dimension()];
            l96.derivative(e, d);
            for (int i = 0; i < d.length; i++) {
                assertEquals(0, d[i], 1e-9, "F = " + forcing + ", coordinate " + i);
            }
            assertEquals(forcing / 1.8, e[0], 1e-12, "x = F / (1 - hx hy)");
        }
        TwoScaleLorenz96 degenerate = new TwoScaleLorenz96(9, 8, 10, 1.0 / 128, 1, 1);
        assertThrows(IllegalStateException.class, degenerate::equilibrium);
    }

    @Test
    public void theShiftedLorenz63IsTheStandardOneTranslated() {
        Lorenz63 standard = new Lorenz63(Lorenz63.Coordinates.STANDARD);
        Lorenz63 shifted = new Lorenz63(Lorenz63.Coordinates.SHIFTED);
        Random random = new Random(7);
        double[] a = new double[3], b = new double[3];
        for (int trial = 0; trial < 100; trial++) {
            double x = 20 * random.nextGaussian(), y = 20 * random.nextGaussian(), z = 25 + 20 * random.nextGaussian();
            standard.derivative(new double[] { x, y, z }, a);
            shifted.derivative(new double[] { x, y, z - standard.rho }, b);
            for (int i = 0; i < 3; i++) {
                assertEquals(a[i], b[i], 1e-9 * (1 + Math.abs(a[i])), "coordinate " + i);
            }
        }
    }

    // the identities of Proposition lorenz63: y = x + x'/sigma and, with x not 0,
    // z = rho - (x + (1 + 1/sigma) x' + x''/sigma) / x
    @Test
    public void oneCoordinateGivesTheLorenz63State() {
        Lorenz63 l63 = new Lorenz63(Lorenz63.Coordinates.STANDARD);
        Random random = new Random(11);
        double[] s = new double[3], d = new double[3], ds = new double[3], plus = new double[3], minus = new double[3];
        for (int trial = 0; trial < 100; trial++) {
            s[0] = 1 + 15 * random.nextDouble();
            s[1] = 20 * random.nextGaussian();
            s[2] = 25 + 10 * random.nextGaussian();
            l63.derivative(s, d);
            // x'' as the derivative of x' along the flow, by central differences
            double h = 1e-6;
            for (int i = 0; i < 3; i++) {
                plus[i] = s[i] + h * d[i];
                minus[i] = s[i] - h * d[i];
            }
            l63.derivative(plus, ds);
            double up = ds[0];
            l63.derivative(minus, ds);
            double second = (up - ds[0]) / (2 * h);
            double sigma = l63.sigma, x = s[0], first = d[0];
            assertEquals(s[1], x + first / sigma, 1e-9 * (1 + Math.abs(s[1])), "y");
            assertEquals(s[2], l63.rho - (x + (1 + 1 / sigma) * first + second / sigma) / x, 1e-4, "z");
        }
    }

    // Proposition l96closure: Z(1, k) = a and Z(2, k) = -a leave X and X' alone
    // and move X''(k) alone, by hx a^2 / (J epsilon)
    @Test
    public void theSlowCoordinatesDoNotClose() {
        TwoScaleLorenz96 l96 = new TwoScaleLorenz96(10);
        int n = l96.dimension(), K = l96.slow, k = 4;
        double a = 0.5;
        Random random = new Random(3);
        double[] p = new double[n], q = new double[n];
        for (int i = 0; i < K; i++) {
            p[i] = q[i] = 2 * random.nextGaussian();
        }
        q[l96.fastIndex(k, 1)] = a;
        q[l96.fastIndex(k, 2)] = -a;
        double[] dp = new double[n], dq = new double[n];
        l96.derivative(p, dp);
        l96.derivative(q, dq);
        double[] second = new double[K];
        double[] secondP = secondSlow(l96, p, dp), secondQ = secondSlow(l96, q, dq);
        for (int i = 0; i < K; i++) {
            assertEquals(dp[i], dq[i], 0, "X'(" + i + ")");
            second[i] = secondQ[i] - secondP[i];
        }
        double expected = l96.hx * a * a / (l96.fast * l96.epsilon);
        assertEquals(-12.8 * a * a, expected, 1e-12, "the constant of the paper");
        for (int i = 0; i < K; i++) {
            assertEquals((i == k) ? expected : 0, second[i], 1e-4 * (1 + Math.abs(expected)), "X''(" + i + ")");
        }
    }

    // X'' of the slow coordinates as the derivative of X' along the flow, by
    // central differences
    static double[] secondSlow(TwoScaleLorenz96 l96, double[] s, double[] d) {
        int n = s.length, K = l96.slow;
        double h = 1e-7;
        double[] plus = new double[n], minus = new double[n], dPlus = new double[n], dMinus = new double[n];
        for (int i = 0; i < n; i++) {
            plus[i] = s[i] + h * d[i];
            minus[i] = s[i] - h * d[i];
        }
        l96.derivative(plus, dPlus);
        l96.derivative(minus, dMinus);
        double[] second = new double[K];
        for (int i = 0; i < K; i++) {
            second[i] = (dPlus[i] - dMinus[i]) / (2 * h);
        }
        return second;
    }

    @Test
    public void theTrajectoriesStayFiniteAndBounded() {
        Trajectory l63 = new Trajectory(new Lorenz63(Lorenz63.Coordinates.SHIFTED), new double[] { 1, 1, 1 }, 0.01, 0);
        double[] s = new double[3];
        for (int t = 0; t < 20000; t++) {
            l63.next(s);
            assertTrue(Math.abs(s[0]) < 30 && Math.abs(s[1]) < 40 && s[2] > -30 && s[2] < 30,
                    "Lorenz '63 left its box at step " + t);
        }
        for (double forcing : new double[] { 5, 6.9, 10 }) {
            TwoScaleLorenz96 system = new TwoScaleLorenz96(forcing);
            Random random = new Random(1);
            double[] initial = new double[system.dimension()];
            for (int i = 0; i < initial.length; i++) {
                initial[i] = random.nextGaussian();
            }
            Trajectory l96 = new Trajectory(system, initial, 0.01, 999);
            double[] y = new double[system.dimension()];
            for (int t = 0; t < 2000; t++) {
                l96.next(y);
                for (double v : y) {
                    assertTrue(Double.isFinite(v) && Math.abs(v) < 100, "F = " + forcing + " at step " + t);
                }
            }
        }
    }

    static Extrapolator[] forecasters() {
        return new Extrapolator[] { new LinearAutoregression(2, 40, 5), new SeasonalNaive(4), new HoltWinters(4, 40, 8),
                new AirlineModel(4, 40, 8), new ProphetForm(new double[] { 4 }, new int[] { 1 }, 40, 8),
                new NaiveKAF(4, 2, 20, 5, 5, Double.NaN, 10),
                KAFExtrapolator.streamingInference(4, 2, 16, 8, KAFExtrapolator.DEFAULT_WARMUP, 5),
                KAFExtrapolator.sketchRecompute(4, 2, 16, 8, 20, 5) };
    }

    @Test
    public void theForecastersRejectValuesThatAreNotFinite() {
        for (Extrapolator f : forecasters()) {
            assertThrows(IllegalArgumentException.class, () -> f.update(Double.NaN));
            assertThrows(IllegalArgumentException.class, () -> f.update(Double.POSITIVE_INFINITY));
            assertThrows(IllegalArgumentException.class, () -> f.update(Double.NEGATIVE_INFINITY));
        }
        KAFExtrapolator block = KAFExtrapolator.vector(true, 2, 3, 2, 16, 8, KAFExtrapolator.DEFAULT_WARMUP, 0, 5);
        assertThrows(IllegalArgumentException.class, () -> block.update(new double[] { 1, Double.NaN }));
        assertThrows(IllegalArgumentException.class, () -> block.update(new double[] { 1 }));
    }

    @Test
    public void theForecastersDoNotProjectBeforeTheyAreReady() {
        for (Extrapolator f : forecasters()) {
            assertTrue(!f.ready(), f.name() + " is ready before any value");
            assertThrows(IllegalStateException.class, () -> f.extrapolate(1, new double[1]));
        }
    }

    @Test
    public void theForecastersRefuseAnEmptyOrShortProjection() {
        Random random = new Random(2);
        for (Extrapolator f : forecasters()) {
            for (int t = 0; t < 600; t++) {
                f.update(10 + 3 * Math.sin(2 * Math.PI * t / 4) + 0.1 * random.nextGaussian());
            }
            assertTrue(f.ready(), f.name() + " is not ready after 600 values");
            double[] two = f.extrapolate(2);
            for (double v : two) {
                assertTrue(Double.isFinite(v), f.name() + " projects a value that is not finite");
            }
            assertThrows(IllegalArgumentException.class, () -> f.extrapolate(0, new double[2]));
            assertThrows(IllegalArgumentException.class, () -> f.extrapolate(2, new double[1]));
        }
    }

    @Test
    public void kafChecksItsSizesWhenBuilt() {
        assertThrows(IllegalArgumentException.class,
                () -> KAFExtrapolator.streamingInference(4, 2, 16, 32, KAFExtrapolator.DEFAULT_WARMUP, 5));
        assertThrows(IllegalArgumentException.class,
                () -> KAFExtrapolator.streamingInference(4, 2, 0, 8, KAFExtrapolator.DEFAULT_WARMUP, 5));
        assertThrows(IllegalArgumentException.class, () -> new KAFExtrapolator("kaf", 1, 4, 2, 16, 8, 256, 0, true,
                Double.POSITIVE_INFINITY, false, 256, 5));
        assertThrows(IllegalArgumentException.class, () -> new NaiveKAF(4, 2, 20, 5, 5, Double.POSITIVE_INFINITY, 10));
    }
}
