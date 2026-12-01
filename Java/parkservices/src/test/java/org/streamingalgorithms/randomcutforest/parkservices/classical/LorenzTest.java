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

public class LorenzTest {

    // the classical fourth-order Runge-Kutta method at a fixed small step, as an
    // independent reference
    static double[] rk4(OdeSystem f, double[] y0, double time, int steps) {
        int d = y0.length;
        double[] y = y0.clone(), k1 = new double[d], k2 = new double[d], k3 = new double[d], k4 = new double[d],
                t = new double[d];
        double h = time / steps;
        for (int n = 0; n < steps; n++) {
            f.derivative(y, k1);
            for (int i = 0; i < d; i++) {
                t[i] = y[i] + h / 2 * k1[i];
            }
            f.derivative(t, k2);
            for (int i = 0; i < d; i++) {
                t[i] = y[i] + h / 2 * k2[i];
            }
            f.derivative(t, k3);
            for (int i = 0; i < d; i++) {
                t[i] = y[i] + h * k3[i];
            }
            f.derivative(t, k4);
            for (int i = 0; i < d; i++) {
                y[i] += h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
            }
        }
        return y;
    }

    @Test
    public void theTwoCoordinatesOfLorenz63AreOneSystem() {
        Lorenz63 standard = new Lorenz63(Lorenz63.Coordinates.STANDARD);
        Lorenz63 shifted = new Lorenz63(Lorenz63.Coordinates.SHIFTED);
        double[] a = { 2, -3, 4 }, b = { 2, -3, 4 - 28 }, da = new double[3], db = new double[3];
        standard.derivative(a, da);
        shifted.derivative(b, db);
        for (int i = 0; i < 3; i++) {
            assertEquals(da[i], db[i], 1e-12);
        }
        assertEquals(51, da[1], 1e-12); // x (rho - z) - y = 2 * 24 + 3
        // the two nontrivial equilibria
        double c = Math.sqrt(8.0 / 3.0 * 27);
        standard.derivative(new double[] { c, c, 27 }, da);
        for (double v : da) {
            assertEquals(0, v, 1e-12);
        }
    }

    @Test
    public void theFastVariablesOfLorenz96FormOneHelix() {
        TwoScaleLorenz96 l96 = new TwoScaleLorenz96(10);
        assertEquals(81, l96.dimension());
        assertEquals(l96.fastIndex(8, 7), l96.fastIndex(0, -1));
        assertEquals(l96.fastIndex(0, 0), l96.fastIndex(8, 8));
        assertEquals(9 + 3 * 9 + 2, l96.fastIndex(2, 3));
        for (double forcing : new double[] { 5, 6.9, 10 }) {
            TwoScaleLorenz96 f = new TwoScaleLorenz96(forcing);
            double[] d = new double[81];
            f.derivative(f.equilibrium(), d);
            for (double v : d) {
                assertEquals(0, v, 1e-11);
            }
        }
    }

    @Test
    public void lorenz96MatchesAnIndependentChainFormulation() {
        // the fast variables as one ring of K J values, z(j, k) at k J + j
        int K = 9, J = 8;
        TwoScaleLorenz96 f = new TwoScaleLorenz96(6.9);
        Random random = new Random(1);
        double[] y = new double[81], d = new double[81];
        for (int i = 0; i < y.length; i++) {
            y[i] = random.nextGaussian() * 3;
        }
        f.derivative(y, d);
        double[] chain = new double[K * J];
        for (int k = 0; k < K; k++) {
            for (int j = 0; j < J; j++) {
                chain[k * J + j] = y[K + j * K + k];
            }
        }
        int n = K * J;
        for (int k = 0; k < K; k++) {
            double sum = 0;
            for (int j = 0; j < J; j++) {
                sum += chain[k * J + j];
            }
            double slow = -y[(k + K - 1) % K] * (y[(k + K - 2) % K] - y[(k + 1) % K]) - y[k] + 6.9 - 0.1 * sum;
            assertEquals(slow, d[k], 1e-12);
            for (int j = 0; j < J; j++) {
                int c = k * J + j;
                double fast = 128
                        * (-chain[(c + 1) % n] * (chain[(c + 2) % n] - chain[(c + n - 1) % n]) - chain[c] + y[k]);
                assertEquals(fast, d[K + j * K + k], 1e-9);
            }
        }
    }

    @Test
    public void dormandPrinceMatchesAFineRungeKutta() {
        Lorenz63 l63 = new Lorenz63(Lorenz63.Coordinates.STANDARD);
        double[] y0 = { 1, 1, 29 };
        DormandPrince dp = new DormandPrince(l63, y0, 1e-10, 1e-12, 0.01);
        dp.advanceTo(1.0);
        double[] y = new double[3];
        dp.state(y);
        double[] want = rk4(l63, y0, 1.0, 200000);
        for (int i = 0; i < 3; i++) {
            assertEquals(want[i], y[i], 1e-7);
        }
        // the paper's tolerances stay close over one time unit
        DormandPrince loose = new DormandPrince(l63, y0, Trajectory.RTOL, Trajectory.ATOL, 0.01);
        loose.advanceTo(1.0);
        loose.state(y);
        for (int i = 0; i < 3; i++) {
            assertEquals(want[i], y[i], 1e-3);
        }
        TwoScaleLorenz96 l96 = new TwoScaleLorenz96(10);
        Random random = new Random(2);
        double[] z0 = new double[81];
        for (int i = 0; i < 81; i++) {
            z0[i] = random.nextGaussian();
        }
        DormandPrince dp96 = new DormandPrince(l96, z0, 1e-10, 1e-12, 0.01);
        dp96.advanceTo(0.2);
        double[] z = new double[81];
        dp96.state(z);
        double[] want96 = rk4(l96, z0, 0.2, 100000);
        for (int i = 0; i < 81; i++) {
            assertEquals(want96[i], z[i], 1e-6);
        }
    }

    @Test
    public void integratesAnExponentialAndRejectsTheImpossible() {
        OdeSystem exponential = new OdeSystem() {
            @Override
            public int dimension() {
                return 1;
            }

            @Override
            public void derivative(double[] state, double[] derivative) {
                derivative[0] = state[0];
            }
        };
        DormandPrince dp = new DormandPrince(exponential, new double[] { 1 }, 1e-11, 1e-13, 0.05);
        dp.advanceTo(1);
        double[] y = new double[1];
        dp.state(y);
        assertEquals(Math.E, y[0], 2e-10);
        assertTrue(dp.acceptedSteps() > 0);
        assertThrows(IllegalArgumentException.class, () -> dp.advanceTo(0.5));
        assertThrows(IllegalArgumentException.class,
                () -> new DormandPrince(exponential, new double[] { Double.NaN }, 1e-6, 1e-8, 0.01));
        assertThrows(IllegalArgumentException.class, () -> new Trajectory(exponential, new double[] { 1 }, 0, 0));
    }

    @Test
    public void observationsAreAtFixedTimesAfterTheBurnIn() {
        OdeSystem exponential = new OdeSystem() {
            @Override
            public int dimension() {
                return 1;
            }

            @Override
            public void derivative(double[] state, double[] derivative) {
                derivative[0] = state[0];
            }
        };
        Trajectory plain = new Trajectory(exponential, new double[] { 1 }, 0.01, 0, 1e-11, 1e-13, 0.01);
        double[] y = new double[1];
        plain.next(y);
        assertEquals(1, y[0], 0); // the first observation is the initial state
        assertEquals(0, plain.time(), 0);
        plain.next(y);
        assertEquals(0.01, plain.time(), 0);
        assertEquals(Math.exp(0.01), y[0], 1e-12);
        Trajectory burned = new Trajectory(exponential, new double[] { 1 }, 0.01, 3, 1e-11, 1e-13, 0.01);
        burned.next(y);
        assertEquals(Math.exp(0.03), y[0], 1e-11);
        for (int j = 1; j <= 1000; j++) {
            burned.next(y);
        }
        assertEquals((3 + 1000) * 0.01, burned.time(), 0);
        assertEquals(1001, burned.emitted());
    }

    @Test
    public void lorenz63StaysOnItsAttractor() {
        // from (1, 1, 1) in shifted coordinates, as the StreamingKAF driver starts
        Trajectory t = new Trajectory(new Lorenz63(Lorenz63.Coordinates.SHIFTED), new double[] { 1, 1, 1 }, 0.01, 1000);
        double[] y = new double[3];
        double max = 0, meanZ = 0;
        for (int i = 0; i < 5000; i++) {
            t.next(y);
            max = Math.max(max, Math.abs(y[0]));
            meanZ += (y[2] + 28) / 5000;
        }
        assertTrue(max > 10 && max < 25, "x within the attractor " + max);
        assertTrue(meanZ > 20 && meanZ < 27, "mean z near 23.5 " + meanZ);
    }
}
