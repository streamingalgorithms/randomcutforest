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

import java.util.Random;
import java.util.function.IntToDoubleFunction;

import org.junit.jupiter.api.Test;

/**
 * Each model projects exactly what it generates without noise, from the
 * textbook recursions; the Prophet form, which fits by penalized descent,
 * recovers a constant and a declared sinusoid and scales with its input. The
 * reused workspaces neither leak between fits nor depend on the horizon asked.
 */
public class ExtrapolatorTest {

    static final int M = 12, H = 24;

    // a linear trend plus a season that sums to zero
    static double trendAndSeason(int t) {
        return 50 + 0.3 * t + 4 * Math.sin(2 * Math.PI * (t % M) / M) + ((t % M == 3) ? 2 : 0) - ((t % M == 9) ? 2 : 0);
    }

    // feeds y(0) .. y(n - 1) and returns the projections made then
    static double[] feed(Extrapolator f, IntToDoubleFunction y, int n) {
        for (int t = 0; t < n; t++) {
            f.update(y.applyAsDouble(t));
        }
        assertTrue(f.ready(), f.name() + " should be ready");
        double[] projection = f.extrapolate(H);
        assertEquals(H, projection.length);
        return projection;
    }

    static void assertFuture(double[] projection, IntToDoubleFunction y, int n, double tolerance) {
        for (int h = 1; h <= H; h++) {
            assertEquals(y.applyAsDouble(n - 1 + h), projection[h - 1], tolerance, "step " + h);
        }
    }

    static Extrapolator[] all() {
        return new Extrapolator[] { new SeasonalNaive(M), new HoltWinters(M, 10 * M, M), new AirlineModel(M, 10 * M, M),
                new ProphetForm(new double[] { M }, new int[] { 3 }, 10 * M, M),
                new LinearAutoregression(M, 10 * M, M) };
    }

    @Test
    public void namesAreThoseTheTablesPrint() {
        String[] names = { "seasonal naive", "Holt-Winters", "airline SARIMA", "Prophet form", "linear AR(12)" };
        Extrapolator[] models = all();
        for (int i = 0; i < models.length; i++) {
            assertEquals(names[i], models[i].name());
        }
    }

    @Test
    public void seasonalNaiveRepeatsTheLastSeason() {
        SeasonalNaive f = new SeasonalNaive(M);
        for (int t = 0; t < M - 1; t++) {
            f.update(t);
            assertFalse(f.ready());
        }
        double[] projection = feed(new SeasonalNaive(M), t -> t % M + 100 * (t / M), 5 * M);
        for (int h = 1; h <= H; h++) {
            // the latest value of the same phase: from the last season
            assertEquals((5 * M - 1 + h) % M + 100 * 4, projection[h - 1], 1e-12);
        }
    }

    @Test
    public void holtWintersProjectsATrendAndASeasonExactly() {
        int n = 10 * M;
        HoltWinters early = new HoltWinters(M, 10 * M, M);
        for (int t = 0; t < 3 * M - 1; t++) {
            early.update(trendAndSeason(t));
            assertFalse(early.ready());
        }
        HoltWinters f = new HoltWinters(M, 10 * M, M);
        assertFuture(feed(f, ExtrapolatorTest::trendAndSeason, n), ExtrapolatorTest::trendAndSeason, n, 1e-6);
        double[] p = new double[3];
        f.getParameters(p);
        assertTrue(0 < p[0] && p[0] < 1 && 0 < p[1] && p[1] < p[0] && 0 < p[2] && p[2] < 1 - p[0]);
    }

    @Test
    public void theAirlineModelProjectsATrendAndASeasonExactly() {
        // (1 - B)(1 - B^m) removes a linear trend and a season, whatever the season
        int n = 10 * M + 5;
        AirlineModel f = new AirlineModel(M, 10 * M, M);
        assertFuture(feed(f, ExtrapolatorTest::trendAndSeason, n), ExtrapolatorTest::trendAndSeason, n, 1e-6);
        assertTrue(Math.abs(f.getTheta()) <= 0.99 && Math.abs(f.getSeasonalTheta()) <= 0.99);
    }

    @Test
    public void theAutoregressionRecoversItsCoefficients() {
        // y(t) = 1.6 y(t - 1) - 0.9 y(t - 2) + 0.5, a damped oscillation
        double[] y = new double[200];
        y[0] = 5;
        y[1] = -3;
        for (int t = 2; t < y.length; t++) {
            y[t] = 1.6 * y[t - 1] - 0.9 * y[t - 2] + 0.5;
        }
        int n = 60;
        LinearAutoregression f = new LinearAutoregression(2, 200, 1);
        assertEquals("linear AR(2)", f.name());
        assertFuture(feed(f, t -> y[t], n), t -> y[t], n, 1e-6);
        double[] beta = new double[3];
        f.getCoefficients(beta);
        assertArrayEquals(new double[] { 0.5, 1.6, -0.9 }, beta, 1e-6);
    }

    @Test
    public void theProphetFormRecoversAConstant() {
        ProphetForm f = new ProphetForm(new double[] { 24 }, new int[] { 3 }, 240, 24);
        for (int t = 0; t < 71; t++) {
            f.update(7);
            assertFalse(f.ready());
        }
        f.update(7);
        assertTrue(f.ready());
        for (double v : f.extrapolate(H)) {
            assertEquals(7, v, 1e-4);
        }
    }

    @Test
    public void theProphetFormRecoversADeclaredSinusoid() {
        IntToDoubleFunction y = t -> 10 * Math.sin(2 * Math.PI * t / 24);
        int n = 240;
        ProphetForm f = new ProphetForm(new double[] { 24 }, new int[] { 3 }, 240, 24);
        assertFuture(feed(f, y, n), y, n, 0.5);
    }

    @Test
    public void theProphetFormScalesWithItsInput() {
        IntToDoubleFunction y = t -> 20 + 0.05 * t + 3 * Math.sin(2 * Math.PI * t / 24) + Math.cos(t);
        int n = 240;
        double[] once = feed(new ProphetForm(new double[] { 24 }, new int[] { 3 }, 240, 24), y, n);
        double[] thrice = feed(new ProphetForm(new double[] { 24 }, new int[] { 3 }, 240, 24),
                t -> 3 * y.applyAsDouble(t), n);
        for (int h = 0; h < H; h++) {
            assertEquals(3 * once[h], thrice[h], 1e-5 * Math.abs(3 * once[h]));
        }
    }

    @Test
    public void shorterHorizonsArePrefixesAndIntoMatchesTheCopy() {
        Random random = new Random(17);
        double[] y = new double[30 * M];
        for (int t = 0; t < y.length; t++) {
            y[t] = trendAndSeason(t) + random.nextGaussian();
        }
        for (Extrapolator f : all()) {
            for (double v : y) {
                f.update(v);
            }
            double[] longer = f.extrapolate(H);
            double[] into = new double[H + 3];
            f.extrapolate(3, into);
            for (int h = 0; h < 3; h++) {
                assertEquals(longer[h], into[h], 0, f.name());
            }
            f.extrapolate(H, into);
            for (int h = 0; h < H; h++) {
                assertEquals(longer[h], into[h], 0, f.name());
            }
        }
    }

    @Test
    public void refitsDoNotDependOnEarlierFitsBeyondTheirStart() {
        // two copies fed the same noisy stream agree exactly after many refits,
        // so nothing in the reused workspaces leaks between instances or fits
        Random random = new Random(5);
        Extrapolator[] a = all(), b = all();
        for (int t = 0; t < 40 * M; t++) {
            double v = trendAndSeason(t) + 3 * random.nextGaussian() + ((t % 97 == 0) ? 50 : 0);
            for (int i = 0; i < a.length; i++) {
                a[i].update(v);
                b[i].update(v);
                if (a[i].ready()) {
                    assertArrayEquals(a[i].extrapolate(H), b[i].extrapolate(H), 0, a[i].name());
                }
            }
        }
    }

    @Test
    public void constructorsRejectWindowsTheyCannotFit() {
        assertThrows(IllegalArgumentException.class, () -> new SeasonalNaive(0));
        assertThrows(IllegalArgumentException.class, () -> new HoltWinters(M, 2 * M - 1, M));
        assertThrows(IllegalArgumentException.class, () -> new AirlineModel(M, 2 * M + 1, M));
        assertThrows(IllegalArgumentException.class, () -> new LinearAutoregression(4, 5, 1));
        assertThrows(IllegalArgumentException.class,
                () -> new ProphetForm(new double[] { 24 }, new int[] { 3, 2 }, 240, 24));
        assertThrows(IllegalArgumentException.class, () -> new HoltWinters(M, 10 * M, 0));
    }

    @Test
    public void leastSquaresSolvesAnExactSystemAndCanBeReused() {
        double[][] z = { { 1, 0, 2 }, { 1, 1, -1 }, { 1, 2, 0.5 }, { 1, 3, 3 }, { 1, 4, -2 } };
        double[] beta = { 0.5, -1.25, 2 };
        LeastSquares solver = new LeastSquares(3);
        double[] answer = new double[3];
        for (int round = 0; round < 2; round++) {
            solver.reset();
            for (double[] row : z) {
                double y = 0;
                for (int j = 0; j < beta.length; j++) {
                    y += row[j] * beta[j];
                }
                solver.add(row, y);
            }
            solver.solve(answer);
            assertArrayEquals(beta, answer, 1e-8);
            solver.solve(answer); // solving again changes nothing
            assertArrayEquals(beta, answer, 1e-8);
        }
    }

    @Test
    public void nelderMeadFindsTheMinimumOfAQuadratic() {
        NelderMead optimizer = new NelderMead(2);
        NelderMead.Objective f = v -> (v[0] - 1) * (v[0] - 1) + 10 * (v[1] + 2) * (v[1] + 2);
        for (int round = 0; round < 2; round++) {
            double[] point = { 0, 0 };
            optimizer.minimize(f, point, 1.0, 1000, 1e-14);
            assertArrayEquals(new double[] { 1, -2 }, point, 1e-4);
        }
    }

    @Test
    public void historyReadsBackwards() {
        History h = new History(4);
        for (int t = 0; t < 10; t++) {
            h.add(t);
        }
        assertEquals(9, h.back(0), 0);
        assertEquals(6, h.back(3), 0);
        double[] last = new double[4];
        h.last(3, last);
        assertArrayEquals(new double[] { 7, 8, 9, 0 }, last, 0);
    }
}
