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
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.streamingalgorithms.randomcutforest.parkservices.classical.ExtrapolatorChecks.H;
import static org.streamingalgorithms.randomcutforest.parkservices.classical.ExtrapolatorChecks.M;

import org.junit.jupiter.api.Test;

public class NaiveKAFTest {

    static NaiveKAF make() {
        return new NaiveKAF(M, H, 5 * M, M, 1000, Double.NaN, 64);
    }

    // solves (K + mu I) a = b by Gaussian elimination with partial pivoting
    static double[] solve(double[][] a, double[] b) {
        int n = b.length;
        double[][] m = new double[n][];
        for (int i = 0; i < n; i++) {
            m[i] = java.util.Arrays.copyOf(a[i], n + 1);
            m[i][n] = b[i];
        }
        for (int c = 0; c < n; c++) {
            int p = c;
            for (int r = c + 1; r < n; r++) {
                if (Math.abs(m[r][c]) > Math.abs(m[p][c])) {
                    p = r;
                }
            }
            double[] t = m[c];
            m[c] = m[p];
            m[p] = t;
            for (int r = c + 1; r < n; r++) {
                double f = m[r][c] / m[c][c];
                for (int k = c; k <= n; k++) {
                    m[r][k] -= f * m[c][k];
                }
            }
        }
        double[] x = new double[n];
        for (int r = n - 1; r >= 0; r--) {
            double s = m[r][n];
            for (int k = r + 1; k < n; k++) {
                s -= m[r][k] * x[k];
            }
            x[r] = s / m[r][r];
        }
        return x;
    }

    @Test
    public void atFullRankItIsTheRidgeSolutionOnItsWindow() {
        double[] y = ExtrapolatorChecks.noisy(20 * M, 1, 4);
        NaiveKAF f = make();
        int t = 0;
        while (!f.ready()) {
            f.update(y[t++]);
        }
        // the fit that made it ready read the window as it stood: rebuild it
        int n = f.window;
        double[][] k = new double[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                k[i][j] = f.kernelOf(f.x, i * M, f.x, j * M);
            }
        }
        SymmetricEigen eigen = new SymmetricEigen(n);
        double[] flat = new double[n * n];
        for (int i = 0; i < n; i++) {
            System.arraycopy(k[i], 0, flat, i * n, n);
        }
        eigen.decompose(flat, n, n);
        double mu = NaiveKAF.RIDGE * eigen.value(n - 1);
        for (int i = 0; i < n; i++) {
            k[i][i] += mu;
        }
        double[] p = f.extrapolate(H);
        double[] row = new double[n];
        for (int i = 0; i < n; i++) {
            row[i] = f.kernelOf(f.input, 0, f.x, i * M);
        }
        double[] a = solve(k, row);
        for (int h = 0; h < H; h++) {
            double want = 0;
            for (int i = 0; i < n; i++) {
                want += f.y[i * H + h] * a[i];
            }
            assertEquals(want, p[h], 1e-6 * (1 + Math.abs(want)), "lead " + h);
        }
    }

    @Test
    public void isReadyWhenTheWindowIsFullAndForecastsTheSeason() {
        NaiveKAF f = make();
        java.util.Random random = new java.util.Random(5);
        int n = 30 * M;
        int readyAt = -1;
        for (int t = 0; t < n; t++) {
            f.update(10 + 3 * Math.sin(2 * Math.PI * t / M) + 0.3 * random.nextGaussian());
            if (readyAt < 0 && f.ready()) {
                readyAt = t;
            }
        }
        // the window's pairs and the bandwidth's warmup, each pair a shingle and a
        // horizon
        assertEquals(Math.max(5 * M, 64) + M + H - 2, readyAt);
        double[] p = f.extrapolate(H);
        double se = 0;
        for (int h = 1; h <= H; h++) {
            double truth = 10 + 3 * Math.sin(2 * Math.PI * (n - 1 + h) / M);
            se += (p[h - 1] - truth) * (p[h - 1] - truth);
        }
        // the paper's light ridge (1e-6 of the top eigenvalue) on sixty pairs nearly
        // interpolates the noise: well inside the season's amplitude of 3, not inside
        // the noise
        assertTrue(Math.sqrt(se / H) < 1.0, "rmse " + Math.sqrt(se / H));
        assertTrue(f.gamma() > 0);
        assertEquals("Naive-Recompute KAF", f.name());
    }

    @Test
    public void projectionsAreConsistentAndTwinsAgree() {
        double[] y = ExtrapolatorChecks.noisy(30 * M, 1, 3);
        ExtrapolatorChecks.assertProjectionsConsistent(make(), y);
        ExtrapolatorChecks.assertTwinsAgree(NaiveKAFTest::make, y);
        ExtrapolatorChecks.assertStaysReady(make(), y);
        assertFalse(make().ready());
    }
}
