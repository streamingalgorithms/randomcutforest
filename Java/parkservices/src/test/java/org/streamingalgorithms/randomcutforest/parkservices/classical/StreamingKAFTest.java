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
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;

import org.junit.jupiter.api.Test;

public class StreamingKAFTest {

    // the dense ridge regression on the same features: G (C + mu lambda_max I)^-1
    // phi(x), from the (centered) cross products, solved by Cholesky
    static double[] dense(StreamingKAF k, double[][] xs, double[][] gs, double[] query) {
        int s = k.s, m = k.m, n = xs.length;
        double[][] phis = new double[n][s];
        double[] meanPhi = new double[s], meanG = new double[m];
        for (int t = 0; t < n; t++) {
            k.features(xs[t], phis[t]);
            for (int i = 0; i < s; i++) {
                meanPhi[i] += phis[t][i] / n;
            }
            for (int q = 0; q < m; q++) {
                meanG[q] += gs[t][q] / n;
            }
        }
        if (!k.centered) {
            java.util.Arrays.fill(meanPhi, 0);
            java.util.Arrays.fill(meanG, 0);
        }
        double[] c = new double[s * s];
        double[][] g = new double[m][s];
        for (int t = 0; t < n; t++) {
            for (int i = 0; i < s; i++) {
                double fi = phis[t][i] - meanPhi[i];
                for (int j = 0; j < s; j++) {
                    c[i * s + j] += fi * (phis[t][j] - meanPhi[j]);
                }
                for (int q = 0; q < m; q++) {
                    g[q][i] += (gs[t][q] - meanG[q]) * fi;
                }
            }
        }
        SymmetricEigen eigen = new SymmetricEigen(s);
        eigen.decompose(c, s, s);
        double alpha = StreamingKAF.RIDGE * Math.max(0, eigen.value(s - 1));
        double[] phi = new double[s];
        k.features(query, phi);
        for (int i = 0; i < s; i++) {
            phi[i] -= meanPhi[i];
        }
        // solve (C + alpha I) a = phi through the eigenvectors
        double[] a = new double[s];
        for (int e = 0; e < s; e++) {
            double[] v = eigen.vector(e);
            double dot = 0;
            for (int i = 0; i < s; i++) {
                dot += v[i] * phi[i];
            }
            double denominator = Math.max(0, eigen.value(e)) + alpha;
            for (int i = 0; i < s; i++) {
                a[i] += v[i] * dot / denominator;
            }
        }
        double[] f = new double[m];
        for (int q = 0; q < m; q++) {
            f[q] = meanG[q];
            for (int i = 0; i < s; i++) {
                f[q] += g[q][i] * a[i];
            }
        }
        return f;
    }

    static double[][][] data(int n, long seed) {
        Random random = new Random(seed);
        double[][] xs = new double[n][2], gs = new double[n][3];
        for (int t = 0; t < n; t++) {
            xs[t][0] = random.nextGaussian();
            xs[t][1] = random.nextGaussian();
            gs[t][0] = Math.sin(xs[t][0]) + 0.1 * random.nextGaussian();
            gs[t][1] = xs[t][0] * xs[t][1];
            gs[t][2] = 5 + xs[t][1];
        }
        return new double[][][] { xs, gs };
    }

    @Test
    public void withAFullSketchItIsTheDenseRidgeRegression() {
        // rank = features: the sketch is square and the Nystrom approximation exact,
        // so the forecast is the dense ridge solution on the same features
        for (boolean centered : new boolean[] { false, true }) {
            double[][][] d = data(300, 1);
            StreamingKAF k = new StreamingKAF(2, 3, 24, 24, 0.5, centered, 7);
            assertEquals(24, k.sketchColumns());
            for (int t = 0; t < d[0].length; t++) {
                k.train(d[0][t], d[1][t]);
            }
            k.fit();
            double[] f = new double[3];
            for (double[] query : new double[][] { { 0.3, -0.2 }, { 1.5, 0.7 }, { -2, 2 } }) {
                k.forecast(query, f);
                double[] want = dense(k, d[0], d[1], query);
                for (int q = 0; q < 3; q++) {
                    assertEquals(want[q], f[q], 1e-6 * (1 + Math.abs(want[q])), "centered " + centered + ", " + q);
                }
            }
        }
    }

    @Test
    public void learnsASmoothFunctionAndItsMean() {
        double[][][] d = data(4000, 2);
        StreamingKAF k = new StreamingKAF(2, 3, 300, 100, 0.5, true, 3);
        for (int t = 0; t < d[0].length; t++) {
            k.train(d[0][t], d[1][t]);
        }
        k.fit();
        double[][][] test = data(500, 4);
        double[] f = new double[3], se = new double[3];
        for (int t = 0; t < test[0].length; t++) {
            k.forecast(test[0][t], f);
            se[0] += Math.pow(f[0] - Math.sin(test[0][t][0]), 2);
            se[1] += Math.pow(f[1] - test[0][t][0] * test[0][t][1], 2);
            se[2] += Math.pow(f[2] - 5 - test[0][t][1], 2);
        }
        // sin(x) has variance about 0.43, x y and y variance 1
        assertTrue(Math.sqrt(se[0] / 500) < 0.1, "sin " + Math.sqrt(se[0] / 500));
        assertTrue(Math.sqrt(se[1] / 500) < 0.3, "product " + Math.sqrt(se[1] / 500));
        assertTrue(Math.sqrt(se[2] / 500) < 0.1, "offset " + Math.sqrt(se[2] / 500));
        for (int e = 1; e < k.rank(); e++) {
            assertTrue(k.eigenvalue(e) <= k.eigenvalue(e - 1), "descending eigenvalues");
        }
    }

    @Test
    public void farFromTheDataItRevertsToZeroOrToTheMean() {
        // the attenuation of Example 1(c): the kernel, and so the regression, decays
        // away from the training support; with finitely many features it does so up
        // to their sampling error, of order 1 / sqrt(features)
        double[][][] d = data(2000, 5);
        double[] f = new double[3];
        for (boolean centered : new boolean[] { false, true }) {
            StreamingKAF k = new StreamingKAF(2, 3, 200, 80, 0.5, centered, 6);
            for (int t = 0; t < d[0].length; t++) {
                k.train(d[0][t], d[1][t]);
            }
            k.fit();
            k.forecast(new double[] { 40, -40 }, f);
            double mean = 0;
            for (double[] g : d[1]) {
                mean += g[2] / d[1].length;
            }
            assertEquals(centered ? mean : 0, f[2], 0.25 * mean, "centered " + centered);
        }
    }

    @Test
    public void forecastsDependOnlyOnThePairsAndTheSeed() {
        double[][][] d = data(500, 8);
        StreamingKAF a = new StreamingKAF(2, 3, 50, 20, 0.5, true, 11),
                b = new StreamingKAF(2, 3, 50, 20, 0.5, true, 11);
        assertFalse(a.fitted());
        assertThrows(IllegalStateException.class, () -> a.forecast(new double[2], new double[3]));
        for (int t = 0; t < d[0].length; t++) {
            a.train(d[0][t], d[1][t]);
            b.train(d[0][t], d[1][t]);
            if (t == 100) {
                a.fit(); // an intermediate fit changes nothing that a later fit reads
            }
        }
        a.fit();
        b.fit();
        double[] fa = new double[3], fb = new double[3];
        a.forecast(new double[] { 0.1, 0.2 }, fa);
        b.forecast(new double[] { 0.1, 0.2 }, fb);
        for (int q = 0; q < 3; q++) {
            assertEquals(fb[q], fa[q], 0);
        }
        assertEquals(500, a.pairs());
        assertThrows(IllegalArgumentException.class, () -> new StreamingKAF(2, 3, 10, 11, 0.5, true, 1));
    }
}
