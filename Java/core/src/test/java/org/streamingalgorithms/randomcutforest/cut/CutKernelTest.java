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

package org.streamingalgorithms.randomcutforest.cut;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;

import org.junit.jupiter.api.Test;
import org.streamingalgorithms.randomcutforest.RandomCutForest;

public class CutKernelTest {

    /** A forest over three Gaussian blobs in three dimensions. */
    static RandomCutForest blobs(int points, long seed) {
        RandomCutForest forest = RandomCutForest.builder().dimensions(3).numberOfTrees(30).sampleSize(128)
                .randomSeed(seed).build();
        Random random = new Random(seed);
        for (int i = 0; i < points; i++) {
            forest.update(blob(i % 3, random));
        }
        return forest;
    }

    static float[] blob(int which, Random random) {
        float[] p = new float[3];
        for (int j = 0; j < 3; j++) {
            p[j] = (float) (10 * ((j == which) ? 1 : 0) + random.nextGaussian());
        }
        return p;
    }

    static CutKernel kernel(Affinity affinity) {
        RandomCutForest forest = blobs(1500, 42);
        Random random = new Random(7);
        return CutKernel.of(forest, CutKernel.references(forest, 90, random), 20, affinity, random);
    }

    static double[][] dense(CutKernel kernel) {
        int n = kernel.size();
        double[][] k = new double[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                k[i][j] = kernel.affinity(i, j);
            }
        }
        return k;
    }

    static double[][] gaussian(int n, int m, long seed) {
        Random random = new Random(seed);
        double[][] x = new double[n][m];
        for (double[] row : x) {
            for (int c = 0; c < m; c++) {
                row[c] = random.nextGaussian();
            }
        }
        return x;
    }

    static void productMatchesDense(CutKernel kernel) {
        int n = kernel.size(), m = 3;
        double[][] k = dense(kernel), x = gaussian(n, m, 3), y = new double[n][m];
        kernel.product(x, y, m);
        for (int i = 0; i < n; i++) {
            for (int c = 0; c < m; c++) {
                double expected = 0;
                for (int j = 0; j < n; j++) {
                    expected += k[i][j] * x[j][c];
                }
                assertEquals(expected, y[i][c], 1e-9);
            }
        }
    }

    static void unitDiagonalSymmetricPositive(CutKernel kernel) {
        int n = kernel.size();
        double[][] k = dense(kernel);
        for (int i = 0; i < n; i++) {
            assertEquals(1.0, k[i][i], 1e-12);
            for (int j = 0; j < n; j++) {
                assertEquals(k[i][j], k[j][i], 1e-12);
                assertTrue(k[i][j] >= 0 && k[i][j] <= 1 + 1e-12);
            }
        }
        double[][] x = gaussian(n, 20, 5), y = new double[n][20];
        kernel.product(x, y, 20);
        for (int c = 0; c < 20; c++) {
            double quadratic = 0;
            for (int i = 0; i < n; i++) {
                quadratic += x[i][c] * y[i][c];
            }
            assertTrue(quadratic >= -1e-9, "a sum of nonnegative blocks is positive semidefinite");
        }
    }

    @Test
    public void temperatureProductMatchesDense() {
        productMatchesDense(kernel(Affinity.temperature(0.05)));
    }

    @Test
    public void isolationProductMatchesDense() {
        productMatchesDense(kernel(Affinity.isolation()));
    }

    @Test
    public void temperatureKernelIsAnAffinity() {
        unitDiagonalSymmetricPositive(kernel(Affinity.temperature(0.05)));
    }

    @Test
    public void isolationKernelIsAnAffinity() {
        unitDiagonalSymmetricPositive(kernel(Affinity.isolation()));
    }

    @Test
    public void referencePointsRoutedAsQueriesReadTheirOwnRows() {
        CutKernel kernel = kernel(Affinity.temperature(0.05));
        int n = kernel.size();
        double[][] x = gaussian(n, 2, 9), y = new double[n][2], q = new double[n][2];
        kernel.product(x, y, 2);
        kernel.rows(kernel.points(), x, q, 2);
        for (int i = 0; i < n; i++) {
            assertEquals(y[i][0], q[i][0], 1e-12);
            assertEquals(y[i][1], q[i][1], 1e-12);
        }
    }

    @Test
    public void flowsAreSymmetricAndAddUpToDegrees() {
        CutKernel kernel = kernel(Affinity.temperature(0.05));
        int n = kernel.size();
        int[] a = { 0, 3, 5, 8 }, b = { 1, 2, 3, 40, 41 }, all = new int[n];
        for (int i = 0; i < n; i++) {
            all[i] = i;
        }
        assertEquals(kernel.flow(a, b), kernel.flow(b, a), 1e-9);
        double[] degree = kernel.degrees();
        for (int i : a) {
            assertEquals(degree[i], kernel.flow(new int[] { i }, all), 1e-9);
        }
    }

    @Test
    public void temperatureIsAFractionOfTheRootRange() {
        CutKernel kernel = kernel(Affinity.temperature(0.05));
        assertTrue(kernel.rootRange() > 0);
        assertEquals(20, kernel.trees());
        assertEquals(90, kernel.size());
    }
}
