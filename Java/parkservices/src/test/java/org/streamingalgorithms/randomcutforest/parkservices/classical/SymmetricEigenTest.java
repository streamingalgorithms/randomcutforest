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

public class SymmetricEigenTest {

    static double[] randomSymmetric(int n, long seed) {
        Random random = new Random(seed);
        double[] a = new double[n * n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j <= i; j++) {
                double x = random.nextGaussian();
                a[i * n + j] = x;
                a[j * n + i] = x;
            }
        }
        return a;
    }

    static void assertDecomposes(double[] a, int n, SymmetricEigen eigen, double tolerance) {
        for (int i = 0; i < n; i++) {
            double[] v = eigen.vector(i);
            for (int r = 0; r < n; r++) {
                double av = 0;
                for (int c = 0; c < n; c++) {
                    av += a[r * n + c] * v[c];
                }
                assertEquals(eigen.value(i) * v[r], av, tolerance, "A v = lambda v");
            }
            for (int j = 0; j <= i; j++) {
                double dot = 0;
                for (int c = 0; c < n; c++) {
                    dot += v[c] * eigen.vector(j)[c];
                }
                assertEquals(i == j ? 1 : 0, dot, tolerance, "orthonormal");
            }
            if (i > 0) {
                assertTrue(eigen.value(i - 1) <= eigen.value(i), "ascending");
            }
        }
    }

    @Test
    public void decomposesRandomMatricesAndReusesItsWorkspace() {
        SymmetricEigen eigen = new SymmetricEigen(60);
        for (int n : new int[] { 1, 2, 7, 60, 33 }) {
            double[] a = randomSymmetric(n, n);
            eigen.decompose(a, n, n);
            assertDecomposes(a, n, eigen, 1e-10);
        }
    }

    @Test
    public void handlesRepeatedAndZeroEigenvalues() {
        int n = 12;
        double[] a = new double[n * n];
        double[] u = new double[n];
        Random random = new Random(3);
        double norm = 0;
        for (int i = 0; i < n; i++) {
            u[i] = random.nextGaussian();
            norm += u[i] * u[i];
        }
        // 2 I + 5 u u^T / |u|^2, and a block of zeros
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                a[i * n + j] = ((i == j) ? 2 : 0) + 5 * u[i] * u[j] / norm;
            }
        }
        SymmetricEigen eigen = new SymmetricEigen(n);
        eigen.decompose(a, n, n);
        assertDecomposes(a, n, eigen, 1e-12);
        assertEquals(7, eigen.value(n - 1), 1e-12);
        assertEquals(2, eigen.value(0), 1e-12);
        double[] zero = new double[n * n];
        eigen.decompose(zero, n, n);
        assertDecomposes(zero, n, eigen, 0);
    }

    @Test
    public void readsTheLeadingBlockOfALargerArray() {
        int n = 9, stride = 13;
        double[] square = randomSymmetric(n, 5);
        double[] padded = new double[stride * stride];
        for (int i = 0; i < n; i++) {
            System.arraycopy(square, i * n, padded, i * stride, n);
        }
        SymmetricEigen eigen = new SymmetricEigen(stride);
        eigen.decompose(padded, n, stride);
        assertDecomposes(square, n, eigen, 1e-11);
        assertThrows(IllegalArgumentException.class, () -> eigen.decompose(padded, stride + 1, stride + 1));
    }
}
