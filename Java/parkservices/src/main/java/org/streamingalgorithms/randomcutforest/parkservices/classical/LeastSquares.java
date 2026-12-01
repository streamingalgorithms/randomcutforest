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

/**
 * Ordinary least squares by the normal equations and a Cholesky factorization,
 * with a ridge of 1e-10 times the mean diagonal so that collinear columns do
 * not break the factorization. The rows are added one at a time, so the design
 * matrix is never stored; the workspace is allocated once for q columns.
 */
final class LeastSquares {
    final int columns;
    final double[][] normal; // Z'Z
    final double[] moment; // Z'y
    final double[][] factor; // lower triangular, Z'Z + ridge = L L'
    final double[] forward;

    LeastSquares(int columns) {
        this.columns = columns;
        normal = new double[columns][columns];
        moment = new double[columns];
        factor = new double[columns][columns];
        forward = new double[columns];
    }

    void reset() {
        for (int j = 0; j < columns; j++) {
            moment[j] = 0;
            for (int k = 0; k < columns; k++) {
                normal[j][k] = 0;
            }
        }
    }

    /** Adds the row z with target y. */
    void add(double[] z, double y) {
        for (int j = 0; j < columns; j++) {
            moment[j] += z[j] * y;
            for (int k = 0; k <= j; k++) {
                normal[j][k] += z[j] * z[k];
            }
        }
    }

    /** Writes the coefficients into into[0 .. q); the rows added are kept. */
    void solve(double[] into) {
        int q = columns;
        double[][] a = normal;
        double trace = 0;
        for (int j = 0; j < q; j++) {
            trace += a[j][j];
        }
        double ridge = 1e-10 * trace / q;
        double[][] c = factor;
        for (int j = 0; j < q; j++) {
            double s = a[j][j] + ridge;
            for (int k = 0; k < j; k++) {
                s -= c[j][k] * c[j][k];
            }
            c[j][j] = Math.sqrt(Math.max(s, 1e-300));
            for (int i = j + 1; i < q; i++) {
                double r = a[i][j];
                for (int k = 0; k < j; k++) {
                    r -= c[i][k] * c[j][k];
                }
                c[i][j] = r / c[j][j];
            }
        }
        for (int i = 0; i < q; i++) {
            double s = moment[i];
            for (int k = 0; k < i; k++) {
                s -= c[i][k] * forward[k];
            }
            forward[i] = s / c[i][i];
        }
        for (int i = q - 1; i >= 0; i--) {
            double s = forward[i];
            for (int k = i + 1; k < q; k++) {
                s -= c[k][i] * into[k];
            }
            into[i] = s / c[i][i];
        }
    }
}
