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
 * The simplex method of Nelder and Mead (The Computer Journal 7(4), 1965,
 * 308-313) for an unconstrained minimum, with the usual coefficients:
 * reflection 1, expansion 2, contraction 1/2 and shrinkage 1/2. It stops when
 * the values at the vertices agree to a relative tolerance or after a number of
 * iterations; the values can also agree at vertices that straddle a minimum
 * symmetrically, so the test stops there too. It finds a local minimum of a
 * smooth function; it has no convergence guarantee in general (Lagarias, Reeds,
 * Wright and Wright, SIAM Journal on Optimization 9(1), 1998, 112-147). The
 * Holt-Winters and airline models run it at every fit from their previous and
 * from their initial parameters, and keep the better of the two results.
 *
 * <p>
 * The workspace is allocated once per dimension; the vertices are rows of it
 * and change places by reference, so a minimization allocates nothing.
 */
final class NelderMead {

    /** The function minimized; it must not keep or change its argument. */
    interface Objective {
        double value(double[] point);
    }

    final int dimension;
    // d + 1 vertices, and three spare rows: the reflected, the expanded or
    // contracted point, and the centroid of the best d vertices
    final double[][] vertex;
    final double[] value;
    double[] reflected, trial;
    final double[] centroid;

    NelderMead(int dimension) {
        this.dimension = dimension;
        vertex = new double[dimension + 1][dimension];
        value = new double[dimension + 1];
        reflected = new double[dimension];
        trial = new double[dimension];
        centroid = new double[dimension];
    }

    /**
     * Minimizes f from the simplex start, start + step e_1, ..., start + step e_d,
     * and writes the best vertex into start.
     */
    void minimize(Objective f, double[] start, double step, int maxIterations, double tolerance) {
        int d = dimension;
        for (int i = 0; i <= d; i++) {
            System.arraycopy(start, 0, vertex[i], 0, d);
            if (i > 0) {
                vertex[i][i - 1] += step;
            }
            value[i] = f.value(vertex[i]);
        }
        for (int iteration = 0; iteration < maxIterations; iteration++) {
            // order the vertices by value, best first
            for (int i = 1; i <= d; i++) {
                for (int j = i; j > 0 && value[j] < value[j - 1]; j--) {
                    double tf = value[j];
                    value[j] = value[j - 1];
                    value[j - 1] = tf;
                    double[] tx = vertex[j];
                    vertex[j] = vertex[j - 1];
                    vertex[j - 1] = tx;
                }
            }
            if (Math.abs(value[d] - value[0]) <= tolerance * (Math.abs(value[0]) + 1e-300)) {
                break;
            }
            for (int k = 0; k < d; k++) {
                centroid[k] = 0;
            }
            for (int i = 0; i < d; i++) {
                for (int k = 0; k < d; k++) {
                    centroid[k] += vertex[i][k] / d;
                }
            }
            along(vertex[d], -1, reflected);
            double fr = f.value(reflected);
            if (fr < value[0]) {
                along(vertex[d], -2, trial);
                double fe = f.value(trial);
                if (fe < fr) {
                    replaceWorst(trial, fe);
                } else {
                    replaceWorst(reflected, fr);
                }
            } else if (fr < value[d - 1]) {
                replaceWorst(reflected, fr);
            } else {
                boolean outside = fr < value[d];
                along(vertex[d], outside ? -0.5 : 0.5, trial);
                double fc = f.value(trial);
                if (fc < Math.min(fr, value[d])) {
                    replaceWorst(trial, fc);
                } else {
                    for (int i = 1; i <= d; i++) {
                        for (int k = 0; k < d; k++) {
                            vertex[i][k] = vertex[0][k] + 0.5 * (vertex[i][k] - vertex[0][k]);
                        }
                        value[i] = f.value(vertex[i]);
                    }
                }
            }
        }
        int best = 0;
        for (int i = 1; i <= d; i++) {
            if (value[i] < value[best]) {
                best = i;
            }
        }
        System.arraycopy(vertex[best], 0, start, 0, d);
    }

    // the spare row becomes the worst vertex and the worst row becomes spare
    private void replaceWorst(double[] row, double f) {
        double[] old = vertex[dimension];
        vertex[dimension] = row;
        value[dimension] = f;
        if (row == reflected) {
            reflected = old;
        } else {
            trial = old;
        }
    }

    // centroid + c (point - centroid)
    private void along(double[] point, double c, double[] into) {
        for (int k = 0; k < dimension; k++) {
            into[k] = centroid[k] + c * (point[k] - centroid[k]);
        }
    }
}