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

package org.streamingalgorithms.randomcutforest.summarization;

import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;

/**
 * An epsilon net over weighted rows, read by its heaviest cell.
 *
 * <p>
 * The net starts at the weighted medoid, the row of least weighted L1 distance
 * to the others. Its radius is the weighted median of the rows' L1 distances to
 * the medoid, so the medoid's ball holds at least half the weight. Each further
 * center is the row farthest from the centers chosen so far (Gonzalez's
 * k-center), until every row is within the radius of a center; the centers are
 * then more than the radius apart. Every row goes to its nearest center (ties
 * to the earlier center), and the cell of largest weight is read as the
 * weighted mean of its rows. One cell is one group of nearby rows, so the mean
 * combines values of nearby rows only.
 *
 * <p>
 * Rows of zero weight take no part. The cost is quadratic in the number of rows
 * (the medoid), linear in their length; for the trees of one forest that is a
 * few thousand distances.
 */
public final class EpsilonNet {

    private EpsilonNet() {
    }

    static double l1(float[] a, float[] b) {
        double sum = 0;
        for (int j = 0; j < a.length; j++) {
            sum += Math.abs((double) a[j] - b[j]);
        }
        return sum;
    }

    /**
     * The weighted mean of the heaviest cell of the net over the first n rows.
     *
     * @param rows    rows of one length
     * @param weights a non-negative, finite weight per row
     * @param n       the number of rows read
     * @return the weighted mean of the heaviest cell, or null when no row has
     *         positive weight
     */
    public static float[] heaviestCellMean(float[][] rows, double[] weights, int n) {
        checkArgument(n >= 0 && n <= rows.length && n <= weights.length, "incorrect number of rows");
        double total = 0;
        int live = 0;
        for (int i = 0; i < n; i++) {
            checkArgument(weights[i] >= 0 && Double.isFinite(weights[i]), "weights must be finite, non-negative");
            if (weights[i] > 0) {
                total += weights[i];
                live++;
            }
        }
        if (live == 0) {
            return null;
        }
        // the weighted medoid
        int medoid = -1;
        double best = Double.MAX_VALUE;
        for (int i = 0; i < n; i++) {
            if (weights[i] > 0) {
                double cost = 0;
                for (int k = 0; k < n; k++) {
                    if (weights[k] > 0 && k != i) {
                        cost += weights[k] * l1(rows[i], rows[k]);
                    }
                }
                if (cost < best) {
                    best = cost;
                    medoid = i;
                }
            }
        }
        // the distances to the nearest center so far, and the radius: the weighted
        // median of the distances to the medoid
        double[] nearest = new double[n];
        int[] cell = new int[n];
        int[] order = new int[live];
        int m = 0;
        for (int i = 0; i < n; i++) {
            if (weights[i] > 0) {
                nearest[i] = l1(rows[i], rows[medoid]);
                order[m++] = i;
            }
        }
        sortBy(order, nearest);
        double radius = 0;
        double running = 0;
        for (int j = 0; j < live; j++) {
            running += weights[order[j]];
            if (running >= total / 2) {
                radius = nearest[order[j]];
                break;
            }
        }
        // Gonzalez: the farthest row from the centers is the next center, until all
        // rows are within the radius
        int[] centers = new int[live];
        int count = 0;
        centers[count++] = medoid;
        while (true) {
            int far = -1;
            double farthest = radius;
            for (int i = 0; i < n; i++) {
                if (weights[i] > 0 && nearest[i] > farthest) {
                    farthest = nearest[i];
                    far = i;
                }
            }
            if (far < 0) {
                break;
            }
            centers[count++] = far;
            for (int i = 0; i < n; i++) {
                if (weights[i] > 0) {
                    nearest[i] = Math.min(nearest[i], l1(rows[i], rows[far]));
                }
            }
        }
        // each row to its nearest center, ties to the earlier
        double[] mass = new double[count];
        for (int i = 0; i < n; i++) {
            if (weights[i] > 0) {
                int c = 0;
                double d = l1(rows[i], rows[centers[0]]);
                for (int k = 1; k < count && d > 0; k++) {
                    double e = l1(rows[i], rows[centers[k]]);
                    if (e < d) {
                        d = e;
                        c = k;
                    }
                }
                cell[i] = c;
                mass[c] += weights[i];
            }
        }
        int heaviest = 0;
        for (int k = 1; k < count; k++) {
            if (mass[k] > mass[heaviest]) {
                heaviest = k;
            }
        }
        int length = rows[medoid].length;
        double[] sum = new double[length];
        for (int i = 0; i < n; i++) {
            if (weights[i] > 0 && cell[i] == heaviest) {
                for (int j = 0; j < length; j++) {
                    sum[j] += weights[i] * rows[i][j];
                }
            }
        }
        float[] mean = new float[length];
        for (int j = 0; j < length; j++) {
            mean[j] = (float) (sum[j] / mass[heaviest]);
        }
        return mean;
    }

    // insertion sort of the indexes by their keys; the rows are few
    private static void sortBy(int[] order, double[] keys) {
        for (int j = 1; j < order.length; j++) {
            int v = order[j];
            int i = j - 1;
            while (i >= 0 && keys[order[i]] > keys[v]) {
                order[i + 1] = order[i];
                i--;
            }
            order[i + 1] = v;
        }
    }
}
