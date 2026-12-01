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

package org.streamingalgorithms.randomcutforest.parkservices;

import static java.lang.Math.max;
import static java.lang.Math.min;

import java.util.function.LongToDoubleFunction;

import org.streamingalgorithms.randomcutforest.returntypes.RangeVector;
import org.streamingalgorithms.randomcutforest.returntypes.SampleSummary;
import org.streamingalgorithms.randomcutforest.store.ContextStore;

/**
 * The weighted median and mean and the finite-step solves on the same query
 * star.
 */
final class ContinuationDiffusion {
    private double[] gmdWeight;
    private double[] gmdMarks;
    private double[] gmdValue;
    private double[] gmdMass;
    private double[] gmdPrefix;
    // the block of the last weighted split: its first and last positions, and the
    // weights below it and in it
    private final double[] gmdSplit = new double[4];

    double load(ContextStore store, int[] indices, double[] weights, int n, int blockSize, float[] markScratch,
            LongToDoubleFunction perturbation) {
        int length = markScratch.length;
        ensureGmd(n, length);
        // each point of the star is one terminal: its conductance, with its score
        // factor, and its marks lead by lead
        double total = 0;
        for (int slot = 0; slot < n; slot++) {
            int point = indices[slot];
            gmdWeight[slot] = weights[slot];
            total += weights[slot];
            store.getContinuationInto(point, length / blockSize, markScratch, 0);
            long first = store.getSequence(point) + 1;
            for (int idx = 0; idx < length; idx++) {
                double y = markScratch[idx];
                if (perturbation != null) {
                    y += perturbation.applyAsDouble(first + idx / blockSize);
                }
                gmdMarks[idx * n + slot] = y;
            }
        }
        return total;
    }

    RangeVector solve(int d, int length, double total, boolean absolute, float[] anchor, int gmdSteps, double gmdKappa,
            double z) {
        int n = d;
        double p = SampleSummary.DEFAULT_PERCENTILE;
        RangeVector answer = new RangeVector(length);
        for (int idx = 0; idx < length; idx++) {
            System.arraycopy(gmdMarks, idx * n, gmdValue, 0, d);
            System.arraycopy(gmdWeight, 0, gmdMass, 0, d);
            double value, lower, upper;
            if (absolute && gmdSteps < 0) {
                // the limit: the weighted median, then each tail on its own side of
                // the median's block (below it every value is smaller, above larger)
                value = weightedSplit(gmdValue, gmdMass, 0, d - 1, 0.5 * total, gmdSplit);
                int lt = (int) gmdSplit[0], gt = (int) gmdSplit[1];
                double below = gmdSplit[2], equal = gmdSplit[3];
                double qLower = (1 - p) * total, qUpper = p * total;
                lower = (lt > 0 && qLower <= below) ? weightedSplit(gmdValue, gmdMass, 0, lt - 1, qLower, gmdSplit)
                        : value;
                upper = (gt < d - 1 && qUpper > below + equal)
                        ? weightedSplit(gmdValue, gmdMass, gt + 1, d - 1, qUpper - below - equal, gmdSplit)
                        : value;
            } else if (absolute) {
                sortPairs(gmdValue, gmdMass, 0, d - 1);
                gmdPrefix[0] = 0;
                for (int j = 0; j < d; j++) {
                    gmdPrefix[j + 1] = gmdPrefix[j] + gmdMass[j];
                }
                lower = weightedQuantile(d, 1 - p);
                upper = weightedQuantile(d, p);
                value = anchor[idx];
                double dt = gmdKappa / gmdPrefix[d];
                for (int k = 0; k < gmdSteps; k++) {
                    value = absoluteStep(value, dt, d);
                }
            } else {
                double first = 0, second = 0;
                for (int slot = 0; slot < d; slot++) {
                    first += gmdMass[slot] * gmdValue[slot];
                    second += gmdMass[slot] * gmdValue[slot] * gmdValue[slot];
                }
                double mean = first / total;
                double spread = Math.sqrt(max(0, second / total - mean * mean));
                if (gmdSteps < 0) {
                    value = mean;
                } else {
                    double rK = Math.pow(1.0 / (1.0 + gmdKappa), gmdSteps);
                    value = rK * anchor[idx] + (1 - rK) * mean;
                }
                lower = value - z * spread;
                upper = value + z * spread;
            }
            float v = (float) value;
            answer.values[idx] = v;
            answer.upper[idx] = max(v, (float) upper);
            answer.lower[idx] = min(v, (float) lower);
        }
        return answer;
    }

    // the smallest of the d sorted values whose cumulative weight reaches q of
    // the total
    private double weightedQuantile(int d, double q) {
        double target = q * gmdPrefix[d];
        for (int j = 0; j < d; j++) {
            if (gmdPrefix[j + 1] >= target) {
                return gmdValue[j];
            }
        }
        return gmdValue[d - 1];
    }

    // one implicit step of the absolute star energy from z: the minimizer of
    // (x - z)^2 / (2 dt) + sum_i c_i |x - y_i| over the d sorted values. Between
    // the j-th and the (j+1)-th value the minimizer would be x_j = z - dt (2 P_j -
    // Z), with P_j the weight below; x_j falls with j and the values rise, so the
    // first j with x_j at most the j-th value gives either x_j or, when x_j is not
    // above the value before, that value
    private double absoluteStep(double z, double dt, int d) {
        double total = gmdPrefix[d];
        int lo = 0, hi = d; // the first j in [0, d] with x_j <= value_j (value_d is +infinity)
        while (lo < hi) {
            int mid = (lo + hi) >>> 1;
            double x = z - dt * (2 * gmdPrefix[mid] - total);
            if (x <= gmdValue[mid]) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        double x = z - dt * (2 * gmdPrefix[lo] - total);
        return (lo == 0 || x > gmdValue[lo - 1]) ? x : gmdValue[lo - 1];
    }

    // the smallest of the values from lo to hi at which their cumulative weight, in
    // increasing order, reaches target: what weightedQuantile reads off a sort, by
    // three-way partitions in place (the order of the arrays is lost)
    static double weightedSelect(double[] v, double[] w, int lo, int hi, double target) {
        return weightedSplit(v, w, lo, hi, target, new double[4]);
    }

    // weightedSelect, reporting in block the first and last positions of the
    // values equal to the answer, and the weights from lo below them and in them:
    // the values before the block are smaller, those after it larger
    static double weightedSplit(double[] v, double[] w, int lo, int hi, double target, double[] block) {
        double base = 0; // the weight of the values before lo that the partitions put below
        while (lo < hi) {
            int mid = (lo + hi) >>> 1;
            double a = v[lo], b = v[mid], c = v[hi];
            double pivot = (a < b) ? ((b < c) ? b : max(a, c)) : ((a < c) ? a : max(b, c));
            // [lo, lt) below the pivot, [lt, i) equal, (gt, hi] above
            int lt = lo, i = lo, gt = hi;
            double below = 0, equal = 0;
            while (i <= gt) {
                if (v[i] < pivot) {
                    below += w[i];
                    swap(v, w, lt++, i++);
                } else if (v[i] > pivot) {
                    swap(v, w, i, gt--);
                } else {
                    equal += w[i];
                    i++;
                }
            }
            if (lt > lo && target <= below) {
                hi = lt - 1;
            } else if (target <= below + equal || gt >= hi) {
                block[0] = lt;
                block[1] = gt;
                block[2] = base + below;
                block[3] = equal;
                return pivot;
            } else {
                target -= below + equal;
                base += below + equal;
                lo = gt + 1;
            }
        }
        block[0] = lo;
        block[1] = lo;
        block[2] = base;
        block[3] = w[lo];
        return v[lo];
    }

    // sorts the values from lo to hi, carrying the weights with them
    static void sortPairs(double[] v, double[] w, int lo, int hi) {
        while (hi - lo > 16) {
            int mid = (lo + hi) >>> 1;
            // median of three as the pivot
            if (v[mid] < v[lo]) {
                swap(v, w, mid, lo);
            }
            if (v[hi] < v[lo]) {
                swap(v, w, hi, lo);
            }
            if (v[hi] < v[mid]) {
                swap(v, w, hi, mid);
            }
            double pivot = v[mid];
            int i = lo, j = hi;
            while (i <= j) {
                while (v[i] < pivot) {
                    i++;
                }
                while (v[j] > pivot) {
                    j--;
                }
                if (i <= j) {
                    swap(v, w, i++, j--);
                }
            }
            // the smaller side by recursion, the larger by the loop
            if (j - lo < hi - i) {
                sortPairs(v, w, lo, j);
                lo = i;
            } else {
                sortPairs(v, w, i, hi);
                hi = j;
            }
        }
        for (int i = lo + 1; i <= hi; i++) {
            double a = v[i], b = w[i];
            int j = i - 1;
            while (j >= lo && v[j] > a) {
                v[j + 1] = v[j];
                w[j + 1] = w[j];
                j--;
            }
            v[j + 1] = a;
            w[j + 1] = b;
        }
    }

    private static void swap(double[] v, double[] w, int i, int j) {
        double t = v[i];
        v[i] = v[j];
        v[j] = t;
        t = w[i];
        w[i] = w[j];
        w[j] = t;
    }

    private void ensureGmd(int n, int length) {
        if (gmdWeight == null || gmdWeight.length < n) {
            gmdWeight = new double[n];
            gmdValue = new double[n];
            gmdMass = new double[n];
            gmdPrefix = new double[n + 1];
        }
        if (gmdMarks == null || gmdMarks.length < n * length) {
            gmdMarks = new double[n * length];
        }
    }

}
