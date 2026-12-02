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

import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;
import static org.streamingalgorithms.randomcutforest.CommonUtils.checkNotNull;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import org.streamingalgorithms.randomcutforest.RandomCutForest;

/**
 * The k-way normalized cut of a {@link CutKernel}'s reference points, kept warm
 * from one call to the next. A cut has three steps: a spectral start, subspace
 * iteration for the leading eigenvectors of D^-1/2 K D^-1/2 and k-means on
 * their normalized rows; the number of clusters, the modes before the largest
 * ratio of successive relaxed cuts 1 - mu, up to maxClusters, unless fixed; and
 * a descent on the exact normalized cut, which no sweep raises while K is
 * positive semidefinite. Every product with K is a pair of passes over the
 * trees.
 *
 * <p>
 * Successive calls on a stream are warm: each reference point starts from the
 * eigenvector row of the nearest reference point of the last call, the k-means
 * seeds are the last clusters' means in the new embedding, fewer iterations are
 * run, and the clusters take the labels of the last clusters they overlap most,
 * so labels persist from call to call.
 */
public final class NormalizedCut {

    static final int MODES = 16;
    static final int COLD_ITERATIONS = 40;
    static final int WARM_ITERATIONS = 10;
    static final int SWEEPS = 20;
    static final int KMEANS_ITERATIONS = 50;
    static final double MIN_JUMP = 2;
    /** The defaults of {@link #of(RandomCutForest)}. */
    public static final int DEFAULT_REFERENCES = 300;
    public static final int DEFAULT_MAX_CLUSTERS = 12;
    public static final double DEFAULT_TEMPERATURE = 0.05;

    private final int maxClusters;
    private float[][] lastPoint;
    private double[][] lastRow;
    private int[] lastLabel;
    private int[] nearest = new int[0];

    public NormalizedCut() {
        this(DEFAULT_MAX_CLUSTERS);
    }

    /** A cut that looks for at most maxClusters clusters. */
    public NormalizedCut(int maxClusters) {
        checkArgument(maxClusters >= 1, "maxClusters must be positive");
        this.maxClusters = maxClusters;
    }

    /**
     * A cold cut of the forest as it stands: 300 reference points drawn by their
     * copies, all trees, temperature five percent of the median root range, and the
     * number of clusters found.
     */
    public static Partition of(RandomCutForest forest) {
        Random random = new Random(17);
        float[][] references = CutKernel.references(forest, DEFAULT_REFERENCES, random);
        return new NormalizedCut().cut(
                CutKernel.of(forest, references, Integer.MAX_VALUE, Affinity.temperature(DEFAULT_TEMPERATURE), random));
    }

    /** The cut of the kernel's reference points, the number of clusters found. */
    public Partition cut(CutKernel kernel) {
        return solve(kernel, 0);
    }

    /** The cut of the kernel's reference points into k clusters. */
    public Partition cut(CutKernel kernel, int k) {
        checkArgument(k >= 1, "k must be positive");
        return solve(kernel, k);
    }

    private Partition solve(CutKernel kernel, int fixedK) {
        checkNotNull(kernel, "kernel must not be null");
        int n = kernel.size();
        float[][] point = kernel.points();
        double[] degree = kernel.degrees();
        if (n == 0) {
            return new Partition(kernel, 0, new int[0], 0, degree, new double[0], new double[0][0], 0, 0);
        }
        int m = Math.min(MODES, n);
        double[] s = new double[n];
        for (int i = 0; i < n; i++) {
            s[i] = 1 / Math.sqrt(degree[i]);
        }

        // ---- the start: the last call's rows, carried from the nearest last point
        nearest = new int[n];
        Arrays.fill(nearest, -1);
        if (lastPoint != null) {
            for (int i = 0; i < n; i++) {
                nearest[i] = closest(lastPoint, point[i]);
            }
        }
        boolean warm = lastRow != null && lastRow.length > 0 && lastRow[0].length == m;
        double[][] v = new double[n][m];
        Random random = new Random(17);
        for (int i = 0; i < n; i++) {
            if (warm && nearest[i] >= 0) {
                System.arraycopy(lastRow[nearest[i]], 0, v[i], 0, m);
            } else {
                for (int c = 0; c < m; c++) {
                    v[i][c] = random.nextGaussian();
                }
            }
            v[i][0] = Math.sqrt(degree[i]); // the exact leading eigenvector
        }

        // ---- subspace iteration on A = D^-1/2 K D^-1/2, then Rayleigh-Ritz
        double[][] z = new double[n][m], scaled = new double[n][m];
        orthonormalize(v);
        for (int it = warm ? WARM_ITERATIONS : COLD_ITERATIONS; it > 0; it--) {
            applyA(kernel, s, v, scaled, z, m);
            orthonormalize(z);
            double[][] swap = v;
            v = z;
            z = swap;
        }
        applyA(kernel, s, v, scaled, z, m);
        double[][] b = new double[m][m];
        for (int p = 0; p < m; p++) {
            for (int c = 0; c < m; c++) {
                for (int i = 0; i < n; i++) {
                    b[p][c] += v[i][p] * z[i][c];
                }
            }
        }
        for (int p = 0; p < m; p++) {
            for (int c = p + 1; c < m; c++) {
                b[p][c] = b[c][p] = 0.5 * (b[p][c] + b[c][p]);
            }
        }
        double[][] w = new double[m][m];
        double[] lambda = jacobi(b, w);
        Integer[] order = new Integer[m];
        for (int c = 0; c < m; c++) {
            order[c] = c;
        }
        Arrays.sort(order, (x, y) -> Double.compare(lambda[y], lambda[x]));
        double[] mu = new double[m];
        double[][] basis = new double[n][m];
        for (int c = 0; c < m; c++) {
            mu[c] = lambda[order[c]];
            for (int i = 0; i < n; i++) {
                for (int p = 0; p < m; p++) {
                    basis[i][c] += v[i][p] * w[p][order[c]];
                }
            }
        }

        // ---- the number of clusters, and k-means on the normalized rows
        int k = (fixedK > 0) ? Math.min(fixedK, m) : elbow(mu, maxClusters);
        int dim = k;
        double[][] y = new double[n][k];
        for (int i = 0; i < n; i++) {
            double norm = 0;
            for (int c = 0; c < k; c++) {
                norm += basis[i][c] * basis[i][c];
            }
            norm = Math.sqrt(Math.max(norm, 1e-300));
            for (int c = 0; c < k; c++) {
                y[i][c] = basis[i][c] / norm;
            }
        }
        int[] label = (k <= 1) ? new int[n] : kmeans(y, degree, k, seeds(y, degree, k), 7L);
        k = compact(label);

        // ---- descent on the exact normalized cut
        int sweeps = descend(kernel, label, k, degree);
        k = compact(label);
        double ncut = ncut(kernel, label, k, degree);
        relabel(label, k, degree);

        lastPoint = point;
        lastRow = basis;
        lastLabel = label.clone();
        return new Partition(kernel, k, label, ncut, degree, mu, basis, dim, sweeps);
    }

    private static int closest(float[][] candidates, float[] p) {
        int best = -1;
        double bd = Double.MAX_VALUE;
        for (int j = 0; j < candidates.length; j++) {
            double d = 0;
            for (int e = 0; e < p.length && d < bd; e++) {
                double t = (double) p[e] - candidates[j][e];
                d += t * t;
            }
            if (d < bd) {
                bd = d;
                best = j;
            }
        }
        return best;
    }

    /** z = A v, A = D^-1/2 K D^-1/2. */
    private static void applyA(CutKernel kernel, double[] s, double[][] v, double[][] scaled, double[][] z, int m) {
        for (int i = 0; i < v.length; i++) {
            for (int c = 0; c < m; c++) {
                scaled[i][c] = s[i] * v[i][c];
            }
        }
        kernel.product(scaled, z, m);
        for (int i = 0; i < z.length; i++) {
            for (int c = 0; c < m; c++) {
                z[i][c] *= s[i];
            }
        }
    }

    /**
     * The modes before the largest ratio of successive relaxed cuts; one below
     * MIN_JUMP.
     */
    public static int elbow(double[] mu, int kMax) {
        int best = 1;
        double bestJump = 0;
        for (int i = 2; i <= Math.min(kMax, mu.length - 1); i++) {
            double jump = Math.max(0, 1 - mu[i]) / Math.max(Math.max(0, 1 - mu[i - 1]), 1e-12);
            if (jump > bestJump) {
                bestJump = jump;
                best = i;
            }
        }
        return (bestJump >= MIN_JUMP) ? best : 1;
    }

    /**
     * k-means seeds: the degree-weighted means of the last call's clusters in this
     * embedding, heaviest first; null on a cold call.
     */
    private double[][] seeds(double[][] y, double[] weight, int k) {
        if (lastLabel == null) {
            return null;
        }
        Map<Integer, double[]> sum = new HashMap<>();
        Map<Integer, Double> mass = new HashMap<>();
        for (int i = 0; i < y.length; i++) {
            if (nearest[i] < 0) {
                continue;
            }
            int old = lastLabel[nearest[i]];
            double[] acc = sum.computeIfAbsent(old, key -> new double[k]);
            for (int e = 0; e < k; e++) {
                acc[e] += weight[i] * y[i][e];
            }
            mass.merge(old, weight[i], Double::sum);
        }
        List<Integer> heaviest = new ArrayList<>(mass.keySet());
        heaviest.sort((a, b) -> Double.compare(mass.get(b), mass.get(a)));
        double[][] seeds = new double[Math.min(k, heaviest.size())][];
        for (int c = 0; c < seeds.length; c++) {
            double[] acc = sum.get(heaviest.get(c));
            double total = mass.get(heaviest.get(c));
            seeds[c] = new double[k];
            for (int e = 0; e < k; e++) {
                seeds[c][e] = acc[e] / total;
            }
        }
        return (seeds.length == 0) ? null : seeds;
    }

    /** Degree-weighted k-means; missing seeds by weighted k-means++. */
    static int[] kmeans(double[][] y, double[] weight, int k, double[][] seeds, long seed) {
        int n = y.length, dim = y[0].length, have = 0;
        Random random = new Random(seed);
        double[][] center = new double[k][];
        if (seeds != null) {
            for (; have < Math.min(k, seeds.length); have++) {
                center[have] = seeds[have].clone();
            }
        }
        if (have == 0) {
            center[have++] = y[pick(weight, sum(weight) * random.nextDouble())].clone();
        }
        double[] d2 = new double[n];
        while (have < k) {
            for (int i = 0; i < n; i++) {
                double best = Double.MAX_VALUE;
                for (int q = 0; q < have; q++) {
                    best = Math.min(best, dist2(y[i], center[q]));
                }
                d2[i] = weight[i] * best;
            }
            center[have++] = y[pick(d2, sum(d2) * random.nextDouble())].clone();
        }
        int[] label = new int[n];
        Arrays.fill(label, -1);
        for (int it = 0; it < KMEANS_ITERATIONS; it++) {
            boolean changed = false;
            for (int i = 0; i < n; i++) {
                int best = 0;
                double bd = Double.MAX_VALUE;
                for (int q = 0; q < k; q++) {
                    double dd = dist2(y[i], center[q]);
                    if (dd < bd) {
                        bd = dd;
                        best = q;
                    }
                }
                changed |= label[i] != best;
                label[i] = best;
            }
            if (!changed) {
                break;
            }
            double[][] total = new double[k][dim];
            double[] mass = new double[k];
            for (int i = 0; i < n; i++) {
                mass[label[i]] += weight[i];
                for (int e = 0; e < dim; e++) {
                    total[label[i]][e] += weight[i] * y[i][e];
                }
            }
            for (int q = 0; q < k; q++) {
                for (int e = 0; mass[q] > 0 && e < dim; e++) {
                    center[q][e] = total[q][e] / mass[q];
                }
            }
        }
        return label;
    }

    private static double sum(double[] a) {
        double s = 0;
        for (double x : a) {
            s += x;
        }
        return s;
    }

    private static int pick(double[] weight, double u) {
        for (int i = 0; i < weight.length; i++) {
            u -= weight[i];
            if (u <= 0) {
                return i;
            }
        }
        return weight.length - 1;
    }

    private static double dist2(double[] a, double[] b) {
        double s = 0;
        for (int e = 0; e < a.length; e++) {
            double t = a[e] - b[e];
            s += t * t;
        }
        return s;
    }

    /**
     * Relabels to 0..k-1 in order of first appearance; returns k (at least one).
     */
    public static int compact(int[] label) {
        Map<Integer, Integer> map = new HashMap<>();
        for (int i = 0; i < label.length; i++) {
            label[i] = map.computeIfAbsent(label[i], key -> map.size());
        }
        return Math.max(1, map.size());
    }

    /** z[i][c] = sum over the points j of cluster c of K(i, j). */
    private static double[][] clusterAffinity(CutKernel kernel, int[] label, int k) {
        int n = label.length;
        double[][] x = new double[n][k], z = new double[n][k];
        for (int i = 0; i < n; i++) {
            x[i][label[i]] = 1;
        }
        kernel.product(x, z, k);
        return z;
    }

    /**
     * The k-way normalized cut: the sum over clusters of (volume - association) /
     * volume.
     */
    public static double ncut(CutKernel kernel, int[] label, int k, double[] degree) {
        if (k <= 1) {
            return 0;
        }
        double[][] z = clusterAffinity(kernel, label, k);
        double[] vol = new double[k], assoc = new double[k];
        for (int i = 0; i < label.length; i++) {
            vol[label[i]] += degree[i];
            assoc[label[i]] += z[i][label[i]];
        }
        double total = 0;
        for (int c = 0; c < k; c++) {
            total += (vol[c] > 0) ? (vol[c] - assoc[c]) / vol[c] : 0;
        }
        return total;
    }

    /**
     * Weighted k-means in the feature space of K, weights the degrees: the squared
     * distance of point i from cluster c is, up to a term of i alone, assoc(c) /
     * vol(c)^2 - 2 K(i, c) / (d_i vol(c)); every point moves at once to a strictly
     * closer cluster, except a cluster's last point. Returns the sweeps that moved
     * a point.
     */
    static int descend(CutKernel kernel, int[] label, int k, double[] degree) {
        return descend(kernel, label, k, degree, SWEEPS);
    }

    /**
     * Refines any partition of a kernel's reference points, in place, by the
     * descent above, for at most maxSweeps sweeps; returns the sweeps that moved a
     * point.
     */
    public static int descend(CutKernel kernel, int[] label, int k, double[] degree, int maxSweeps) {
        if (k <= 1) {
            return 0;
        }
        int n = label.length, sweeps = 0;
        double[] vol = new double[k], assoc = new double[k];
        int[] count = new int[k];
        while (sweeps < maxSweeps) {
            double[][] z = clusterAffinity(kernel, label, k);
            Arrays.fill(vol, 0);
            Arrays.fill(assoc, 0);
            Arrays.fill(count, 0);
            for (int i = 0; i < n; i++) {
                vol[label[i]] += degree[i];
                assoc[label[i]] += z[i][label[i]];
                count[label[i]]++;
            }
            int moves = 0;
            int[] next = label.clone();
            for (int i = 0; i < n; i++) {
                int c0 = label[i], to = c0;
                double best = assoc[c0] / (vol[c0] * vol[c0]) - 2 * z[i][c0] / (degree[i] * vol[c0]);
                for (int c = 0; c < k; c++) {
                    if (c == c0 || vol[c] <= 0) {
                        continue;
                    }
                    double there = assoc[c] / (vol[c] * vol[c]) - 2 * z[i][c] / (degree[i] * vol[c]);
                    if (there < best - 1e-12 * Math.abs(best)) {
                        best = there;
                        to = c;
                    }
                }
                if (to != c0 && count[c0] > 1) {
                    next[i] = to;
                    count[c0]--;
                    moves++;
                }
            }
            if (moves == 0) {
                break;
            }
            System.arraycopy(next, 0, label, 0, n);
            sweeps++;
        }
        return sweeps;
    }

    /**
     * Gives each cluster the last call's label that most of its volume carried
     * (through the nearest last points), heaviest pairs first, keeping labels in
     * 0..k-1; the rest take the labels left.
     */
    private void relabel(int[] label, int k, double[] degree) {
        if (lastLabel == null || k <= 1) {
            return;
        }
        double[][] overlap = new double[k][k];
        for (int i = 0; i < label.length; i++) {
            int old = (nearest[i] >= 0) ? lastLabel[nearest[i]] : -1;
            if (old >= 0 && old < k) {
                overlap[label[i]][old] += degree[i];
            }
        }
        int[] to = new int[k];
        Arrays.fill(to, -1);
        boolean[] taken = new boolean[k];
        for (int step = 0; step < k; step++) {
            int bc = -1, bo = -1;
            double best = 0;
            for (int c = 0; c < k; c++) {
                for (int o = 0; o < k; o++) {
                    if (to[c] < 0 && !taken[o] && overlap[c][o] > best) {
                        best = overlap[c][o];
                        bc = c;
                        bo = o;
                    }
                }
            }
            if (bc < 0) {
                break;
            }
            to[bc] = bo;
            taken[bo] = true;
        }
        for (int c = 0, free = 0; c < k; c++) {
            if (to[c] < 0) {
                while (taken[free]) {
                    free++;
                }
                to[c] = free;
                taken[free] = true;
            }
        }
        for (int i = 0; i < label.length; i++) {
            label[i] = to[label[i]];
        }
    }

    /**
     * Modified Gram-Schmidt on the columns, twice, restarting a collapsed column.
     */
    static void orthonormalize(double[][] z) {
        int n = z.length, m = z[0].length;
        for (int c = 0; c < m; c++) {
            double norm = 0;
            for (int attempt = 0; attempt <= n; attempt++) {
                for (int pass = 0; pass < 2; pass++) {
                    for (int p = 0; p < c; p++) {
                        double dot = 0;
                        for (int i = 0; i < n; i++) {
                            dot += z[i][c] * z[i][p];
                        }
                        for (int i = 0; i < n; i++) {
                            z[i][c] -= dot * z[i][p];
                        }
                    }
                }
                norm = 0;
                for (int i = 0; i < n; i++) {
                    norm += z[i][c] * z[i][c];
                }
                norm = Math.sqrt(norm);
                if (norm >= 1e-12) {
                    break;
                }
                for (int i = 0; i < n; i++) {
                    z[i][c] = (i == (c + attempt) % n) ? 1 : 0;
                }
            }
            for (int i = 0; i < n; i++) {
                z[i][c] /= norm;
            }
        }
    }

    /**
     * Cyclic Jacobi for a small symmetric matrix; the columns of vectors are its
     * eigenvectors.
     */
    static double[] jacobi(double[][] input, double[][] vectors) {
        int m = input.length;
        double[][] a = new double[m][];
        for (int p = 0; p < m; p++) {
            a[p] = input[p].clone();
            Arrays.fill(vectors[p], 0);
            vectors[p][p] = 1;
        }
        for (int sweep = 0; sweep < 100; sweep++) {
            double off = 0;
            for (int p = 0; p < m; p++) {
                for (int q = p + 1; q < m; q++) {
                    off += a[p][q] * a[p][q];
                }
            }
            if (off < 1e-26) {
                break;
            }
            for (int p = 0; p < m; p++) {
                for (int q = p + 1; q < m; q++) {
                    if (Math.abs(a[p][q]) < 1e-300) {
                        continue;
                    }
                    double theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
                    double t = (theta >= 0 ? 1.0 : -1.0) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
                    double cos = 1 / Math.sqrt(t * t + 1), sin = t * cos;
                    rotate(a, vectors, p, q, cos, sin, m);
                }
            }
        }
        double[] out = new double[m];
        for (int p = 0; p < m; p++) {
            out[p] = a[p][p];
        }
        return out;
    }

    private static void rotate(double[][] a, double[][] vectors, int p, int q, double cos, double sin, int m) {
        for (int k = 0; k < m; k++) {
            double akp = a[k][p], akq = a[k][q];
            a[k][p] = cos * akp - sin * akq;
            a[k][q] = sin * akp + cos * akq;
        }
        for (int k = 0; k < m; k++) {
            double apk = a[p][k], aqk = a[q][k];
            a[p][k] = cos * apk - sin * aqk;
            a[q][k] = sin * apk + cos * aqk;
        }
        for (int k = 0; k < m; k++) {
            double vkp = vectors[k][p], vkq = vectors[k][q];
            vectors[k][p] = cos * vkp - sin * vkq;
            vectors[k][q] = sin * vkp + cos * vkq;
        }
    }
}
