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

package org.streamingalgorithms.randomcutforest.examples.warmcuts;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

import org.streamingalgorithms.randomcutforest.RandomCutForest;
import org.streamingalgorithms.randomcutforest.cut.Affinity;
import org.streamingalgorithms.randomcutforest.cut.CutKernel;
import org.streamingalgorithms.randomcutforest.cut.NormalizedCut;
import org.streamingalgorithms.randomcutforest.tree.SetVisitor;

/**
 * One frame's reference points and the trees they are read through: the
 * library's {@link CutKernel}, with what the write-up measures beyond the cut
 * itself. The products, degrees, the normalized cut and its descent are the
 * kernel's and {@link NormalizedCut}'s; here are the fixed-class assignment of
 * the fan, the coordinates' responses and the reweighted second cut, the
 * spectral residual and Kriging variance of new points, and the collusive cut.
 */
final class Snapshot {

    final CutKernel kernel;
    final float[][] point;
    final int n, trees;
    final double h, rootRange;
    final RandomCutForest forest;

    Snapshot(CutKernel kernel, RandomCutForest forest, double h) {
        this.kernel = kernel;
        this.point = kernel.points();
        this.n = point.length;
        this.trees = kernel.trees();
        this.rootRange = kernel.rootRange();
        this.h = h;
        this.forest = forest;
    }

    /**
     * references stored points drawn by their copies (or the points given, when
     * given is not null) under cutTrees trees drawn without replacement, at
     * temperature hFraction of the median root range, or by isolation.
     */
    static Snapshot routed(RandomCutForest forest, float[][] given, int references, int cutTrees, Random random,
            double hFraction, boolean isolation) {
        float[][] drawn = CutKernel.references(forest, references, random);
        CutKernel kernel = CutKernel.of(forest, (given != null) ? given : drawn, cutTrees,
                isolation ? Affinity.isolation() : Affinity.temperature(hFraction), random);
        return new Snapshot(kernel, forest, hFraction * kernel.rootRange());
    }

    /** The reference points members, under the same trees. */
    Snapshot restrict(int[] members) {
        return new Snapshot(kernel.subset(members), forest, h);
    }

    double[] degrees() {
        return kernel.degrees();
    }

    void multiply(double[][] x, double[][] y, int m) {
        kernel.product(x, y, m);
    }

    double ncut(int[] label, int k, double[] degree) {
        return NormalizedCut.ncut(kernel, label, k, degree);
    }

    int descend(int[] label, int k, double[] degree, int sweeps) {
        return NormalizedCut.descend(kernel, label, k, degree, sweeps);
    }

    static double[][] oneHot(int[] label, int n, int k) {
        double[][] x = new double[n][k];
        for (int i = 0; i < n; i++) {
            x[i][label[i]] = 1;
        }
        return x;
    }

    /**
     * Points outside the reference set, each assigned to the cluster the descent
     * would move it to, by its routed row.
     */
    int[] assign(float[][] q, int[] label, int k, double[] degree) {
        int[] out = new int[q.length];
        if (k <= 1) {
            return out;
        }
        double[][] x = oneHot(label, n, k), z = new double[n][k], aff = new double[q.length][k];
        kernel.product(x, z, k);
        kernel.rows(q, x, aff, k);
        double[] vol = new double[k], assoc = new double[k];
        for (int i = 0; i < n; i++) {
            vol[label[i]] += degree[i];
            assoc[label[i]] += z[i][label[i]];
        }
        for (int p = 0; p < q.length; p++) {
            double dq = 1.0; // its own affinity, as for a reference point
            for (int e = 0; e < k; e++) {
                dq += aff[p][e];
            }
            double best = Double.MAX_VALUE;
            for (int e = 0; e < k; e++) {
                double cost = (vol[e] > 0) ? assoc[e] / (vol[e] * vol[e]) - 2 * aff[p][e] / (dq * vol[e])
                        : Double.MAX_VALUE;
                if (cost < best) {
                    best = cost;
                    out[p] = e;
                }
            }
        }
        return out;
    }

    /**
     * How the relaxed cut responds to each coordinate's scale. With the affinity of
     * a pair parted at v written exp(-sum_j theta_j R_j(v) / h), theta = 1, an
     * eigenpair (mu, u) of (W, D) with u'Du = 1 moves by d mu / d theta_j = -u' V_j
     * u + mu sum_i u_i^2 (V_j 1)_i, V_j the kernel with R_j(v) / h exp(-R(v) / h)
     * at the slots and zero at the leaves. Summed over the slow modes of the start
     * (or the candidate count when no gap counts): row 0 the importance of each
     * coordinate, row 1 its share sum_i (V_j 1)_i. Null without a temperature.
     */
    double[][] coordinateResponse(Cuts cuts) {
        int e = Math.max(cuts.dim, cuts.candidate);
        if (!(kernel.scale() > 0) || cuts.basis == null || e <= 1 || trees == 0) {
            return null;
        }
        int dim = point[0].length, m = e; // modes 1 .. e - 1, then a column of ones
        double[][] x = new double[n][m], y = new double[n][m], response = new double[2][dim];
        for (int i = 0; i < n; i++) {
            double sd = Math.sqrt(cuts.degree[i]);
            for (int c = 1; c < e; c++) {
                x[i][c - 1] = cuts.basis[i][c] / sd;
            }
            x[i][m - 1] = 1.0;
        }
        double scale = kernel.scale();
        for (int j = 0; j < dim; j++) {
            final int axis = j;
            kernel.withAffinity((tree, root) -> {
                double[] w = new double[tree.getCount()];
                for (int s = 0; s < w.length; s++) {
                    w[s] = tree.isLeaf(s) ? 0
                            : Math.exp(-tree.range(s) / scale) * (tree.upper(s, axis) - tree.lower(s, axis)) / scale;
                }
                return w;
            }).product(x, y, m);
            double share = 0, importance = 0;
            for (int i = 0; i < n; i++) {
                share += y[i][m - 1];
            }
            for (int c = 1; c < e; c++) {
                double quadratic = 0, diagonal = 0;
                for (int i = 0; i < n; i++) {
                    double u = x[i][c - 1];
                    quadratic += u * y[i][c - 1];
                    diagonal += u * u * y[i][m - 1];
                }
                importance += -quadratic + cuts.mu[c] * diagonal;
            }
            response[0][j] = importance;
            response[1][j] = share;
        }
        return response;
    }

    /**
     * The same trees and reference points with each coordinate's side weighted: a
     * pair parted at slot s has affinity exp(-sum_j theta_j R_j(s) / h'), h'
     * hFraction of the median weighted root range. No tree is rebuilt.
     */
    Snapshot reweighted(double[] theta, double hFraction) {
        double[] roots = new double[trees];
        for (int t = 0; t < trees; t++) {
            roots[t] = weightedRange(kernel.slots(t), 0, theta);
        }
        Arrays.sort(roots);
        double hw = hFraction * Math.max((roots.length == 0) ? 1.0 : roots[roots.length / 2], 1e-12);
        CutKernel weighted = kernel.withAffinity(new Affinity() {
            @Override
            public double[] of(SetVisitor.Reading tree, double rootRange) {
                double[] f = new double[tree.getCount()];
                for (int s = 0; s < f.length; s++) {
                    f[s] = tree.isLeaf(s) ? 1 : Math.exp(-weightedRange(tree, s, theta) / hw);
                }
                return f;
            }

            @Override
            public double scale(double rootRange) {
                return hw;
            }
        });
        return new Snapshot(weighted, forest, hw);
    }

    static double weightedRange(SetVisitor.Reading tree, int s, double[] theta) {
        double sum = 0;
        for (int j = 0; j < theta.length; j++) {
            sum += theta[j] * (tree.upper(s, j) - tree.lower(s, j));
        }
        return sum;
    }

    /**
     * The Nystrom residual of each point against the spectral start: one less the
     * share of its inserted row (unit norm in the kernel's feature space) that the
     * start's modes explain, sum_c mu_c v_c^2 with v_c = sum_j k(x, j) u_c(j) /
     * (sqrt(d_j) mu_c). Null without a temperature.
     */
    double[] spectralResidual(float[][] q, Cuts cuts) {
        int dim = cuts.dim;
        if (!(kernel.scale() > 0) || cuts.basis == null || dim < 1) {
            return null;
        }
        double[][] w = new double[n][dim], e = new double[q.length][dim];
        for (int j = 0; j < n; j++) {
            double sd = Math.sqrt(cuts.degree[j]);
            for (int c = 0; c < dim; c++) {
                w[j][c] = (Math.abs(cuts.mu[c]) > 1e-12) ? cuts.basis[j][c] / (sd * cuts.mu[c]) : 0.0;
            }
        }
        kernel.insertedRows(forest, q, w, e, dim);
        double[] out = new double[q.length];
        for (int x = 0; x < q.length; x++) {
            double explained = 0;
            for (int c = 0; c < dim; c++) {
                explained += cuts.mu[c] * e[x][c] * e[x][c];
            }
            out[x] = 1.0 - explained;
        }
        return out;
    }

    /**
     * The Kriging variance of each point given the reference points: 1 - k' (W +
     * nugget I)^-1 k, k its inserted row, the squared distance in the kernel's
     * feature space from the point to the span of the reference points. One
     * Cholesky factor L, then |L^-1 k|^2, whose columns are routed as any weights
     * are. Null without a temperature.
     */
    double[] krigingVariance(float[][] q, double nugget) {
        if (!(kernel.scale() > 0) || n == 0) {
            return null;
        }
        double[][] a = new double[n][n], identity = new double[n][n];
        for (int i = 0; i < n; i++) {
            identity[i][i] = 1;
        }
        kernel.product(identity, a, n);
        for (int i = 0; i < n; i++) {
            a[i][i] += nugget;
        }
        double[][] inverse = invertLower(cholesky(a)), w = new double[n][n], z = new double[q.length][n];
        for (int j = 0; j < n; j++) {
            for (int c = j; c < n; c++) {
                w[j][c] = inverse[c][j]; // L^-1 is lower: only c >= j
            }
        }
        kernel.insertedRows(forest, q, w, z, n);
        double[] out = new double[q.length];
        for (int x = 0; x < q.length; x++) {
            double explained = 0;
            for (int c = 0; c < n; c++) {
                explained += z[x][c] * z[x][c];
            }
            out[x] = 1.0 - explained;
        }
        return out;
    }

    static double[][] cholesky(double[][] a) {
        int n = a.length;
        double[][] l = new double[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j <= i; j++) {
                double sum = a[i][j];
                for (int k = 0; k < j; k++) {
                    sum -= l[i][k] * l[j][k];
                }
                if (i == j) {
                    if (!(sum > 0)) {
                        throw new IllegalArgumentException("matrix is not positive definite");
                    }
                    l[i][i] = Math.sqrt(sum);
                } else {
                    l[i][j] = sum / l[j][j];
                }
            }
        }
        return l;
    }

    static double[][] invertLower(double[][] l) {
        int n = l.length;
        double[][] inv = new double[n][n];
        for (int j = 0; j < n; j++) {
            inv[j][j] = 1.0 / l[j][j];
            for (int i = j + 1; i < n; i++) {
                double sum = 0;
                for (int k = j; k < i; k++) {
                    sum -= l[i][k] * inv[k][j];
                }
                inv[i][j] = sum / l[i][i];
            }
        }
        return inv;
    }

    static final class Collusive {
        /** Per reference point, the collusive cut: the mean over trees of CC_t. */
        double[] cc;
        /** Trees with a descendant set that gains, by the tree's own affinities. */
        int proposing;
        /** Of those, the trees whose best set also lowers the pooled normalized cut. */
        int approved;
        /**
         * The largest pooled gain among the proposals (zero or less: none approved).
         */
        double bestGain;
        /**
         * The set with that gain, its class and where it would go; null without one.
         */
        int[] block;
        int from, to;
    }

    /**
     * The collusive cut of a partition (Theorem "The collusive cut" of the
     * write-up). In each tree a descendant set C that lies inside one class A, and
     * is not all of it, may change class together; the tree reads that move with
     * its own affinities and the pooled volumes,
     *
     * <pre>
     *   gain_t(C -> B) = cut_t(A)/V_A + cut_t(B)/V_B
     *                  - (cut_t(A) - cut_t(C) + 2 W_t(C, A \ C)) / (V_A - V_C)
     *                  - (cut_t(B) + cut_t(C) - 2 W_t(C, B)) / (V_B + V_C)
     * </pre>
     *
     * and CC_t(i) is the largest gain per member over the sets on the path of i,
     * the point alone included, or zero. All of it is two passes of a tree, O(k) a
     * slot. Each tree's best set is then a proposal, tested against the pooled
     * affinity with one more product. Null for one cluster.
     */
    Collusive collusive(int[] label, int k, double[] degree) {
        if (k <= 1 || n == 0) {
            return null;
        }
        Collusive out = new Collusive();
        out.cc = new double[n];
        int[] classSize = new int[k];
        double[] vol = new double[k];
        for (int i = 0; i < n; i++) {
            classSize[label[i]]++;
            vol[label[i]] += degree[i];
        }
        double[][] pooled = new double[n][k]; // W(i, A_c)
        kernel.product(oneHot(label, n, k), pooled, k);
        double[][] z = new double[n][k];
        double[] cut = new double[k], prefixW = new double[(n + 1) * k], prefixV = new double[n + 1];
        double[] best = new double[n];
        List<int[]> proposals = new ArrayList<>(); // {tree, slot, from, to}
        List<int[]> blocks = new ArrayList<>();
        for (int t = 0; t < trees; t++) {
            SetVisitor.Reading r = kernel.slots(t);
            double[] f = kernel.affinities(t);
            int c = r.getCount();
            // the reference points ordered by leaf: those below slot v are mem[lo[v],
            // hi[v])
            int[] leaf = kernel.leaves(t), mem = new int[n], lo = new int[c], hi = new int[c], at = new int[c + 1];
            for (int i = 0; i < n; i++) {
                at[leaf[i] + 1]++;
            }
            for (int v = 0; v < c; v++) {
                at[v + 1] += at[v];
            }
            int[] fill = Arrays.copyOf(at, c);
            for (int i = 0; i < n; i++) {
                mem[fill[leaf[i]]++] = i;
            }
            int[] end = new int[c]; // one past the last slot below v, in pre-order
            for (int v = c - 1; v >= 0; v--) {
                end[v] = r.isLeaf(v) ? v + 1 : end[r.right(v)];
                lo[v] = at[v];
                hi[v] = at[end[v]];
            }
            // the tree's class products, by the two passes
            double[] count = new double[c * k], acc = new double[c * k];
            for (int v = c - 1; v >= 0; v--) {
                if (r.isLeaf(v)) {
                    for (int p = lo[v]; p < hi[v]; p++) {
                        count[v * k + label[mem[p]]]++;
                    }
                } else {
                    for (int e = 0; e < k; e++) {
                        count[v * k + e] = count[r.left(v) * k + e] + count[r.right(v) * k + e];
                    }
                }
            }
            Arrays.fill(cut, 0.0);
            for (int v = 0; v < c; v++) {
                if (!r.isLeaf(v)) {
                    int a = r.left(v), b = r.right(v);
                    for (int e = 0; e < k; e++) {
                        acc[a * k + e] = acc[v * k + e] + f[v] * count[b * k + e];
                        acc[b * k + e] = acc[v * k + e] + f[v] * count[a * k + e];
                    }
                    continue;
                }
                for (int p = lo[v]; p < hi[v]; p++) {
                    int i = mem[p];
                    double d = 0;
                    for (int e = 0; e < k; e++) {
                        z[i][e] = acc[v * k + e] + count[v * k + e];
                        d += z[i][e];
                    }
                    cut[label[i]] += d - z[i][label[i]];
                }
            }
            for (int p = 0; p < n; p++) { // sums over the members of a slot, a run of mem
                int i = mem[p];
                prefixV[p + 1] = prefixV[p] + degree[i];
                for (int e = 0; e < k; e++) {
                    prefixW[(p + 1) * k + e] = prefixW[p * k + e] + z[i][e];
                }
            }
            double[] within = new double[c]; // within-set affinity, children before parents
            for (int v = c - 1; v >= 0; v--) {
                double m = hi[v] - lo[v];
                if (r.isLeaf(v)) {
                    within[v] = m * m;
                } else {
                    int a = r.left(v), b = r.right(v);
                    within[v] = within[a] + within[b] + 2 * f[v] * (hi[a] - lo[a]) * (hi[b] - lo[b]);
                }
            }
            // parents before children: the best gain per member on the path so far
            double[] carried = new double[c];
            double treeBest = 0;
            int[] proposal = null;
            for (int v = 0; v < c; v++) {
                int m = hi[v] - lo[v], a = -1;
                boolean pure = m > 0;
                for (int e = 0; e < k && pure; e++) {
                    if (count[v * k + e] > 0) {
                        pure = a < 0;
                        a = e;
                    }
                }
                if (pure && m < classSize[a]) {
                    double volC = 0, vC = prefixV[hi[v]] - prefixV[lo[v]];
                    for (int e = 0; e < k; e++) {
                        volC += prefixW[hi[v] * k + e] - prefixW[lo[v] * k + e];
                    }
                    double cutC = volC - within[v];
                    double wA = prefixW[hi[v] * k + a] - prefixW[lo[v] * k + a] - within[v];
                    double stay = cut[a] / vol[a], left = (cut[a] - cutC + 2 * wA) / (vol[a] - vC);
                    for (int b = 0; b < k; b++) {
                        if (b == a || classSize[b] == 0) {
                            continue;
                        }
                        double wB = prefixW[hi[v] * k + b] - prefixW[lo[v] * k + b];
                        double gain = stay + cut[b] / vol[b] - left - (cut[b] + cutC - 2 * wB) / (vol[b] + vC);
                        carried[v] = Math.max(carried[v], gain / m);
                        if (gain > treeBest) {
                            treeBest = gain;
                            proposal = new int[] { t, v, a, b };
                        }
                    }
                }
                if (!r.isLeaf(v)) {
                    carried[r.left(v)] = carried[v];
                    carried[r.right(v)] = carried[v];
                    continue;
                }
                for (int p = lo[v]; p < hi[v]; p++) {
                    best[mem[p]] = carried[v];
                }
                if (m > 1) { // the point alone, when its leaf holds more than it
                    for (int p = lo[v]; p < hi[v]; p++) {
                        int i = mem[p], own = label[i];
                        if (classSize[own] < 2) {
                            continue;
                        }
                        double d = 0;
                        for (int e = 0; e < k; e++) {
                            d += z[i][e];
                        }
                        double cutC = d - 1, wA = z[i][own] - 1;
                        double stay = cut[own] / vol[own], gone = (cut[own] - cutC + 2 * wA) / (vol[own] - degree[i]);
                        for (int b = 0; b < k; b++) {
                            if (b != own && classSize[b] > 0) {
                                best[i] = Math.max(best[i], stay + cut[b] / vol[b] - gone
                                        - (cut[b] + cutC - 2 * z[i][b]) / (vol[b] + degree[i]));
                            }
                        }
                    }
                }
            }
            for (int i = 0; i < n; i++) {
                out.cc[i] += best[i] / trees;
            }
            if (proposal != null) {
                proposals.add(proposal);
                blocks.add(Arrays.copyOfRange(mem, lo[proposal[1]], hi[proposal[1]]));
            }
        }
        // the proposals against the pooled affinity: one product for all of them
        out.proposing = proposals.size();
        if (out.proposing == 0) {
            return out;
        }
        int m = proposals.size();
        double[][] ind = new double[n][m], product = new double[n][m];
        for (int q = 0; q < m; q++) {
            for (int i : blocks.get(q)) {
                ind[i][q] = 1.0;
            }
        }
        kernel.product(ind, product, m);
        double[] assoc = new double[k];
        for (int i = 0; i < n; i++) {
            assoc[label[i]] += pooled[i][label[i]];
        }
        out.bestGain = Double.NEGATIVE_INFINITY;
        for (int q = 0; q < m; q++) {
            int a = proposals.get(q)[2], b = proposals.get(q)[3];
            double bC = 0, wA = 0, wB = 0, vC = 0;
            for (int i : blocks.get(q)) {
                bC += product[i][q];
                wA += pooled[i][a];
                wB += pooled[i][b];
                vC += degree[i];
            }
            // the change of sum_c assoc_c / vol_c, which is the fall of the normalized cut
            double gain = (assoc[a] - 2 * wA + bC) / (vol[a] - vC) + (assoc[b] + 2 * wB + bC) / (vol[b] + vC)
                    - assoc[a] / vol[a] - assoc[b] / vol[b];
            out.approved += (gain > 1e-12) ? 1 : 0;
            if (gain > out.bestGain) {
                out.bestGain = gain;
                out.block = blocks.get(q);
                out.from = a;
                out.to = b;
            }
        }
        return out;
    }
}
