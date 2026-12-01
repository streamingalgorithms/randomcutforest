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

import static org.streamingalgorithms.randomcutforest.examples.warmcuts.WarmCuts.*;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Random;

import org.streamingalgorithms.randomcutforest.RandomCutForest;
import org.streamingalgorithms.randomcutforest.interpolation.ReferenceSums;
import org.streamingalgorithms.randomcutforest.returntypes.Escape;
import org.streamingalgorithms.randomcutforest.store.PointStore;
import org.streamingalgorithms.randomcutforest.tree.NodeStore;
import org.streamingalgorithms.randomcutforest.tree.RandomCutTree;
import org.streamingalgorithms.randomcutforest.tree.SetVisitor;
import org.streamingalgorithms.randomcutforest.tree.TreeReferenceSums;

/**
 * Reference points routed through a set of trees. For each tree the induced
 * tree on the points is kept in pre-order (a parent before its children, so a
 * reverse sweep is the upward pass and a forward sweep the downward one); the
 * points below node v are members[lo[v] .. hi[v]); a leaf of the induced tree
 * is a leaf of the tree and holds every reference point that reaches it. phi[v]
 * is the affinity of points parted at v, one at a leaf, and range[v] the
 * side-length sum of the data box of v, zero at a leaf. slotNode maps a slot of
 * the tree to the induced node holding the reference points below it, or -1,
 * which lets any other point be routed against them.
 *
 * <p>
 * With per-point scales (useScales), each point brings its own kernel
 * exp(-range / 2h_x) and two points parted at v have the product, exp(-range(v)
 * (1/h_x + 1/h_y) / 2). W stays symmetric with a unit diagonal but may lose
 * positive semidefiniteness where neighbouring scales disagree; the descent
 * then works on W + shift D, which for a fixed number of clusters adds shift
 * times that number to the normalized association and moves no minimum.
 */
final class Snapshot {
    final int n;
    final float[][] point;
    final double h;
    final double rootRange; // median side-length sum of the drawn trees' root boxes
    final Tree[] tree;
    final int trees;
    final int[] size;
    final int[][] left, right, lo, hi, members;
    final double[][] phi, range;
    final int[][] slotOf; // slotOf[t][v]: the slot of tree t at induced node v
    final int[][] slotNode; // null for a restriction, which routes nothing else
    final SetVisitor.Reading[] routed; // per tree, the points routed through its reading
    private double[] up = new double[0], out = new double[0];
    // the forest the trees were read from and, per drawn tree, the tree itself: the
    // rows of new points are read by the forest's batch walk while the forest
    // stands
    // as it did; null when the snapshot was not routed from a forest
    RandomCutForest forest;
    RandomCutTree[] live;
    double[] rate; // per point 1 / (2 h_x), or null for the one scale h
    double shift; // the descent works on W + shift D
    private double[][] weight; // per tree, exp(-range(v) rate(x)) for the points below each internal v
    private int[][] offset; // where node v's weights start

    /**
     * A drawn tree, its node store, and the affinity of points parted at each slot:
     * exp(-R / h) by distance, or by isolation the probability that a random-cut
     * descent has cut the slot's region off before it arrives, 1 - prod (1 - gap(u)
     * / R(u)) over the slots u above; one at a leaf either way.
     */
    static final class Tree {
        final TreeArrays a;
        final double[] phi;

        /** The distance affinity, as ForestSemiSupervision builds its trees. */
        Tree(TreeArrays a, double h) {
            this(a, h, false);
        }

        /** Given affinities, one per slot. */
        Tree(TreeArrays a, double[] phi) {
            this.a = a;
            this.phi = phi;
        }

        Tree(TreeArrays a, double h, boolean isolation) {
            this.a = a;
            this.phi = new double[a.count];
            if (!isolation) {
                for (int s = 0; s < a.count; s++) {
                    phi[s] = Math.exp(-a.range[s] / h); // one at a leaf, whose range is zero
                }
                return;
            }
            double[] survival = new double[a.count];
            survival[0] = 1.0; // slots are in pre-order: a parent before its children
            for (int s = 0; s < a.count; s++) {
                if (a.l[s] < 0) {
                    phi[s] = 1.0;
                    continue;
                }
                phi[s] = 1.0 - survival[s];
                double q = (a.range[s] > 0) ? a.gap[s] / a.range[s] : 0.0;
                survival[a.l[s]] = survival[s] * (1.0 - q);
                survival[a.r[s]] = survival[s] * (1.0 - q);
            }
        }
    }

    Snapshot(Tree[] tree, float[][] point, double h, double rootRange, boolean routing) {
        this.tree = tree;
        this.point = point;
        this.h = h;
        this.rootRange = rootRange;
        this.n = point.length;
        this.trees = tree.length;
        size = new int[trees];
        left = new int[trees][];
        right = new int[trees][];
        lo = new int[trees][];
        hi = new int[trees][];
        members = new int[trees][];
        phi = new double[trees][];
        range = new double[trees][];
        slotOf = new int[trees][];
        slotNode = routing ? new int[trees][] : null;
        routed = new SetVisitor.Reading[trees];
        Induced work = new Induced(Math.max(1, 2 * n));
        for (int t = 0; t < trees; t++) {
            int[] list = new int[n];
            for (int u = 0; u < n; u++) {
                list[u] = u;
            }
            int[] slots = new int[tree[t].a.count];
            Arrays.fill(slots, -1);
            work.reset();
            routed[t] = induce(tree[t], point, list, n, work, slots);
            if (!routing) {
                slots = null;
            }
            size[t] = work.count;
            left[t] = Arrays.copyOf(work.l, work.count);
            right[t] = Arrays.copyOf(work.r, work.count);
            lo[t] = Arrays.copyOf(work.lo, work.count);
            hi[t] = Arrays.copyOf(work.hi, work.count);
            phi[t] = Arrays.copyOf(work.phi, work.count);
            range[t] = Arrays.copyOf(work.range, work.count);
            slotOf[t] = Arrays.copyOf(work.slot, work.count);
            members[t] = list;
            if (routing) {
                slotNode[t] = slots;
            }
        }
    }

    /**
     * `references` stored points, drawn in proportion to their copies, routed
     * through `cutTrees` trees drawn at random. h is hFraction times the median
     * root range of the drawn trees.
     */
    static Snapshot routed(RandomCutForest forest, int references, int cutTrees, Random random, double hFraction,
            boolean isolation) {
        return routed(forest, null, references, cutTrees, random, hFraction, isolation);
    }

    /**
     * As above with the reference points given, when given is not null: any points
     * route, stored or not, so a reference set can be kept from frame to frame.
     */
    static Snapshot routed(RandomCutForest forest, float[][] given, int references, int cutTrees, Random random,
            double hFraction, boolean isolation) {
        PointStore store = (PointStore) forest.getUpdateCoordinator().getStore();
        int[] counts = store.getRefCount();
        List<double[]> keyed = new ArrayList<>(); // {key, store index}: weighted sampling without replacement
        for (int i = 0; i < counts.length; i++) {
            if (counts[i] > 0) {
                keyed.add(new double[] { Math.log(random.nextDouble()) / counts[i], i });
            }
        }
        keyed.sort((a, b) -> Double.compare(b[0], a[0]));
        int n = Math.min(references, keyed.size());
        float[][] points = new float[n][];
        for (int u = 0; u < n; u++) {
            points[u] = store.getNumericVector((int) keyed.get(u)[1]);
        }
        if (given != null) {
            points = given;
        }
        List<RandomCutTree> all = TreeReferenceSums.trees(forest);
        List<Integer> order = new ArrayList<>();
        for (int t = 0; t < all.size(); t++) {
            order.add(t);
        }
        Collections.shuffle(order, random);
        List<TreeArrays> arrays = new ArrayList<>();
        List<RandomCutTree> picked = new ArrayList<>();
        for (int q = 0; q < Math.min(cutTrees, order.size()); q++) {
            RandomCutTree tree = all.get(order.get(q));
            TreeArrays a = TreeArrays.read(tree, store);
            if (a != null) {
                arrays.add(a);
                picked.add(tree);
            }
        }
        double[] roots = new double[arrays.size()];
        for (int t = 0; t < roots.length; t++) {
            roots[t] = arrays.get(t).range[0];
        }
        Arrays.sort(roots);
        double median = (roots.length == 0) ? 1.0 : roots[roots.length / 2];
        double h = hFraction * Math.max(median, 1e-12);
        Tree[] tree = new Tree[arrays.size()];
        for (int t = 0; t < tree.length; t++) {
            tree[t] = new Tree(arrays.get(t), h, isolation);
        }
        Snapshot snap = new Snapshot(tree, points, h, median, true);
        snap.forest = forest;
        snap.live = picked.toArray(new RandomCutTree[0]);
        return snap;
    }

    /**
     * The same trees induced on a subset of the points, numbered in subset order;
     * the points keep their scales.
     */
    Snapshot restrict(int[] subset) {
        float[][] p = new float[subset.length][];
        for (int i = 0; i < subset.length; i++) {
            p[i] = point[subset[i]];
        }
        Snapshot sub = new Snapshot(tree, p, h, rootRange, false);
        sub.forest = forest;
        sub.live = live;
        if (rate != null) {
            double[] r = new double[subset.length];
            for (int i = 0; i < subset.length; i++) {
                r[i] = rate[subset[i]];
            }
            sub.useScales(r);
        }
        return sub;
    }

    /** Per-point scales from here on: rate[x] = 1 / (2 h_x). */
    void useScales(double[] rate) {
        this.rate = rate;
        this.weight = null;
    }

    /**
     * exp(-range(v) rate(x)) for every internal node v and point x below it, per
     * tree.
     */
    private void ensureWeights() {
        if (weight != null) {
            return;
        }
        weight = new double[trees][];
        offset = new int[trees][];
        for (int t = 0; t < trees; t++) {
            int c = size[t], total = 0;
            int[] off = new int[c];
            for (int v = 0; v < c; v++) {
                off[v] = total;
                if (left[t][v] >= 0) {
                    total += hi[t][v] - lo[t][v];
                }
            }
            double[] w = new double[total];
            for (int v = 0; v < c; v++) {
                if (left[t][v] >= 0) {
                    double r = range[t][v];
                    for (int p = lo[t][v]; p < hi[t][v]; p++) {
                        w[off[v] + p - lo[t][v]] = Math.exp(-r * rate[members[t][p]]);
                    }
                }
            }
            weight[t] = w;
            offset[t] = off;
        }
    }

    /** Pre-order arrays of an induced tree, filled as it is built. */
    private static final class Induced {
        int count;
        final int[] l, r, lo, hi, slot;
        final double[] phi, range;

        Induced(int capacity) {
            l = new int[capacity];
            r = new int[capacity];
            lo = new int[capacity];
            hi = new int[capacity];
            slot = new int[capacity];
            phi = new double[capacity];
            range = new double[capacity];
        }

        void reset() {
            count = 0;
        }

        int node(int from, int to, double f, double size, int s) {
            l[count] = -1;
            r[count] = -1;
            lo[count] = from;
            hi[count] = to;
            slot[count] = s;
            phi[count] = f;
            range[count] = size;
            return count++;
        }
    }

    /**
     * Routes list[0, n) through the tree's reading, stably, and builds the induced
     * tree from where the points part: a slot all of whose points go one way is
     * passed through (it is recorded, for routing other points, against the node
     * built below); where they part, a node; at a leaf of the tree, a leaf holding
     * all of them. Nodes are numbered in pre-order. Returns the routing.
     */
    private static SetVisitor.Reading induce(Tree t, float[][] point, int[] list, int n, Induced out, int[] slots) {
        TreeArrays a = t.a;
        SetVisitor.Reading routing = a.reading.share().route(list, n, new SetVisitor() {
            @Override
            public int width() {
                return 0;
            }

            @Override
            public boolean goesLeft(int object, int dimension, float cut) {
                return point[object][dimension] <= cut;
            }

            @Override
            public void accept(Node node, double[] values, int offset) {
            }
        });
        if (n == 0) {
            return routing;
        }
        // nodes in pre-order where the points part or reach a leaf
        for (int s = 0; s < a.count; s++) {
            int from = routing.start(s), to = routing.end(s);
            if (from == to) {
                continue;
            }
            if (a.l[s] < 0) {
                slots[s] = out.node(from, to, 1.0, 0.0, s);
            } else if (routing.end(a.l[s]) > from && routing.start(a.r[s]) < to) {
                slots[s] = out.node(from, to, t.phi[s], a.range[s], s);
            }
        }
        // a slot passed through answers for the node below it; children last to first
        for (int s = a.count - 1; s >= 0; s--) {
            if (routing.start(s) == routing.end(s) || a.l[s] < 0) {
                continue;
            }
            int l = slots[a.l[s]], r = slots[a.r[s]];
            if (slots[s] < 0) {
                slots[s] = (l >= 0) ? l : r;
            } else {
                out.l[slots[s]] = l;
                out.r[slots[s]] = r;
            }
        }
        return routing;
    }

    /**
     * y = W x for a block of m columns, W the average over the trees of their
     * affinities, the diagonal one. Per tree: the sums of x below each node,
     * upward; then Out_c = Out_v + phi(v) Up_sibling downward; a point at a leaf
     * receives Up_leaf + Out_leaf, its own leaf at affinity one.
     */
    void multiply(double[][] x, double[][] y, int m) {
        for (double[] row : y) {
            Arrays.fill(row, 0, m, 0.0);
        }
        if (rate != null) {
            multiplyScaled(x, y, m);
            return;
        }
        int largest = 0;
        for (int t = 0; t < trees; t++) {
            largest = Math.max(largest, size[t]);
        }
        if (up.length < largest * m) {
            up = new double[largest * m];
            out = new double[largest * m];
        }
        for (int t = 0; t < trees; t++) {
            int c = size[t];
            int[] l = left[t], r = right[t], from = lo[t], to = hi[t], mem = members[t];
            double[] f = phi[t];
            for (int v = c - 1; v >= 0; v--) {
                int base = v * m;
                if (l[v] < 0) {
                    Arrays.fill(up, base, base + m, 0.0);
                    for (int p = from[v]; p < to[v]; p++) {
                        double[] xs = x[mem[p]];
                        for (int k = 0; k < m; k++) {
                            up[base + k] += xs[k];
                        }
                    }
                } else {
                    int lb = l[v] * m, rb = r[v] * m;
                    for (int k = 0; k < m; k++) {
                        up[base + k] = up[lb + k] + up[rb + k];
                    }
                }
            }
            Arrays.fill(out, 0, m, 0.0);
            for (int v = 0; v < c; v++) {
                int base = v * m;
                if (l[v] >= 0) {
                    int lb = l[v] * m, rb = r[v] * m;
                    double fv = f[v];
                    for (int k = 0; k < m; k++) {
                        out[lb + k] = out[base + k] + fv * up[rb + k];
                        out[rb + k] = out[base + k] + fv * up[lb + k];
                    }
                } else {
                    for (int p = from[v]; p < to[v]; p++) {
                        double[] ys = y[mem[p]];
                        for (int k = 0; k < m; k++) {
                            ys[k] += up[base + k] + out[base + k];
                        }
                    }
                }
            }
        }
        double inv = 1.0 / Math.max(1, trees);
        for (double[] row : y) {
            for (int k = 0; k < m; k++) {
                row[k] *= inv;
            }
        }
    }

    /**
     * y = W x with per-point scales. At an internal node v the points below its two
     * children part, each pair at exp(-range(v) rate(x)) exp(-range(v) rate(y)):
     * per side, the weighted sum of x, handed to the other side weighted again. A
     * point meets the points of its own leaf, itself included, at affinity one.
     * Each node costs the points below it, so a product costs the points times the
     * depth, per tree.
     */
    private void multiplyScaled(double[][] x, double[][] y, int m) {
        ensureWeights();
        double[] sideA = new double[m], sideB = new double[m];
        for (int t = 0; t < trees; t++) {
            int c = size[t];
            int[] l = left[t], r = right[t], from = lo[t], to = hi[t], mem = members[t], off = offset[t];
            double[] w = weight[t];
            for (int v = 0; v < c; v++) {
                if (l[v] < 0) {
                    Arrays.fill(sideA, 0, m, 0.0);
                    for (int p = from[v]; p < to[v]; p++) {
                        double[] xs = x[mem[p]];
                        for (int k = 0; k < m; k++) {
                            sideA[k] += xs[k];
                        }
                    }
                    for (int p = from[v]; p < to[v]; p++) {
                        double[] ys = y[mem[p]];
                        for (int k = 0; k < m; k++) {
                            ys[k] += sideA[k];
                        }
                    }
                    continue;
                }
                int split = from[r[v]], base = off[v] - from[v];
                Arrays.fill(sideA, 0, m, 0.0);
                Arrays.fill(sideB, 0, m, 0.0);
                for (int p = from[v]; p < to[v]; p++) {
                    double[] side = (p < split) ? sideA : sideB, xs = x[mem[p]];
                    double e = w[base + p];
                    for (int k = 0; k < m; k++) {
                        side[k] += e * xs[k];
                    }
                }
                for (int p = from[v]; p < to[v]; p++) {
                    double[] other = (p < split) ? sideB : sideA, ys = y[mem[p]];
                    double e = w[base + p];
                    for (int k = 0; k < m; k++) {
                        ys[k] += e * other[k];
                    }
                }
            }
        }
        double inv = 1.0 / Math.max(1, trees);
        for (double[] row : y) {
            for (int k = 0; k < m; k++) {
                row[k] *= inv;
            }
        }
    }

    /** Degrees: the row sums of W, the volumes of the cut. */
    double[] degrees() {
        double[][] ones = new double[n][1];
        for (double[] row : ones) {
            row[0] = 1.0;
        }
        double[][] y = new double[n][1];
        multiply(ones, y, 1);
        double[] d = new double[n];
        for (int i = 0; i < n; i++) {
            d[i] = y[i][0];
        }
        return d;
    }

    /** W times the indicators of the k clusters of label. */
    double[][] clusterAffinity(int[] label, int k) {
        double[][] ind = new double[n][k];
        for (int i = 0; i < n; i++) {
            ind[i][label[i]] = 1.0;
        }
        double[][] z = new double[n][k];
        multiply(ind, z, k);
        return z;
    }

    /** What {@link #collusive} reads of a partition. */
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
     * the point alone included, or zero: staying put. All of it is two passes of a
     * tree, O(k) a vertex. Each tree's best set (largest gain, not per member) is
     * then a proposal, tested against the pooled affinity with one more product:
     * the forest average of the trees' readings of one move is its pooled gain, but
     * each tree proposes its own. Null for one cluster or per-point scales.
     */
    Collusive collusive(int[] label, int k, double[] degree) {
        if (k <= 1 || rate != null || n == 0) {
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
        double[][] pooled = clusterAffinity(label, k); // W(i, A_c)
        double[][] z = new double[n][k];
        double[] cut = new double[k], prefixW = new double[(n + 1) * k], prefixV = new double[n + 1];
        double[] best = new double[n];
        List<int[]> proposals = new ArrayList<>(); // {tree, vertex, from, to}
        for (int t = 0; t < trees; t++) {
            int c = size[t];
            int[] l = left[t], r = right[t], from = lo[t], to = hi[t], mem = members[t];
            double[] f = phi[t];
            // the tree's class products, by the two passes of multiply
            double[] count = new double[c * k], acc = new double[c * k];
            for (int v = c - 1; v >= 0; v--) {
                if (l[v] < 0) {
                    for (int p = from[v]; p < to[v]; p++) {
                        count[v * k + label[mem[p]]]++;
                    }
                } else {
                    for (int e = 0; e < k; e++) {
                        count[v * k + e] = count[l[v] * k + e] + count[r[v] * k + e];
                    }
                }
            }
            Arrays.fill(cut, 0.0);
            for (int v = 0; v < c; v++) {
                if (l[v] >= 0) {
                    for (int e = 0; e < k; e++) {
                        acc[l[v] * k + e] = acc[v * k + e] + f[v] * count[r[v] * k + e];
                        acc[r[v] * k + e] = acc[v * k + e] + f[v] * count[l[v] * k + e];
                    }
                    continue;
                }
                for (int p = from[v]; p < to[v]; p++) {
                    int i = mem[p];
                    double d = 0;
                    for (int e = 0; e < k; e++) {
                        z[i][e] = acc[v * k + e] + count[v * k + e];
                        d += z[i][e];
                    }
                    cut[label[i]] += d - z[i][label[i]];
                }
            }
            // sums over the members of a vertex, which are a run of mem
            for (int p = 0; p < n; p++) {
                int i = mem[p];
                prefixV[p + 1] = prefixV[p] + degree[i];
                for (int e = 0; e < k; e++) {
                    prefixW[(p + 1) * k + e] = prefixW[p * k + e] + z[i][e];
                }
            }
            // within-set affinity, children before parents
            double[] within = new double[c];
            for (int v = c - 1; v >= 0; v--) {
                double m = to[v] - from[v];
                if (l[v] < 0) {
                    within[v] = m * m;
                } else {
                    double ma = to[l[v]] - from[l[v]], mb = to[r[v]] - from[r[v]];
                    within[v] = within[l[v]] + within[r[v]] + 2 * f[v] * ma * mb;
                }
            }
            // parents before children: the best gain per member on the path so far
            double[] carried = new double[c];
            double treeBest = 0;
            int[] proposal = null;
            for (int v = 0; v < c; v++) {
                int a = -1;
                boolean pure = true;
                for (int e = 0; e < k && pure; e++) {
                    if (count[v * k + e] > 0) {
                        pure = a < 0;
                        a = e;
                    }
                }
                int m = to[v] - from[v];
                if (pure && m < classSize[a]) {
                    double volC = 0, vC = prefixV[to[v]] - prefixV[from[v]];
                    for (int e = 0; e < k; e++) {
                        volC += prefixW[to[v] * k + e] - prefixW[from[v] * k + e];
                    }
                    double cutC = volC - within[v];
                    double wA = prefixW[to[v] * k + a] - prefixW[from[v] * k + a] - within[v];
                    double stay = cut[a] / vol[a], left = (cut[a] - cutC + 2 * wA) / (vol[a] - vC);
                    for (int b = 0; b < k; b++) {
                        if (b == a || classSize[b] == 0) {
                            continue;
                        }
                        double wB = prefixW[to[v] * k + b] - prefixW[from[v] * k + b];
                        double gain = stay + cut[b] / vol[b] - left - (cut[b] + cutC - 2 * wB) / (vol[b] + vC);
                        carried[v] = Math.max(carried[v], gain / m);
                        if (gain > treeBest) {
                            treeBest = gain;
                            proposal = new int[] { t, v, a, b };
                        }
                    }
                }
                if (l[v] >= 0) {
                    carried[l[v]] = carried[v];
                    carried[r[v]] = carried[v];
                    continue;
                }
                for (int p = from[v]; p < to[v]; p++) {
                    best[mem[p]] = carried[v];
                }
                if (m > 1) { // the point alone, when its leaf holds more than it
                    for (int p = from[v]; p < to[v]; p++) {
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
            int[] pr = proposals.get(q);
            for (int p = lo[pr[0]][pr[1]]; p < hi[pr[0]][pr[1]]; p++) {
                ind[members[pr[0]][p]][q] = 1.0;
            }
        }
        multiply(ind, product, m);
        double[] assoc = new double[k];
        for (int i = 0; i < n; i++) {
            assoc[label[i]] += pooled[i][label[i]];
        }
        out.bestGain = Double.NEGATIVE_INFINITY;
        for (int q = 0; q < m; q++) {
            int[] pr = proposals.get(q);
            int a = pr[2], b = pr[3];
            double bC = 0, wA = 0, wB = 0, vC = 0;
            for (int p = lo[pr[0]][pr[1]]; p < hi[pr[0]][pr[1]]; p++) {
                int i = members[pr[0]][p];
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
                out.block = Arrays.copyOfRange(members[pr[0]], lo[pr[0]][pr[1]], hi[pr[0]][pr[1]]);
                out.from = a;
                out.to = b;
            }
        }
        return out;
    }

    /**
     * The exact k-way normalized cut of label under W: the sum over clusters of cut
     * / volume, with volume(A) the sum of the degrees in A and cut(A) its volume
     * less the affinity within it. Empty clusters count nothing.
     */
    double ncut(int[] label, int k, double[] degree) {
        if (k <= 1) {
            return 0.0;
        }
        double[][] z = clusterAffinity(label, k);
        double[] vol = new double[k], assoc = new double[k];
        for (int i = 0; i < n; i++) {
            vol[label[i]] += degree[i];
            assoc[label[i]] += z[i][label[i]];
        }
        double total = 0;
        for (int c = 0; c < k; c++) {
            if (vol[c] > 0) {
                total += (vol[c] - assoc[c]) / vol[c];
            }
        }
        return total;
    }

    /**
     * Descent on the k-way normalized cut: weighted k-means with weights the
     * degrees in the feature space of W + shift D. The squared distance of point i
     * from cluster c is, up to a term of i alone, assoc(c)/vol(c)^2 - 2 W(i,c)/(d_i
     * vol(c)), less shift/vol(c) for i's own cluster and plus it for the others;
     * every point moves at once to a strictly closer cluster, except a cluster's
     * last point. While W + shift D is positive semidefinite a sweep cannot raise
     * the normalized cut. With per-point scales the shift is an estimate, so a
     * sweep that raised the cut is undone and the shift doubled. Returns the sweeps
     * that moved a point.
     */
    int descend(int[] label, int k, double[] degree, int maxSweeps) {
        if (k <= 1) {
            return 0;
        }
        double[] vol = new double[k], assoc = new double[k];
        int[] count = new int[k];
        int[] saved = label.clone();
        double sigma = shift, last = Double.POSITIVE_INFINITY;
        int sweeps = 0, undone = 0;
        while (sweeps < maxSweeps) {
            double[][] z = clusterAffinity(label, k);
            Arrays.fill(vol, 0.0);
            Arrays.fill(assoc, 0.0);
            Arrays.fill(count, 0);
            for (int i = 0; i < n; i++) {
                vol[label[i]] += degree[i];
                assoc[label[i]] += z[i][label[i]];
                count[label[i]]++;
            }
            if (rate != null) {
                double cut = 0;
                for (int c = 0; c < k; c++) {
                    cut += (vol[c] > 0) ? (vol[c] - assoc[c]) / vol[c] : 0.0;
                }
                if (cut > last + 1e-12 * Math.abs(last) && undone < 30) {
                    System.arraycopy(saved, 0, label, 0, n);
                    sigma = Math.max(2 * sigma, 1e-3);
                    undone++;
                    sweeps--; // the undone sweep moved nothing in the end
                    continue;
                }
                last = cut;
                System.arraycopy(label, 0, saved, 0, n);
            }
            int moves = 0;
            int[] next = label.clone();
            for (int i = 0; i < n; i++) {
                int c0 = label[i];
                double here = assoc[c0] / (vol[c0] * vol[c0]) - 2 * z[i][c0] / (degree[i] * vol[c0]) - sigma / vol[c0];
                double best = here;
                int to = c0;
                for (int c = 0; c < k; c++) {
                    if (c == c0 || vol[c] <= 0) {
                        continue;
                    }
                    double there = assoc[c] / (vol[c] * vol[c]) - 2 * z[i][c] / (degree[i] * vol[c]) + sigma / vol[c];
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
        if (rate != null && last < Double.POSITIVE_INFINITY) {
            // the last sweep's labels were not checked: keep them only if the cut did not
            // rise
            double[][] z = clusterAffinity(label, k);
            Arrays.fill(vol, 0.0);
            Arrays.fill(assoc, 0.0);
            for (int i = 0; i < n; i++) {
                vol[label[i]] += degree[i];
                assoc[label[i]] += z[i][label[i]];
            }
            double cut = 0;
            for (int c = 0; c < k; c++) {
                cut += (vol[c] > 0) ? (vol[c] - assoc[c]) / vol[c] : 0.0;
            }
            if (cut > last + 1e-12 * Math.abs(last)) {
                System.arraycopy(saved, 0, label, 0, n);
            }
        }
        return Math.max(0, sweeps);
    }

    /**
     * Points routed through the same trees, outside the reference set, each
     * assigned to the cluster the descent would move it to. In every tree a point
     * parts from the reference points below the other child of each node it passes,
     * at that node's affinity, and has affinity one with those at its leaf. The
     * points are routed together, as the reference points were: the affinity
     * accumulated on the way down is carried by the subset of points still on that
     * path, and each point receives it once, where the path leaves the reference
     * points.
     */
    int[] assign(float[][] q, double[] qRate, int[] label, int k, double[] degree) {
        int[] out = new int[q.length];
        if (k <= 1) {
            return out;
        }
        double[][] z = clusterAffinity(label, k);
        double[] vol = new double[k], assoc = new double[k];
        for (int i = 0; i < n; i++) {
            vol[label[i]] += degree[i];
            assoc[label[i]] += z[i][label[i]];
        }
        double[] aff = clusterAffinityOf(q, qRate, label, k);
        double extra = (rate == null) ? 0.0 : shift; // as in the descent
        for (int x = 0; x < q.length; x++) {
            double dq = 1.0; // its own affinity, as for a reference point
            for (int e = 0; e < k; e++) {
                dq += aff[x * k + e];
            }
            double best = Double.MAX_VALUE;
            for (int e = 0; e < k; e++) {
                if (vol[e] <= 0) {
                    continue;
                }
                double cost = assoc[e] / (vol[e] * vol[e]) - 2 * aff[x * k + e] / (dq * vol[e]) + extra / vol[e];
                if (cost < best) {
                    best = cost;
                    out[x] = e;
                }
            }
        }
        return out;
    }

    /**
     * How the relaxed cut responds to each coordinate's scale. Write the affinity
     * of a pair parted at v as exp(-sum_j theta_j R_j(v) / h), theta = 1, with
     * R_j(v) the side of v's data box on axis j. For an eigenpair (mu, u) of the
     * pencil (W, D) with u'Du = 1, d mu / d theta_j = -u' V_j u + mu sum_i u_i^2
     * (V_j 1)_i, where V_j has R_j(v) / h exp(-R(v) / h) for the pairs parted at v,
     * averaged over the trees, and zero for a point and the points of its own leaf.
     * Summed over the slow modes of the spectral start (or, when no gap counts,
     * over those before the largest ratio of relaxed cuts), this is the
     * coordinate's importance: positive when sharpening the coordinate lowers the
     * relaxed cut, near zero for a coordinate whose share of the path is the same
     * for every pair. Row 0 holds the importances, row 1 each coordinate's share of
     * the affinity-weighted range, sum_ij (V_j)_ij. One two-pass product per
     * coordinate. The distance affinity only: null with per-point scales.
     */
    double[][] coordinateResponse(Cuts cuts) {
        int e = Math.max(cuts.dim, cuts.candidate);
        if (rate != null || cuts.basis == null || e <= 1 || trees == 0) {
            return null;
        }
        int dim = tree[0].a.dim;
        int m = e; // modes 1 .. e - 1, then a column of ones
        double[][] x = new double[n][m];
        for (int i = 0; i < n; i++) {
            double sd = Math.sqrt(cuts.degree[i]);
            for (int c = 1; c < e; c++) {
                x[i][c - 1] = cuts.basis[i][c] / sd;
            }
            x[i][m - 1] = 1.0;
        }
        double[][] y = new double[n][m];
        double[][] weight = new double[trees][];
        double[][] response = new double[2][dim];
        for (int j = 0; j < dim; j++) {
            for (int t = 0; t < trees; t++) {
                int c = size[t];
                double[] w = new double[c];
                TreeArrays a = tree[t].a;
                for (int v = 0; v < c; v++) {
                    if (left[t][v] >= 0) {
                        w[v] = phi[t][v] * a.side[slotOf[t][v] * a.dim + j] / h;
                    }
                }
                weight[t] = w;
            }
            multiplyOff(weight, x, y, m);
            double share = 0;
            for (int i = 0; i < n; i++) {
                share += y[i][m - 1];
            }
            double importance = 0;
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
     * y = V x for a block of m columns, V the average over the trees of
     * weight[t][v] for the pairs parted at node v, and zero for a point and the
     * points of its own leaf: the passes of multiply without the leaf term.
     */
    void multiplyOff(double[][] weight, double[][] x, double[][] y, int m) {
        for (double[] row : y) {
            Arrays.fill(row, 0, m, 0.0);
        }
        int largest = 0;
        for (int t = 0; t < trees; t++) {
            largest = Math.max(largest, size[t]);
        }
        double[] upOff = new double[largest * m], outOff = new double[largest * m];
        for (int t = 0; t < trees; t++) {
            int c = size[t];
            int[] l = left[t], r = right[t], from = lo[t], to = hi[t], mem = members[t];
            double[] f = weight[t];
            for (int v = c - 1; v >= 0; v--) {
                int base = v * m;
                if (l[v] < 0) {
                    Arrays.fill(upOff, base, base + m, 0.0);
                    for (int p = from[v]; p < to[v]; p++) {
                        double[] xs = x[mem[p]];
                        for (int k = 0; k < m; k++) {
                            upOff[base + k] += xs[k];
                        }
                    }
                } else {
                    int lb = l[v] * m, rb = r[v] * m;
                    for (int k = 0; k < m; k++) {
                        upOff[base + k] = upOff[lb + k] + upOff[rb + k];
                    }
                }
            }
            Arrays.fill(outOff, 0, m, 0.0);
            for (int v = 0; v < c; v++) {
                int base = v * m;
                if (l[v] >= 0) {
                    int lb = l[v] * m, rb = r[v] * m;
                    double fv = f[v];
                    for (int k = 0; k < m; k++) {
                        outOff[lb + k] = outOff[base + k] + fv * upOff[rb + k];
                        outOff[rb + k] = outOff[base + k] + fv * upOff[lb + k];
                    }
                } else {
                    for (int p = from[v]; p < to[v]; p++) {
                        double[] ys = y[mem[p]];
                        for (int k = 0; k < m; k++) {
                            ys[k] += outOff[base + k];
                        }
                    }
                }
            }
        }
        double inv = 1.0 / Math.max(1, trees);
        for (double[] row : y) {
            for (int k = 0; k < m; k++) {
                row[k] *= inv;
            }
        }
    }

    /**
     * The same trees and reference points with each coordinate's side weighted: a
     * pair parted at slot s has affinity exp(-sum_j theta_j R_j(s) / h'), with h'
     * hFraction times the median weighted root range. No tree is rebuilt.
     */
    Snapshot reweighted(double[] theta, double hFraction) {
        double[] roots = new double[trees];
        for (int t = 0; t < trees; t++) {
            TreeArrays a = tree[t].a;
            double sum = 0;
            for (int j = 0; j < a.dim; j++) {
                sum += theta[j] * a.side[j];
            }
            roots[t] = sum;
        }
        double[] sorted = roots.clone();
        Arrays.sort(sorted);
        double median = (sorted.length == 0) ? 1.0 : sorted[sorted.length / 2];
        double hw = hFraction * Math.max(median, 1e-12);
        Tree[] weighted = new Tree[trees];
        for (int t = 0; t < trees; t++) {
            TreeArrays a = tree[t].a;
            double[] f = new double[a.count];
            for (int sl = 0; sl < a.count; sl++) {
                double sum = 0;
                for (int j = 0; j < a.dim; j++) {
                    sum += theta[j] * a.side[sl * a.dim + j];
                }
                f[sl] = Math.exp(-sum / hw); // one at a leaf
            }
            weighted[t] = new Tree(a, f);
        }
        Snapshot out = new Snapshot(weighted, point, hw, median, true);
        out.forest = forest;
        out.live = live;
        return out;
    }

    /**
     * The Nystrom extension of the spectral start (Fowlkes, Belongie, Chung and
     * Malik 2004), on the forest affinity: an eigenvector of D^-1/2 W D^-1/2 with
     * eigenvalue mu extends to a routed point x as phi(x) = (1 / mu) sum_j W(x, j)
     * phi(j) / sqrt(d_x d_j). The routed product gives the sums, one path per tree,
     * as for the clusters in assign. The factor 1 / sqrt(d_x) is common to a row
     * and cancels when the row is normalized, as the start normalized the reference
     * rows; each point then takes the cluster of the start whose degree-weighted
     * centre of normalized rows is nearest. A reference point routed so reproduces
     * its own row. The distance affinity only: with per-point scales every point is
     * left in cluster 0.
     */
    int[] nystromAssign(float[][] q, Cuts cuts) {
        int[] out = new int[q.length];
        int dim = cuts.dim, k = cuts.startK;
        if (k <= 1 || dim <= 1 || rate != null || cuts.basis == null) {
            return out;
        }
        double[][] center = new double[k][dim];
        double[] weight = new double[k];
        double[] row = new double[dim];
        for (int i = 0; i < n; i++) {
            double norm = 0;
            for (int c = 0; c < dim; c++) {
                norm += cuts.basis[i][c] * cuts.basis[i][c];
            }
            norm = Math.sqrt(Math.max(norm, 1e-300));
            int e = cuts.startLabel[i];
            for (int c = 0; c < dim; c++) {
                center[e][c] += cuts.degree[i] * cuts.basis[i][c] / norm;
            }
            weight[e] += cuts.degree[i];
        }
        for (int e = 0; e < k; e++) {
            for (int c = 0; c < dim; c++) {
                center[e][c] /= Math.max(weight[e], 1e-300);
            }
        }
        double[][] w = new double[n][dim];
        for (int j = 0; j < n; j++) {
            double sd = Math.sqrt(cuts.degree[j]);
            for (int c = 0; c < dim; c++) {
                double mu = cuts.mu[c];
                w[j][c] = (Math.abs(mu) > 1e-12) ? cuts.basis[j][c] / (sd * mu) : 0.0;
            }
        }
        double[] ext = routedProduct(q, w, dim);
        for (int x = 0; x < q.length; x++) {
            double norm = 0;
            for (int c = 0; c < dim; c++) {
                row[c] = ext[x * dim + c];
                norm += row[c] * row[c];
            }
            norm = Math.sqrt(Math.max(norm, 1e-300));
            double best = Double.MAX_VALUE;
            for (int e = 0; e < k; e++) {
                double d2 = 0;
                for (int c = 0; c < dim; c++) {
                    double t = row[c] / norm - center[e][c];
                    d2 += t * t;
                }
                if (d2 < best) {
                    best = d2;
                    out[x] = e;
                }
            }
        }
        return out;
    }

    /**
     * The share of each routed point's feature that the spectral start's subspace
     * leaves unexplained, in the feature space of the degree-normalized forest
     * kernel W(x, y) / sqrt(d_x d_y). The start's vectors u_c are orthonormal and
     * Rayleigh-Ritz makes u_c' A u_e = mu_c delta_ce for A = D^-1/2 W D^-1/2, so
     * the features f_c = sum_j u_c(j) Phi(j) / sqrt(d_j mu_c) are orthonormal. A
     * point x has the feature Phi(x) / sqrt(d_x), of squared norm 1 / d_x, and its
     * coefficient on f_c is sqrt(mu_c / d_x) e_c(x), with e_c(x) = sum_j W(x, j)
     * u_c(j) / (sqrt(d_j) mu_c) the extension nystromAssign routes. The unexplained
     * share is therefore 1 - sum_c mu_c e_c(x)^2, in [0, 1] since insertedProduct
     * extends the kernel positive semidefinitely, and d_x cancels: the
     * reconstruction error of kernel principal components, here on the start's dim
     * vectors. The point's affinities are an insertion's (insertedProduct), not
     * routing's, so a point beyond the boxes on its path is not read as the leaf it
     * reaches. Null with per-point scales or no start.
     */
    /**
     * The sums a walk of the forest reads for the rows of new points against the
     * columns w: with insertion the rows of insertedProduct, which need the boxes
     * of the path and so the walk; without, those of routedProduct, which the
     * snapshot routes faster itself. Null when the snapshot has no forest to walk.
     */
    ReferenceSums sums(double[][] w, int m, boolean insertion) {
        if (forest == null || live == null || rate != null || n == 0) {
            return null;
        }
        return sums(w, m, insertion, false);
    }

    /**
     * The sums of the columns w over the snapshot's own trees; with scaled, the
     * per-point scales too, for routed rows. The trees are shared among the
     * threads.
     */
    private ReferenceSums sums(double[][] w, int m, boolean insertion, boolean scaled) {
        double[][] slotPhi = new double[trees][], sum = new double[trees][];
        double[][] slotRange = scaled ? new double[trees][] : null, scaledSum = scaled ? new double[trees][] : null;
        forTrees(t -> {
            slotPhi[t] = tree[t].phi;
            sum[t] = subtreeSums(t, w, m);
            if (scaled) {
                slotRange[t] = tree[t].a.range;
                scaledSum[t] = scaledSums(t, w, m);
            }
        });
        SetVisitor.Reading[] readings = new SetVisitor.Reading[trees];
        for (int t = 0; t < trees; t++) {
            readings[t] = tree[t].a.reading;
        }
        ReferenceSums out = new ReferenceSums(m, h, insertion, (live != null) ? live : new RandomCutTree[trees],
                readings, slotNode, slotPhi, sum);
        return scaled ? out.withRates(slotRange, scaledSum) : out;
    }

    /**
     * Per slot of tree t below the root, each of w's m columns summed over the
     * reference points below the slot, each at exp(-range(parent) rate(y)): an up
     * pass over the references' routing, each slot over its own points.
     */
    private double[] scaledSums(int t, double[][] w, int m) {
        double[] out = new double[tree[t].a.count * m];
        routed[t].up(new SetVisitor() {
            @Override
            public int width() {
                return 0;
            }

            @Override
            public boolean goesLeft(int object, int dimension, float cut) {
                throw new IllegalStateException("nothing is routed");
            }

            @Override
            public void accept(Node node, double[] values, int offset) {
                double r = node.parentRange();
                if (Double.isNaN(r) || node.end() == node.start()) {
                    return;
                }
                int[] objects = node.objects();
                int base = node.index() * m;
                for (int p = node.start(); p < node.end(); p++) {
                    int y = objects[p];
                    double f = Math.exp(-r * rate[y]);
                    double[] wy = w[y];
                    for (int e = 0; e < m; e++) {
                        out[base + e] += wy[e] * f;
                    }
                }
            }
        });
        return out;
    }

    /**
     * The rows of q against w, by the forest's batch walk; null if it cannot serve.
     */
    private double[] batchProduct(float[][] q, double[][] w, int m, boolean insertion) {
        ReferenceSums sums = BATCH_ROWS ? sums(w, m, insertion) : null;
        if (sums == null || q.length == 0) {
            return null;
        }
        List<Escape> read = forest.getEscape(q, sums);
        double[] out = new double[q.length * m];
        for (int x = 0; x < q.length; x++) {
            Escape e = read.get(x);
            if (e.hasRow()) {
                for (int c = 0; c < m; c++) {
                    out[x * m + c] = e.getRow(c);
                }
            }
        }
        return out;
    }

    /**
     * Per induced node of tree t, each of w's m columns summed over the points
     * below.
     */
    private double[] subtreeSums(int t, double[][] w, int m) {
        int c = size[t];
        double[] count = new double[c * m];
        for (int v = c - 1; v >= 0; v--) {
            if (left[t][v] < 0) {
                for (int p = lo[t][v]; p < hi[t][v]; p++) {
                    double[] wj = w[members[t][p]];
                    for (int e = 0; e < m; e++) {
                        count[v * m + e] += wj[e];
                    }
                }
            } else {
                int a = left[t][v] * m, b = right[t][v] * m;
                for (int e = 0; e < m; e++) {
                    count[v * m + e] = count[a + e] + count[b + e];
                }
            }
        }
        return count;
    }

    double[] spectralResidual(float[][] q, Cuts cuts) {
        int dim = cuts.dim;
        if (rate != null || cuts.basis == null || dim < 1) {
            return null;
        }
        double[][] w = new double[n][dim];
        for (int j = 0; j < n; j++) {
            double sd = Math.sqrt(cuts.degree[j]);
            for (int c = 0; c < dim; c++) {
                double mu = cuts.mu[c];
                w[j][c] = (Math.abs(mu) > 1e-12) ? cuts.basis[j][c] / (sd * mu) : 0.0;
            }
        }
        double[] e = insertedProduct(q, w, dim);
        double[] out = new double[q.length];
        for (int x = 0; x < q.length; x++) {
            double explained = 0;
            for (int c = 0; c < dim; c++) {
                double v = e[x * dim + c];
                explained += cuts.mu[c] * v * v;
            }
            out[x] = 1.0 - explained;
        }
        return out;
    }

    /**
     * The Kriging variance of each point given the reference points, under the
     * forest affinity: 1 - k' (W + nugget I)^-1 k, with k the point's affinity as
     * an insertion gives it (insertedProduct). It is the squared distance, in the
     * kernel's feature space, from the point's feature (of norm one) to the span of
     * the reference points' features, the nugget keeping the solve stable where
     * reference points share their leaves. In [0, 1]: near zero for a point routed
     * where the reference points lie and inside the boxes on its path, and one for
     * a point every tree cuts off at once. One Cholesky factor L of W + nugget I,
     * then k' (W + nugget I)^-1 k = |L^-1 k|^2, whose columns route as any weights
     * do. Null with per-point scales.
     */
    double[] krigingVariance(float[][] q, double nugget) {
        if (rate != null || n == 0) {
            return null;
        }
        double[][] a = affinity();
        for (int i = 0; i < n; i++) {
            a[i][i] += nugget;
        }
        double[][] inverse = invertLower(cholesky(a));
        double[][] w = new double[n][n];
        for (int j = 0; j < n; j++) {
            for (int c = j; c < n; c++) {
                w[j][c] = inverse[c][j]; // L^-1 is lower: only c >= j
            }
        }
        double[] z = insertedProduct(q, w, n);
        double[] out = new double[q.length];
        for (int x = 0; x < q.length; x++) {
            double explained = 0;
            for (int c = 0; c < n; c++) {
                double v = z[x * n + c];
                explained += v * v;
            }
            out[x] = 1.0 - explained;
        }
        return out;
    }

    /**
     * sum_j k(x, j) w[j][c] for each point x and column c, averaged over the trees,
     * row x at [x m, (x + 1) m), with k(x, j) the affinity an insertion of x gives
     * it to reference point j. Routing alone puts x at the leaf its path reaches,
     * however far outside that leaf's box it lies; an insertion does not. Walking
     * x's path from the root, at slot s x is cut off with probability p = g / (R +
     * g), g the L1 gap of x beyond the slot's data box and R the box's range sum
     * (one at a leaf x is not the point of). Cut off at s, x becomes a new leaf
     * beside s under a node whose box is s's with x, so its affinity to every
     * reference point below s is exp(-(R + g) / h), kept at least the affinity of
     * s's parent so that the blocks stay nested with nonnegative weights; to the
     * reference points that left its path above s it is what routing gives, the
     * affinity of the slot where they left. Each such placement extends W to a
     * positive semidefinite kernel with x on its unit diagonal, and k is their
     * average under the insertion's law, so k' W^-1 k is at most one. A point
     * inside every box on its path, as a stored point is in a tree that stores it,
     * is never cut off and gets what routing gives. W itself routes the reference
     * points, and a reference point is stored in only some of the trees: read as a
     * point, it is cut off in the others like any other, so its own residual is not
     * zero. The distance affinity only.
     */
    double[] insertedProduct(float[][] q, double[][] w, int m) {
        double[] batched = batchProduct(q, w, m, true);
        if (batched != null) {
            return batched;
        }
        double[] out = new double[q.length * m];
        for (int t = 0; t < trees; t++) {
            int c = size[t];
            double[] count = new double[c * m];
            for (int v = c - 1; v >= 0; v--) {
                if (left[t][v] < 0) {
                    for (int p = lo[t][v]; p < hi[t][v]; p++) {
                        double[] wj = w[members[t][p]];
                        for (int e = 0; e < m; e++) {
                            count[v * m + e] += wj[e];
                        }
                    }
                } else {
                    int a = left[t][v] * m, b = right[t][v] * m;
                    for (int e = 0; e < m; e++) {
                        count[v * m + e] = count[a + e] + count[b + e];
                    }
                }
            }
            Tree tr = tree[t];
            TreeArrays a = tr.a;
            int[] sn = slotNode[t];
            int dim = a.dim;
            for (int x = 0; x < q.length; x++) {
                float[] point = q[x];
                int base = x * m;
                double survive = 1.0, cutOff = 0.0, parentPhi = 0.0;
                int s = 0;
                while (sn[s] >= 0) {
                    double g = 0;
                    for (int j = 0; j < dim; j++) {
                        g += Math.max(0.0, Math.max(a.lo[s * dim + j] - point[j], point[j] - a.hi[s * dim + j]));
                    }
                    double range = a.range[s], p = (range + g > 0) ? g / (range + g) : 0.0;
                    double here = Math.max(Math.exp(-(range + g) / h), parentPhi);
                    cutOff += survive * p * here;
                    if (a.l[s] < 0) {
                        // not cut off, x is the leaf's point: affinity one to the leaf's references
                        double f = cutOff + survive * (1.0 - p);
                        int v = sn[s] * m;
                        for (int e = 0; e < m; e++) {
                            out[base + e] += f * count[v + e];
                        }
                        break;
                    }
                    boolean toLeft = a.reading.goesLeft(s, point);
                    int go = toLeft ? a.l[s] : a.r[s], other = toLeft ? a.r[s] : a.l[s];
                    if (sn[other] >= 0) {
                        double f = cutOff + survive * (1.0 - p) * tr.phi[s];
                        int v = sn[other] * m;
                        for (int e = 0; e < m; e++) {
                            out[base + e] += f * count[v + e];
                        }
                    }
                    survive *= 1.0 - p;
                    parentPhi = tr.phi[s];
                    s = go;
                }
            }
        }
        for (int i = 0; i < out.length; i++) {
            out[i] /= trees;
        }
        return out;
    }

    /**
     * W itself, formed: in each tree a pair at the phi of the induced node where it
     * parts, one within a leaf, averaged over the trees. Only for readings that
     * need W; the cut never forms it.
     */
    double[][] affinity() {
        double[][] w = new double[n][n];
        for (int t = 0; t < trees; t++) {
            int[] l = left[t], r = right[t], from = lo[t], to = hi[t], mem = members[t];
            double[] f = phi[t];
            for (int v = 0; v < size[t]; v++) {
                if (l[v] < 0) {
                    for (int p = from[v]; p < to[v]; p++) {
                        for (int u = from[v]; u < to[v]; u++) {
                            w[mem[p]][mem[u]] += f[v];
                        }
                    }
                } else {
                    int a = l[v], b = r[v];
                    for (int p = from[a]; p < to[a]; p++) {
                        for (int u = from[b]; u < to[b]; u++) {
                            w[mem[p]][mem[u]] += f[v];
                            w[mem[u]][mem[p]] += f[v];
                        }
                    }
                }
            }
        }
        for (double[] row : w) {
            for (int j = 0; j < n; j++) {
                row[j] /= trees;
            }
        }
        return w;
    }

    /** The lower Cholesky factor of a symmetric positive definite matrix. */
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

    /** The inverse of a lower triangular matrix, itself lower triangular. */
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

    /**
     * sum_j W(x, j) w[j][c] for each routed point x and column c, averaged over the
     * trees, row x at [x m, (x + 1) m): the routing of clusterAffinityOf with any
     * weights on the reference points in place of cluster indicators. The distance
     * affinity only.
     */
    double[] routedProduct(float[][] q, double[][] w, int m) {
        return routedProduct(q, null, w, m);
    }

    /**
     * As above; with qRate, and per-point scales in the snapshot, each routed point
     * at its own rate. Routing needs no box of the path, so the snapshot's own copy
     * of the trees serves better than a walk of the forest: one tree at a time, all
     * the points together, the trees shared among the threads.
     */
    double[] routedProduct(float[][] q, double[] qRate, double[][] w, int m) {
        boolean scaled = qRate != null && rate != null;
        ReferenceSums sums = sums(w, m, false, scaled);
        double[][] part = new double[trees][];
        forTrees(t -> {
            part[t] = new double[q.length * m];
            sums.addRoutedRows(t, q, scaled ? qRate : null, part[t]);
        });
        return meanOverTrees(part, q.length * m);
    }

    /**
     * body(t) for every tree, on the forest's number of threads when it has any.
     */
    private void forTrees(java.util.function.IntConsumer body) {
        if (THREADS > 1 && trees > 1) {
            java.util.stream.IntStream.range(0, trees).parallel().forEach(body);
        } else {
            for (int t = 0; t < trees; t++) {
                body.accept(t);
            }
        }
    }

    /** The trees' parts added in the order of the trees, over their number. */
    private double[] meanOverTrees(double[][] part, int length) {
        double[] out = new double[length];
        for (int t = 0; t < trees; t++) {
            for (int i = 0; i < length; i++) {
                out[i] += part[t][i];
            }
        }
        for (int i = 0; i < length; i++) {
            out[i] /= trees;
        }
        return out;
    }

    /**
     * The affinity of each routed point to the reference points of each cluster,
     * averaged over the trees, row x at [x k, (x + 1) k).
     */
    double[] clusterAffinityOf(float[][] q, double[] qRate, int[] label, int k) {
        double[][] indicator = new double[n][k];
        for (int i = 0; i < n; i++) {
            indicator[i][label[i]] = 1.0;
        }
        return routedProduct(q, qRate, indicator, k);
    }

    /**
     * One library tree read in pre-order by RandomCutTree.readSet, kept as its
     * reading (with the cuts, so the snapshot routes without the live tree) and as
     * arrays: node index, children (-1 at a leaf), and at a leaf the point-store
     * index, its coordinates and its copies; every node's data box, its side-length
     * sum, and the empty space between its children's boxes.
     */
    static final class TreeArrays {
        int count;
        int[] id, l, r, pointIndex, cp;
        double[] range, gap; // gap: the empty space between the boxes of a node's two children, summed over
                             // axes
        double[] side; // side[s * dim + j]: the side length of slot s's data box on axis j, zero at a
                       // leaf
        double[] lo, hi; // lo[s * dim + j], hi[s * dim + j]: slot s's data box
        int dim;
        float[][] coord;
        SetVisitor.Reading reading;

        static TreeArrays read(RandomCutTree tree, PointStore store) {
            Integer rootIndex = tree.getRoot();
            if (rootIndex == null || rootIndex == NodeStore.Null) {
                return null;
            }
            SetVisitor.Reading reading = tree.readSet(null, 0, null, null);
            int count = reading.getCount(), dim = reading.getDimension();
            TreeArrays a = new TreeArrays();
            a.reading = reading;
            a.count = count;
            a.dim = dim;
            a.id = new int[count];
            a.l = new int[count];
            a.r = new int[count];
            a.pointIndex = new int[count];
            a.cp = new int[count];
            a.coord = new float[count][];
            a.range = new double[count];
            a.lo = new double[count * dim];
            a.hi = new double[count * dim];
            a.side = new double[count * dim];
            a.gap = new double[count];
            for (int s = 0; s < count; s++) {
                a.id[s] = reading.node(s);
                a.l[s] = reading.left(s);
                a.r[s] = reading.right(s);
                a.range[s] = reading.range(s);
                if (reading.isLeaf(s)) {
                    a.pointIndex[s] = reading.pointIndex(s);
                    a.cp[s] = reading.mass(s);
                    a.coord[s] = store.getNumericVector(a.pointIndex[s]);
                }
                for (int j = 0; j < dim; j++) {
                    a.lo[s * dim + j] = reading.lower(s, j);
                    a.hi[s * dim + j] = reading.upper(s, j);
                    a.side[s * dim + j] = a.hi[s * dim + j] - a.lo[s * dim + j];
                }
            }
            for (int s = 0; s < count; s++) {
                if (a.l[s] >= 0) {
                    int la = a.l[s] * dim, rb = a.r[s] * dim;
                    for (int j = 0; j < dim; j++) {
                        a.gap[s] += Math.max(0.0,
                                Math.max(a.lo[la + j], a.lo[rb + j]) - Math.min(a.hi[la + j], a.hi[rb + j]));
                    }
                }
            }
            return a;
        }
    }

    /**
     * Harmonic colours of the reference points from a labelled subset, two ways.
     *
     * <p>
     * Per tree, exactly: the complete graph of the tree's affinities on the
     * reference points is the Schur complement of a sparse network on its induced
     * tree. With deg(v) = phi(v) |S_v| + Out(v) the degree of a virtual point at v,
     * the edge from a child c to its parent p has conductance deg(p) deg(c) /
     * (phi(c) - phi(p)), and each reference point hangs from its leaf by a pendant
     * edge of conductance deg(leaf). One upward pass of (conductance to the held
     * boundary, source) pairs and one downward pass of voltages solve it, for any
     * held voltages and any injected currents.
     *
     * <p>
     * Across trees, two estimators: the average of the trees' exact colours
     * (bagged), and the harmonic colours of W itself (consensus), by conjugate
     * gradients whose products with W are the passes of Snapshot.multiply. The
     * average of the trees' exact inverses is a preconditioner: inversion is
     * operator convex, so it dominates the inverse of the average, and no
     * eigenvalue of the preconditioned system is below one.
     */
    static final class Harmonic {
        final Snapshot snap;
        final double[][] deg; // per tree, per induced node
        final double[][] cond; // per tree, per induced node: the edge to its parent
        private double[] a = new double[0], s = new double[0], z = new double[0];

        Harmonic(Snapshot snap) {
            this.snap = snap;
            deg = new double[snap.trees][];
            cond = new double[snap.trees][];
            for (int t = 0; t < snap.trees; t++) {
                int c = snap.size[t];
                int[] l = snap.left[t], r = snap.right[t], lo = snap.lo[t], hi = snap.hi[t];
                double[] f = snap.phi[t];
                double[] dg = new double[c], outside = new double[c], cd = new double[c];
                for (int v = 0; v < c; v++) {
                    int mass = hi[v] - lo[v];
                    dg[v] = f[v] * mass + outside[v];
                    if (l[v] >= 0) {
                        outside[l[v]] = outside[v] + f[v] * (mass - (hi[l[v]] - lo[l[v]]));
                        outside[r[v]] = outside[v] + f[v] * (mass - (hi[r[v]] - lo[r[v]]));
                    }
                }
                for (int v = 0; v < c; v++) {
                    if (l[v] >= 0) {
                        cd[l[v]] = dg[v] * dg[l[v]] / (f[l[v]] - f[v]);
                        cd[r[v]] = dg[v] * dg[r[v]] / (f[r[v]] - f[v]);
                    }
                }
                deg[t] = dg;
                cond[t] = cd;
            }
        }

        /**
         * Tree t's network with the points where fixed[] is true held at voltage (zero
         * where voltage is null) and current inject entering the others (none where
         * inject is null); writes every point's voltage into x.
         */
        void solve(int t, boolean[] fixed, double[][] voltage, double[][] inject, double[][] x, int m) {
            int c = snap.size[t];
            int[] l = snap.left[t], r = snap.right[t], lo = snap.lo[t], hi = snap.hi[t], mem = snap.members[t];
            double[] dg = deg[t], cd = cond[t];
            if (a.length < c) {
                a = new double[c];
            }
            if (s.length < c * m) {
                s = new double[c * m];
                z = new double[c * m];
            }
            for (int v = c - 1; v >= 0; v--) {
                int base = v * m;
                Arrays.fill(s, base, base + m, 0.0);
                a[v] = 0;
                if (l[v] < 0) {
                    double b = dg[v];
                    for (int p = lo[v]; p < hi[v]; p++) {
                        int j = mem[p];
                        if (fixed[j]) {
                            a[v] += b;
                            if (voltage != null) {
                                for (int k = 0; k < m; k++) {
                                    s[base + k] += b * voltage[j][k];
                                }
                            }
                        } else if (inject != null) {
                            for (int k = 0; k < m; k++) {
                                s[base + k] += inject[j][k];
                            }
                        }
                    }
                } else {
                    for (int side = 0; side < 2; side++) {
                        int ch = (side == 0) ? l[v] : r[v];
                        double kappa = cd[ch] / (cd[ch] + a[ch]);
                        a[v] += kappa * a[ch];
                        for (int k = 0; k < m; k++) {
                            s[base + k] += kappa * s[ch * m + k];
                        }
                    }
                }
            }
            for (int k = 0; k < m; k++) {
                z[k] = s[k] / a[0];
            }
            for (int v = 0; v < c; v++) {
                int base = v * m;
                if (l[v] >= 0) {
                    for (int side = 0; side < 2; side++) {
                        int ch = (side == 0) ? l[v] : r[v];
                        double g = cd[ch] + a[ch];
                        for (int k = 0; k < m; k++) {
                            z[ch * m + k] = (cd[ch] * z[base + k] + s[ch * m + k]) / g;
                        }
                    }
                } else {
                    double b = dg[v];
                    for (int p = lo[v]; p < hi[v]; p++) {
                        int j = mem[p];
                        for (int k = 0; k < m; k++) {
                            if (fixed[j]) {
                                x[j][k] = (voltage == null) ? 0.0 : voltage[j][k];
                            } else {
                                x[j][k] = z[base + k] + ((inject == null) ? 0.0 : inject[j][k] / b);
                            }
                        }
                    }
                }
            }
        }

        /** The average over the trees of their exact harmonic colours. */
        double[][] bagged(boolean[] fixed, double[][] y, int m) {
            int n = snap.n;
            double[][] sum = new double[n][m], x = new double[n][m];
            for (int t = 0; t < snap.trees; t++) {
                solve(t, fixed, y, null, x, m);
                for (int i = 0; i < n; i++) {
                    for (int k = 0; k < m; k++) {
                        sum[i][k] += x[i][k] / snap.trees;
                    }
                }
            }
            return sum;
        }

        /** (L v) on the free points, v zero on the fixed ones: d v - W v. */
        void laplacian(boolean[] fixed, double[] degree, double[][] v, double[][] out, int m) {
            snap.multiply(v, out, m);
            for (int i = 0; i < snap.n; i++) {
                for (int k = 0; k < m; k++) {
                    out[i][k] = fixed[i] ? 0.0 : degree[i] * v[i][k] - out[i][k];
                }
            }
        }

        static final int NONE = 0, DIAGONAL = 1, TREES = 2;

        /**
         * Harmonic colours of W by conjugate gradients from zero, all colours at once;
         * returns the iterations until every colour's residual is below CG_TOLERANCE
         * relative to its right-hand side.
         */
        int consensus(boolean[] fixed, double[][] y, double[] degree, int m, int preconditioner, double[][] x) {
            int n = snap.n;
            // right-hand side: -(L [0; y]) on the free points, which is W [0; y] there
            double[][] held = new double[n][m];
            for (int i = 0; i < n; i++) {
                if (fixed[i]) {
                    held[i] = y[i].clone();
                }
            }
            double[][] b = new double[n][m];
            snap.multiply(held, b, m);
            for (int i = 0; i < n; i++) {
                if (fixed[i]) {
                    Arrays.fill(b[i], 0.0);
                }
                Arrays.fill(x[i], 0.0);
            }
            double[][] res = new double[n][m], pre = new double[n][m], dir = new double[n][m], q = new double[n][m];
            for (int i = 0; i < n; i++) {
                res[i] = b[i].clone();
            }
            precondition(fixed, degree, res, pre, m, preconditioner);
            double[] rz = new double[m], bnorm = new double[m];
            for (int i = 0; i < n; i++) {
                dir[i] = pre[i].clone();
                for (int k = 0; k < m; k++) {
                    rz[k] += res[i][k] * pre[i][k];
                    bnorm[k] += b[i][k] * b[i][k];
                }
            }
            for (int k = 0; k < m; k++) {
                bnorm[k] = Math.sqrt(bnorm[k]);
            }
            for (int it = 1; it <= CG_MAX_ITERATIONS; it++) {
                laplacian(fixed, degree, dir, q, m);
                double[] pq = new double[m];
                for (int i = 0; i < n; i++) {
                    for (int k = 0; k < m; k++) {
                        pq[k] += dir[i][k] * q[i][k];
                    }
                }
                boolean converged = true;
                double[] rnorm = new double[m];
                for (int i = 0; i < n; i++) {
                    for (int k = 0; k < m; k++) {
                        double alpha = (pq[k] > 0) ? rz[k] / pq[k] : 0.0;
                        x[i][k] += alpha * dir[i][k];
                        res[i][k] -= alpha * q[i][k];
                        rnorm[k] += res[i][k] * res[i][k];
                    }
                }
                for (int k = 0; k < m; k++) {
                    if (Math.sqrt(rnorm[k]) > CG_TOLERANCE * bnorm[k]) {
                        converged = false;
                    }
                }
                if (converged) {
                    return it;
                }
                precondition(fixed, degree, res, pre, m, preconditioner);
                double[] next = new double[m];
                for (int i = 0; i < n; i++) {
                    for (int k = 0; k < m; k++) {
                        next[k] += res[i][k] * pre[i][k];
                    }
                }
                for (int i = 0; i < n; i++) {
                    for (int k = 0; k < m; k++) {
                        double beta = (rz[k] > 0) ? next[k] / rz[k] : 0.0;
                        dir[i][k] = pre[i][k] + beta * dir[i][k];
                    }
                }
                rz = next;
            }
            return CG_MAX_ITERATIONS;
        }

        private void precondition(boolean[] fixed, double[] degree, double[][] r, double[][] out, int m, int kind) {
            int n = snap.n;
            if (kind == NONE) {
                for (int i = 0; i < n; i++) {
                    System.arraycopy(r[i], 0, out[i], 0, m);
                }
            } else if (kind == DIAGONAL) {
                for (int i = 0; i < n; i++) {
                    for (int k = 0; k < m; k++) {
                        out[i][k] = fixed[i] ? 0.0 : r[i][k] / (degree[i] - 1.0);
                    }
                }
            } else {
                double[][] x = new double[n][m];
                for (double[] row : out) {
                    Arrays.fill(row, 0.0);
                }
                for (int t = 0; t < snap.trees; t++) {
                    solve(t, fixed, null, r, x, m);
                    for (int i = 0; i < n; i++) {
                        if (!fixed[i]) {
                            for (int k = 0; k < m; k++) {
                                out[i][k] += x[i][k] / snap.trees;
                            }
                        }
                    }
                }
            }
        }

        /**
         * Labels `perBlade` reference points of each blade and reports both estimators.
         */
        static void report(Snapshot snap, double[] degree, int[] truth, int perBlade, Random random) {
            int n = snap.n;
            boolean[] fixed = new boolean[n];
            double[][] y = new double[n][BLADES];
            for (int b = 0; b < BLADES; b++) {
                List<Integer> of = new ArrayList<>();
                for (int i = 0; i < n; i++) {
                    if (truth[i] == b) {
                        of.add(i);
                    }
                }
                Collections.shuffle(of, random);
                for (int q = 0; q < Math.min(perBlade, of.size()); q++) {
                    fixed[of.get(q)] = true;
                    y[of.get(q)][b] = 1.0;
                }
            }
            Harmonic harmonic = new Harmonic(snap);
            double[][] bag = harmonic.bagged(fixed, y, BLADES);
            int[] iterations = new int[3];
            double[][] consensus = new double[n][BLADES];
            for (int kind = NONE; kind <= TREES; kind++) {
                iterations[kind] = harmonic.consensus(fixed, y, degree, BLADES, kind, consensus);
            }
            System.out.printf(
                    "  colours from %d labels per blade: accuracy bagged %.3f, consensus %.3f; CG iterations none %d, diagonal %d, trees %d%n",
                    perBlade, accuracy(bag, fixed, truth), accuracy(consensus, fixed, truth), iterations[NONE],
                    iterations[DIAGONAL], iterations[TREES]);
        }

        static double accuracy(double[][] colour, boolean[] fixed, int[] truth) {
            int right = 0, total = 0;
            for (int i = 0; i < colour.length; i++) {
                if (fixed[i]) {
                    continue;
                }
                int best = 0;
                for (int k = 1; k < colour[i].length; k++) {
                    if (colour[i][k] > colour[i][best]) {
                        best = k;
                    }
                }
                right += (best == truth[i]) ? 1 : 0;
                total++;
            }
            return (double) right / Math.max(1, total);
        }
    }
}
