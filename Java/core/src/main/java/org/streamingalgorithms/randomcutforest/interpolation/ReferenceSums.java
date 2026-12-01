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
package org.streamingalgorithms.randomcutforest.interpolation;

import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;
import static org.streamingalgorithms.randomcutforest.CommonUtils.checkNotNull;

import org.streamingalgorithms.randomcutforest.tree.ContextTree;
import org.streamingalgorithms.randomcutforest.tree.ITree;
import org.streamingalgorithms.randomcutforest.tree.SetVisitor;

/**
 * A reference set that was routed through some trees of a forest beforehand, as
 * sums an {@link EscapeVisitor} reads while it walks a query through the same
 * trees. Whoever routes the reference set builds this; the forest must not be
 * updated between that and the reads.
 *
 * <p>
 * Per tree, slots follow the tree from its root at slot 0: the two children of
 * a slot (-1 at a leaf), the affinity phi of two points that part at the slot,
 * and the reference node below it, or -1 when no reference point reaches the
 * slot. sums[t][node * columns + c] is column c summed over the reference
 * points below that node. A column is any weight on the reference points: a
 * class indicator, a label, an eigenvector, a row of an inverse.
 *
 * <p>
 * The row of a query against the columns is then, per tree, the sum over the
 * reference points of affinity(query, point) times the point's weights. With
 * routing, the affinity to the points that left the query's path at a slot is
 * the slot's phi, and one to the points of its leaf. With insertion, the query
 * is first cut off at each slot with the probability a random cut of the box
 * with the query separates it; cut off, its affinity to the points below is
 * exp(-(range with the query) / h), kept at least the phi of the slot above. A
 * query that is a stored point of the tree is never cut off.
 *
 * <p>
 * The sums come in two forms. A snapshot holds them in arrays, routed through
 * the trees beforehand
 * ({@link org.streamingalgorithms.randomcutforest.tree.TreeReferenceSums}). The
 * trees of a forest of {@link ContextTree}s keep them current at their own
 * nodes, and {@link #ofTrees} reads them there: nothing is built, and the
 * affinity of a node comes from the box the walk already has.
 *
 * <p>
 * A snapshot's sums also give routed rows without a walk
 * ({@link #addRoutedRows}): routing needs no box of the path, only the side of
 * each slot, so each tree's reading routes all the queries together, as a
 * {@link SetVisitor} that carries the row from the root down. With per-point
 * scales ({@link #withRates}) each point brings its own rate, rate(x) = 1 / (2
 * h_x), and two points that part at a slot meet at exp(-range (rate(x) +
 * rate(y))), range the sum of the widths of the slot's box; one within a leaf.
 */
public final class ReferenceSums {

    final int columns;
    final double h;
    final boolean insertion;
    final ITree<?, ?>[] tree;
    final int[][] left, right, parent, node;
    final double[][] phi, sums;
    // per tree, the slots the references were read into: their children and cuts
    final SetVisitor.Reading[] reading;
    final boolean fromTrees;
    // per-point scales, routed rows only: per tree the range of each slot, and per
    // slot the columns of the points below it, each at exp(-range(parent) rate(y))
    final double[][] range, scaled;

    /**
     * @param columns   weight columns per reference point
     * @param h         the scale of the affinity, used by insertion
     * @param insertion true for the affinities of an insertion, false for routing
     * @param tree      the trees the reference set was routed through
     * @param reading   per tree, the slots of its reading: children, parents and
     *                  cuts
     * @param node      per tree and slot, the reference node below it, -1 for none
     * @param phi       per tree and slot, the affinity of points that part there
     * @param sums      per tree, the columns summed below each reference node
     */
    public ReferenceSums(int columns, double h, boolean insertion, ITree<?, ?>[] tree, SetVisitor.Reading[] reading,
            int[][] node, double[][] phi, double[][] sums) {
        checkArgument(columns > 0, "columns must be positive");
        checkArgument(!insertion || h > 0, "insertion needs a positive scale");
        checkNotNull(reading, "readings must not be null");
        int n = tree.length;
        checkArgument(reading.length == n && node.length == n && phi.length == n && sums.length == n,
                "one entry per tree");
        this.columns = columns;
        this.h = h;
        this.insertion = insertion;
        this.tree = tree;
        this.reading = reading;
        this.left = new int[n][];
        this.right = new int[n][];
        this.parent = new int[n][];
        for (int t = 0; t < n; t++) {
            int slots = reading[t].getCount();
            left[t] = new int[slots];
            right[t] = new int[slots];
            parent[t] = new int[slots];
            for (int s = 0; s < slots; s++) {
                left[t][s] = reading[t].left(s);
                right[t][s] = reading[t].right(s);
                parent[t][s] = reading[t].parent(s);
            }
        }
        this.node = node;
        this.phi = phi;
        this.sums = sums;
        this.fromTrees = false;
        this.range = this.scaled = null;
    }

    private ReferenceSums(ReferenceSums base, double[][] range, double[][] scaled) {
        this.columns = base.columns;
        this.h = base.h;
        this.insertion = base.insertion;
        this.tree = base.tree;
        this.left = base.left;
        this.right = base.right;
        this.parent = base.parent;
        this.node = base.node;
        this.phi = base.phi;
        this.sums = base.sums;
        this.reading = base.reading;
        this.fromTrees = false;
        this.range = range;
        this.scaled = scaled;
    }

    private ReferenceSums(int columns, double h, boolean insertion) {
        checkArgument(columns > 0, "columns must be positive");
        checkArgument(h > 0, "the scale must be positive");
        this.columns = columns;
        this.h = h;
        this.insertion = insertion;
        this.tree = null;
        this.left = this.right = this.parent = this.node = null;
        this.phi = this.sums = null;
        this.reading = null;
        this.fromTrees = true;
        this.range = this.scaled = null;
    }

    /**
     * The sums the context trees of a forest keep, read at the trees' own nodes; a
     * tree that is not a ContextTree with these columns gives no row.
     *
     * @param columns   the columns the trees keep
     * @param h         the scale of the affinity
     * @param insertion true for the affinities of an insertion, false for routing
     */
    public static ReferenceSums ofTrees(int columns, double h, boolean insertion) {
        return new ReferenceSums(columns, h, insertion);
    }

    public int getColumns() {
        return columns;
    }

    /**
     * These sums with per-point scales, for routed rows: range[t][slot] the sum of
     * the widths of the slot's box, and scaled[t][slot * columns + c] column c
     * summed over the reference points below the slot, each at exp(-range(parent)
     * rate(y)), rate(y) = 1 / (2 h_y) its own rate; the root's entries are not
     * read. The sums themselves stay those of affinity one within a leaf.
     */
    public ReferenceSums withRates(double[][] range, double[][] scaled) {
        checkArgument(!fromTrees && !insertion, "per-point scales are for a snapshot's routed rows");
        checkArgument(range.length == tree.length && scaled.length == tree.length, "one entry per tree");
        return new ReferenceSums(this, range, scaled);
    }

    /** True when the sums carry per-point scales. */
    public boolean hasRates() {
        return range != null;
    }

    /**
     * Adds tree t's routed rows of the queries to out, row x at [x columns, (x + 1)
     * columns): the sum over the reference points of the query's affinity to each
     * times its columns. The query meets the points of its leaf at one and those
     * below the other child of each slot on its path where the path leaves them, at
     * that slot's phi, or with rates at exp(-range(slot) rate[x]) times their
     * scaled columns. One tree per call; the queries are routed together, the
     * points partitioned at each slot as they go.
     *
     * @param t     the tree, an index among those of the sums
     * @param q     the queries
     * @param qRate per query 1 / (2 h_x), or null for phi; with rates the sums must
     *              carry them
     * @param out   the rows, added to
     */
    public void addRoutedRows(int t, float[][] q, double[] qRate, double[] out) {
        checkArgument(!fromTrees, "routed rows need a snapshot's sums");
        checkArgument(qRate == null || (hasRates() && qRate.length == q.length), "rates need the sums' rates");
        checkArgument(out.length >= q.length * columns, "out is too short");
        if (q.length == 0 || node[t][0] < 0) {
            return;
        }
        int[] list = new int[q.length];
        for (int x = 0; x < q.length; x++) {
            list[x] = x;
        }
        reading[t].share().route(list, q.length, new RoutedRows(t, q, qRate, out));
    }

    /**
     * Whether a point goes to the left child of a tree's slot, by the slot's cut.
     */
    boolean goesLeft(int t, int slot, float[] point) {
        return reading[t].goesLeft(slot, point);
    }

    /**
     * The routed rows of one tree as a visitor of the queries: on the way down each
     * slot carries, in its values, the sum over the slots above of phi times the
     * sums of the references below the other child, as the queries' path leaves
     * them; at a leaf every query that reached it adds that and its leaf's sums.
     * With rates the factor is the query's own, so it is added query by query on
     * the way down instead.
     */
    private final class RoutedRows implements SetVisitor {
        final int t;
        final float[][] q;
        final double[] qRate, out;
        final int[] sn, parentOf, leftOf, rightOf;
        final double[] sum, slotPhi;

        RoutedRows(int t, float[][] q, double[] qRate, double[] out) {
            this.t = t;
            this.q = q;
            this.qRate = qRate;
            this.out = out;
            this.sn = node[t];
            this.parentOf = parent[t];
            this.leftOf = left[t];
            this.rightOf = right[t];
            this.sum = sums[t];
            this.slotPhi = phi[t];
        }

        @Override
        public int width() {
            return (qRate == null) ? columns : 0;
        }

        @Override
        public boolean goesLeft(int object, int dimension, float cut) {
            return q[object][dimension] <= cut;
        }

        @Override
        public void enter(Node at, double[] values, int offset) {
            int s = at.index(), p = parentOf[s];
            if (p < 0) {
                return;
            }
            int other = (leftOf[p] == s) ? rightOf[p] : leftOf[p];
            int m = columns;
            if (qRate == null) {
                for (int e = 0; e < m; e++) {
                    values[offset + e] = values[p * m + e];
                }
                if (sn[other] >= 0) {
                    int o = sn[other] * m;
                    for (int e = 0; e < m; e++) {
                        values[offset + e] += slotPhi[p] * sum[o + e];
                    }
                }
                return;
            }
            if (sn[other] >= 0) {
                double r = range[t][p];
                double[] scaledSum = scaled[t];
                int o = other * m;
                int[] objects = at.objects();
                for (int j = at.start(); j < at.end(); j++) {
                    int x = objects[j];
                    double e0 = Math.exp(-r * qRate[x]);
                    for (int e = 0; e < m; e++) {
                        out[x * m + e] += e0 * scaledSum[o + e];
                    }
                }
            }
        }

        @Override
        public void accept(Node at, double[] values, int offset) {
            if (!at.isLeaf()) {
                return;
            }
            int s = at.index(), m = columns;
            int v = (sn[s] >= 0) ? sn[s] * m : -1;
            int[] objects = at.objects();
            for (int j = at.start(); j < at.end(); j++) {
                int base = objects[j] * m;
                if (qRate == null) {
                    for (int e = 0; e < m; e++) {
                        out[base + e] += (v >= 0) ? values[offset + e] + sum[v + e] : values[offset + e];
                    }
                } else if (v >= 0) {
                    for (int e = 0; e < m; e++) {
                        out[base + e] += sum[v + e];
                    }
                }
            }
        }
    }

    /** The number of trees of a snapshot; -1 for sums read at the trees. */
    public int getTreeCount() {
        return fromTrees ? -1 : tree.length;
    }

    /** The context tree that keeps these sums, or null. */
    ContextTree keeper(ITree<?, ?> candidate) {
        if (fromTrees && candidate instanceof ContextTree) {
            ContextTree keeper = (ContextTree) candidate;
            if (keeper.hasColumns() && keeper.getColumns() == columns) {
                return keeper;
            }
        }
        return null;
    }

    /** The index of a tree among those the reference set went through, or -1. */
    int indexOf(ITree<?, ?> candidate) {
        if (fromTrees) {
            return -1;
        }
        for (int t = 0; t < tree.length; t++) {
            if (tree[t] == candidate) {
                return t;
            }
        }
        return -1;
    }
}