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
 * The forest's affinity on a set of reference points, read by passes over the
 * trees. In one tree two points have the affinity phi(v) of the slot v where
 * they part, one if they reach the same leaf; phi never decreases from a parent
 * to a child, so with c_v = phi(v) - phi(parent(v)) &ge; 0 (phi of the root's
 * parent zero) the tree's matrix is a sum of blocks, K = sum_v c_v 1_L(v)
 * 1_L(v)', L(v) the reference points below v. A product K x is then one pass
 * up, the sums of x below every slot, and one pass down, D(v) = D(parent) + c_v
 * up(v); a point reads D at its leaf. The kernel is the average over the trees
 * read. Any subset flow 1_A' K 1_B, a degree, a normalized cut or the row of a
 * point outside the set costs the same two passes.
 *
 * <p>
 * A kernel is a snapshot: it keeps copies of the trees' slots and is not
 * changed by later updates of the forest. Points outside the reference set are
 * routed by the stored cuts, so they part from the references below the other
 * child of each slot they pass and meet those at their leaf with affinity one.
 */
public final class CutKernel {

    private final float[][] point;
    private final SetVisitor.Reading[] tree;
    private final RandomCutTree[] source; // the trees read, when read from a forest
    private final double[][] phi;
    private final int[][] leaf; // per tree, each reference point's leaf slot
    private final int[][] below; // per tree and slot, the reference points below it
    private final int[][] occupied; // per tree, the slots with reference points below, in pre-order
    private final double rootRange, scale;
    private double[] up = new double[0], down = new double[0];

    private CutKernel(float[][] point, SetVisitor.Reading[] tree, RandomCutTree[] source, double[][] phi, int[][] leaf,
            double rootRange, double scale) {
        this.point = point;
        this.tree = tree;
        this.source = source;
        this.phi = phi;
        this.rootRange = rootRange;
        this.scale = scale;
        if (leaf == null) {
            leaf = new int[tree.length][];
            for (int t = 0; t < tree.length; t++) {
                leaf[t] = new int[point.length];
                for (int i = 0; i < point.length; i++) {
                    leaf[t][i] = leafOf(tree[t], point[i]);
                }
            }
        }
        this.leaf = leaf;
        this.below = new int[tree.length][];
        this.occupied = new int[tree.length][];
        for (int t = 0; t < tree.length; t++) {
            SetVisitor.Reading r = tree[t];
            int[] b = new int[r.getCount()];
            for (int l : leaf[t]) {
                b[l]++;
            }
            int used = 0;
            for (int s = b.length - 1; s >= 0; s--) {
                if (!r.isLeaf(s)) {
                    b[s] = b[r.left(s)] + b[r.right(s)];
                }
                used += (b[s] > 0) ? 1 : 0;
            }
            int[] o = new int[used];
            for (int s = 0, u = 0; s < b.length; s++) {
                if (b[s] > 0) {
                    o[u++] = s;
                }
            }
            below[t] = b;
            occupied[t] = o;
        }
    }

    /**
     * The kernel of the given reference points under trees drawn at random from the
     * forest without replacement.
     *
     * @param forest     the forest, read now
     * @param references the reference points; any points of the forest's dimension,
     *                   stored or not
     * @param trees      how many trees to read; all of them if at least their
     *                   number
     * @param affinity   the affinity of the slots
     * @param random     draws the trees
     * @return the kernel
     */
    public static CutKernel of(RandomCutForest forest, float[][] references, int trees, Affinity affinity,
            Random random) {
        checkNotNull(forest, "forest must not be null");
        checkNotNull(references, "references must not be null");
        checkNotNull(affinity, "affinity must not be null");
        checkArgument(trees > 0, "trees must be positive");
        List<RandomCutTree> all = new ArrayList<>(TreeReferenceSums.trees(forest));
        Collections.shuffle(all, random);
        List<SetVisitor.Reading> read = new ArrayList<>();
        List<RandomCutTree> used = new ArrayList<>();
        for (RandomCutTree t : all) {
            if (read.size() == trees) {
                break;
            }
            Integer root = t.getRoot();
            if (root != null && root != NodeStore.Null) {
                read.add(t.readSet(null, 0, null, null));
                used.add(t);
            }
        }
        return of(references, read.toArray(new SetVisitor.Reading[0]), used.toArray(new RandomCutTree[0]), affinity);
    }

    /** The kernel of the given reference points under given trees' slots. */
    public static CutKernel of(float[][] references, SetVisitor.Reading[] trees, Affinity affinity) {
        return of(references, trees, null, affinity);
    }

    /**
     * As above, with the trees the slots were read from, which insertion rows walk.
     */
    public static CutKernel of(float[][] references, SetVisitor.Reading[] trees, RandomCutTree[] source,
            Affinity affinity) {
        checkArgument(source == null || source.length == trees.length, "one source tree per reading");
        double[] roots = new double[trees.length];
        for (int t = 0; t < trees.length; t++) {
            roots[t] = trees[t].range(0);
        }
        Arrays.sort(roots);
        double median = (roots.length == 0) ? 1 : roots[roots.length / 2];
        double[][] phi = new double[trees.length][];
        for (int t = 0; t < trees.length; t++) {
            phi[t] = affinity.of(trees[t], median);
        }
        return new CutKernel(references, trees, source, phi, null, median, affinity.scale(median));
    }

    /**
     * The same reference points and trees under another affinity; nothing is routed
     * again.
     */
    public CutKernel withAffinity(Affinity affinity) {
        double[][] f = new double[tree.length][];
        for (int t = 0; t < tree.length; t++) {
            f[t] = affinity.of(tree[t], rootRange);
        }
        return new CutKernel(point, tree, source, f, leaf, rootRange, affinity.scale(rootRange));
    }

    /**
     * The kernel of some of the reference points, by their indexes, under the same
     * trees.
     */
    public CutKernel subset(int[] members) {
        float[][] p = new float[members.length][];
        int[][] l = new int[tree.length][members.length];
        for (int u = 0; u < members.length; u++) {
            p[u] = point[members[u]];
            for (int t = 0; t < tree.length; t++) {
                l[t][u] = leaf[t][members[u]];
            }
        }
        return new CutKernel(p, tree, source, phi, l, rootRange, scale);
    }

    /**
     * count distinct stored points, drawn without replacement in proportion to
     * their copies in the forest's sample (fewer if fewer are stored).
     */
    public static float[][] references(RandomCutForest forest, int count, Random random) {
        checkNotNull(forest, "forest must not be null");
        PointStore store = (PointStore) forest.getUpdateCoordinator().getStore();
        int[] copies = store.getRefCount();
        List<double[]> keyed = new ArrayList<>(); // {key, index}: weighted sampling without replacement
        for (int i = 0; i < copies.length; i++) {
            if (copies[i] > 0) {
                keyed.add(new double[] { Math.log(random.nextDouble()) / copies[i], i });
            }
        }
        keyed.sort((a, b) -> Double.compare(b[0], a[0]));
        float[][] out = new float[Math.min(count, keyed.size())][];
        for (int u = 0; u < out.length; u++) {
            out[u] = store.getNumericVector((int) keyed.get(u)[1]);
        }
        return out;
    }

    private static int leafOf(SetVisitor.Reading tree, float[] p) {
        int s = 0;
        while (!tree.isLeaf(s)) {
            s = tree.goesLeft(s, p) ? tree.left(s) : tree.right(s);
        }
        return s;
    }

    /** The number of reference points. */
    public int size() {
        return point.length;
    }

    /** The reference points. */
    public float[][] points() {
        return point;
    }

    /** The number of trees read. */
    public int trees() {
        return tree.length;
    }

    /** The median range of the trees' root boxes. */
    public double rootRange() {
        return rootRange;
    }

    /** The temperature of the affinity, NaN if it has none. */
    public double scale() {
        return scale;
    }

    /** Tree t's slots, in pre-order; shared, not to be changed. */
    public SetVisitor.Reading slots(int t) {
        return tree[t];
    }

    /** Tree t's affinity per slot; shared, not to be changed. */
    public double[] affinities(int t) {
        return phi[t];
    }

    /**
     * The leaf slot of each reference point in tree t; shared, not to be changed.
     */
    public int[] leaves(int t) {
        return leaf[t];
    }

    /**
     * The downward sums of one tree for the columns x[., 0, m): up(v) the sums of x
     * below v, then D(v) = D(parent) + c_v up(v), left in down, at the slots with
     * reference points below; a slot without has D of its parent.
     */
    private void passes(int t, double[][] x, int m) {
        SetVisitor.Reading r = tree[t];
        int count = r.getCount();
        if (up.length < count * m) {
            up = new double[count * m];
            down = new double[count * m];
        }
        Arrays.fill(up, 0, count * m, 0);
        int[] l = leaf[t];
        for (int i = 0; i < l.length; i++) {
            int base = l[i] * m;
            for (int c = 0; c < m; c++) {
                up[base + c] += x[i][c];
            }
        }
        int[] o = occupied[t], b = below[t];
        for (int u = o.length - 1; u >= 0; u--) {
            int s = o[u];
            if (!r.isLeaf(s)) {
                int base = s * m, lb = r.left(s) * m, rb = r.right(s) * m;
                for (int c = 0; c < m; c++) {
                    up[base + c] = up[lb + c] + up[rb + c];
                }
            }
        }
        double[] f = phi[t];
        for (int c = 0; c < m; c++) {
            down[c] = f[0] * up[c];
        }
        for (int s : o) {
            if (!r.isLeaf(s)) {
                if (b[r.left(s)] > 0) {
                    descend(s, r.left(s), f, m);
                }
                if (b[r.right(s)] > 0) {
                    descend(s, r.right(s), f, m);
                }
            }
        }
    }

    /**
     * The slot whose downward sums a point outside the set reads: the last occupied
     * slot on its path.
     */
    private int readAt(int t, float[] q) {
        SetVisitor.Reading r = tree[t];
        int[] b = below[t];
        int s = 0;
        while (!r.isLeaf(s)) {
            int next = r.goesLeft(s, q) ? r.left(s) : r.right(s);
            if (b[next] == 0) {
                break;
            }
            s = next;
        }
        return s;
    }

    private void descend(int parent, int child, double[] f, int m) {
        int pb = parent * m, cb = child * m;
        double coefficient = f[child] - f[parent];
        for (int c = 0; c < m; c++) {
            down[cb + c] = down[pb + c] + coefficient * up[cb + c];
        }
    }

    /** y = K x on the columns [0, m), K the average over the trees. */
    public void product(double[][] x, double[][] y, int m) {
        checkArgument(x.length == point.length && y.length == point.length, "one row per reference point");
        for (double[] row : y) {
            Arrays.fill(row, 0, m, 0);
        }
        for (int t = 0; t < tree.length; t++) {
            passes(t, x, m);
            int[] l = leaf[t];
            for (int i = 0; i < l.length; i++) {
                int base = l[i] * m;
                for (int c = 0; c < m; c++) {
                    y[i][c] += down[base + c];
                }
            }
        }
        scale(y, m);
    }

    /**
     * y = K(q, .) x on the columns [0, m): the routed rows of points outside the
     * reference set, one per query.
     */
    public void rows(float[][] query, double[][] x, double[][] y, int m) {
        checkArgument(x.length == point.length && y.length == query.length, "incorrect sizes");
        for (double[] row : y) {
            Arrays.fill(row, 0, m, 0);
        }
        for (int t = 0; t < tree.length; t++) {
            passes(t, x, m);
            if (below[t].length == 0 || below[t][0] == 0) {
                continue;
            }
            for (int q = 0; q < query.length; q++) {
                int base = readAt(t, query[q]) * m;
                for (int c = 0; c < m; c++) {
                    y[q][c] += down[base + c];
                }
            }
        }
        scale(y, m);
    }

    /**
     * y = k(q, .) x on the columns [0, m), with k(q, j) the affinity an insertion
     * of q into the trees would give it to reference point j: walking q's path, at
     * each slot q is cut off with the probability that a random cut of the slot's
     * box widened to q falls outside the box, and then meets the points below at
     * the widened box's affinity (see {@link ReferenceSums}). Only for a kernel
     * read from a forest under an affinity with a temperature; the forest must be
     * the one read, not updated since.
     */
    public void insertedRows(RandomCutForest forest, float[][] query, double[][] x, double[][] y, int m) {
        checkArgument(source != null, "insertion walks the trees: build the kernel from the forest");
        checkArgument(scale > 0, "insertion needs an affinity with a temperature");
        checkArgument(x.length == point.length && y.length == query.length, "incorrect sizes");
        int[][] node = new int[tree.length][];
        double[][] sums = new double[tree.length][];
        for (int t = 0; t < tree.length; t++) {
            passes(t, x, m);
            int count = tree[t].getCount();
            int[] o = occupied[t];
            sums[t] = new double[o.length * m];
            node[t] = new int[count];
            Arrays.fill(node[t], -1);
            for (int u = 0; u < o.length; u++) { // the occupied slots' sums, compacted
                node[t][o[u]] = u;
                System.arraycopy(up, o[u] * m, sums[t], u * m, m);
            }
        }
        ReferenceSums referenceSums = new ReferenceSums(m, scale, true, source, tree, node, phi, sums);
        List<Escape> read = forest.getEscape(query, referenceSums);
        for (int q = 0; q < query.length; q++) {
            Escape e = read.get(q);
            for (int c = 0; c < m; c++) {
                y[q][c] = e.hasRow() ? e.getRow(c) : 0;
            }
        }
    }

    private void scale(double[][] y, int m) {
        double inverse = 1.0 / Math.max(1, tree.length);
        for (double[] row : y) {
            for (int c = 0; c < m; c++) {
                row[c] *= inverse;
            }
        }
    }

    /** The degrees, K 1. */
    public double[] degrees() {
        double[][] one = new double[point.length][1], y = new double[point.length][1];
        for (double[] row : one) {
            row[0] = 1;
        }
        product(one, y, 1);
        double[] out = new double[point.length];
        for (int i = 0; i < out.length; i++) {
            out[i] = y[i][0];
        }
        return out;
    }

    /** The subset flow 1_A' K 1_B, sets given as indexes of reference points. */
    public double flow(int[] a, int[] b) {
        double[][] x = new double[point.length][1], y = new double[point.length][1];
        for (int j : b) {
            x[j][0] += 1;
        }
        product(x, y, 1);
        double sum = 0;
        for (int i : a) {
            sum += y[i][0];
        }
        return sum;
    }

    /**
     * One entry of K, by the trees directly: for tests and small sets, not for
     * products.
     */
    public double affinity(int i, int j) {
        double sum = 0;
        for (int t = 0; t < tree.length; t++) {
            SetVisitor.Reading r = tree[t];
            int s = 0;
            while (!r.isLeaf(s) && r.goesLeft(s, point[i]) == r.goesLeft(s, point[j])) {
                s = r.goesLeft(s, point[i]) ? r.left(s) : r.right(s);
            }
            sum += phi[t][s];
        }
        return sum / Math.max(1, tree.length);
    }
}
