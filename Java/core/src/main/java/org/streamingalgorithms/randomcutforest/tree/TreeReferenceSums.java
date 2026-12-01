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

package org.streamingalgorithms.randomcutforest.tree;

import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;
import static org.streamingalgorithms.randomcutforest.CommonUtils.checkNotNull;
import static org.streamingalgorithms.randomcutforest.CommonUtils.checkState;
import static org.streamingalgorithms.randomcutforest.tree.NodeStore.Null;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import org.streamingalgorithms.randomcutforest.RandomCutForest;
import org.streamingalgorithms.randomcutforest.executor.SamplerPlusTree;
import org.streamingalgorithms.randomcutforest.interpolation.ReferenceSums;

/**
 * The {@link ReferenceSums} of a forest whose reference set, in each tree, is
 * that tree's own sample: every stored copy of a point is a reference, weighted
 * by columns a caller supplies for its sequence index, and a copy the caller
 * gives no columns for is not a reference. The slots of a tree are its nodes,
 * root first; the affinity of two points that part at a node is exp(-R(box)/h),
 * with R the sum of the widths of the node's box.
 *
 * <p>
 * The sums are of one snapshot: the forest must not be updated between building
 * them and reading rows with them. The trees must keep sequence indexes
 * (storeSequenceIndexesEnabled). A build visits every node of every tree once
 * and reads every stored point once.
 */
public final class TreeReferenceSums {

    /** The weights of one stored copy, by its sequence index. */
    public interface Columns {
        /**
         * Writes the columns of the copy with this sequence index into the array.
         *
         * @return false if the copy is not a reference
         */
        boolean fill(long sequenceIndex, double[] into);
    }

    private TreeReferenceSums() {
    }

    /** The random cut trees of a forest, in the order of its components. */
    public static List<RandomCutTree> trees(RandomCutForest forest) {
        checkNotNull(forest, "forest must not be null");
        List<RandomCutTree> trees = new ArrayList<>();
        for (Object component : forest.getComponents()) {
            if (component instanceof SamplerPlusTree) {
                Object tree = ((SamplerPlusTree<?, ?>) component).getTree();
                if (tree instanceof RandomCutTree) {
                    trees.add((RandomCutTree) tree);
                }
            }
        }
        return trees;
    }

    /**
     * The median, over the nonempty trees, of the sum of the widths of the root's
     * box: the scale from which a bandwidth is usually taken as a fraction.
     */
    public static double medianRootRange(RandomCutForest forest) {
        List<RandomCutTree> trees = trees(forest);
        double[] range = new double[trees.size()];
        int n = 0;
        for (RandomCutTree tree : trees) {
            if (tree.getMass() > 0 && tree.root != Null) {
                range[n++] = rangeOf(tree, tree.root);
            }
        }
        if (n == 0) {
            return 0;
        }
        Arrays.sort(range, 0, n);
        return (n % 2 == 1) ? range[n / 2] : 0.5 * (range[n / 2 - 1] + range[n / 2]);
    }

    private static double rangeOf(RandomCutTree tree, int node) {
        float[] min = new float[tree.dimension];
        float[] max = new float[tree.dimension];
        Arrays.fill(min, Float.MAX_VALUE);
        Arrays.fill(max, -Float.MAX_VALUE);
        int[] stack = new int[64];
        int top = 0;
        stack[top++] = node;
        while (top > 0) {
            int v = stack[--top];
            if (tree.nodeStore.isLeaf(v)) {
                float[] point = tree.pointStoreView.getNumericVector(tree.getPointIndex(v));
                for (int k = 0; k < point.length; k++) {
                    min[k] = Math.min(min[k], point[k]);
                    max[k] = Math.max(max[k], point[k]);
                }
            } else {
                if (top + 2 > stack.length) {
                    stack = Arrays.copyOf(stack, 2 * stack.length);
                }
                stack[top++] = tree.nodeStore.getLeftIndex(v);
                stack[top++] = tree.nodeStore.getRightIndex(v);
            }
        }
        double r = 0;
        for (int k = 0; k < min.length; k++) {
            r += (double) max[k] - min[k];
        }
        return r;
    }

    /**
     * Builds the sums of the current snapshot of the forest.
     *
     * @param forest    the forest; not updated until the sums are no longer read
     * @param columns   the number of columns per reference
     * @param h         the scale of the affinity
     * @param insertion true to read rows as an insertion would place the query,
     *                  false to route it
     * @param columnsOf the columns of each stored copy
     * @return the sums, to be read by an EscapeVisitor walk of the same forest
     */
    public static ReferenceSums build(RandomCutForest forest, int columns, double h, boolean insertion,
            Columns columnsOf) {
        checkArgument(columns > 0, "columns must be positive");
        checkArgument(h > 0, "the scale must be positive");
        checkNotNull(columnsOf, "columns must not be null");
        List<RandomCutTree> trees = trees(forest);
        int n = trees.size();
        ITree<?, ?>[] treeArray = new ITree<?, ?>[n];
        SetVisitor.Reading[] reading = new SetVisitor.Reading[n];
        int[][] node = new int[n][];
        double[][] phi = new double[n][];
        double[][] sums = new double[n][];
        double[] scratch = new double[columns];
        for (int t = 0; t < n; t++) {
            RandomCutTree tree = trees.get(t);
            treeArray[t] = tree;
            checkState(tree.storeSequenceIndexesEnabled, "the trees must store sequence indexes");
            reading[t] = new SetVisitor.Reading();
            buildTree(tree, t, columns, h, columnsOf, scratch, reading[t], node, phi, sums);
        }
        return new ReferenceSums(columns, h, insertion, treeArray, reading, node, phi, sums);
    }

    /**
     * The sums of one tree: at a leaf, the columns of its stored copies and how
     * many have columns; above, the children's. Values: the columns, then the
     * count.
     */
    private static final class CopySums extends SetVisitor.Sums {
        final RandomCutTree tree;
        final int columns;
        final Columns columnsOf;
        final double[] scratch;

        CopySums(RandomCutTree tree, int columns, Columns columnsOf, double[] scratch) {
            this.tree = tree;
            this.columns = columns;
            this.columnsOf = columnsOf;
            this.scratch = scratch;
        }

        @Override
        public int width() {
            return columns + 1;
        }

        @Override
        protected void leaf(SetVisitor.Node leaf, double[] values, int offset) {
            List<Long> copies = tree.getSequenceList(leaf.pointIndex());
            if (copies != null) {
                for (Long sequence : copies) {
                    Arrays.fill(scratch, 0);
                    if (columnsOf.fill(sequence, scratch)) {
                        for (int c = 0; c < columns; c++) {
                            values[offset + c] += scratch[c];
                        }
                        values[offset + columns]++;
                    }
                }
            }
        }
    }

    // one tree: its slots and their sums read by CopySums, the affinities of the
    // boxes
    private static void buildTree(RandomCutTree tree, int t, int columns, double h, Columns columnsOf, double[] scratch,
            SetVisitor.Reading reading, int[][] node, double[][] phi, double[][] sums) {
        if (tree.getMass() == 0 || tree.root == Null) {
            reading.ensureSlots(1, tree.dimension);
            reading.count = 1;
            reading.left[0] = reading.right[0] = reading.parent[0] = -1;
            node[t] = new int[] { -1 };
            phi[t] = new double[] { 1 };
            sums[t] = new double[columns];
            return;
        }
        tree.readSet(null, 0, new CopySums(tree, columns, columnsOf, scratch), reading);
        int slots = reading.getCount(), width = columns + 1;
        double[] values = reading.getValues();
        int[] referenceNode = new int[slots];
        double[] sum = new double[slots * columns];
        double[] slotPhi = new double[slots];
        for (int s = 0; s < slots; s++) {
            System.arraycopy(values, s * width, sum, s * columns, columns);
            referenceNode[s] = (values[s * width + columns] > 0) ? s : -1;
            slotPhi[s] = reading.isLeaf(s) ? 1 : Math.exp(-reading.range(s) / h);
        }
        node[t] = referenceNode;
        phi[t] = slotPhi;
        sums[t] = sum;
    }
}
