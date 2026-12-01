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

import java.util.Arrays;

/**
 * A random cut tree whose leaves are contexts: it keeps, at every internal
 * node, the sum over the leaves below it of the columns a caller assigns to a
 * stored point, each leaf counted by its mass, and the total mass of the leaves
 * that have columns (the references), kept at the tree's own nodes as one
 * contiguous slice per node. An insertion or a deletion recomputes the nodes on
 * the point's path, as the center of mass is kept; a point whose columns change
 * (a context that matures) is announced with {@link #refresh(int)}, which
 * recomputes its path. A leaf's sums are read from its point when asked; the
 * affinity of a node is left to the reader, which has the node's box on its
 * walk.
 *
 * <p>
 * The columns are those of the stored point, read by point index, not by
 * sequence index: the tree needs no sequence indexes, and the sampler keeps
 * none. A leaf of mass m (a point seen m times among the tree's sample) counts
 * m times with the columns of its point, the oldest copy; with a
 * {@link org.streamingalgorithms.randomcutforest.store.ContextStore} those are
 * the continuation and the energies of that copy.
 *
 * <p>
 * The tree changes nothing else: its cuts, its boxes and its random stream are
 * those of {@link RandomCutTree}. Without columns it is a RandomCutTree.
 * Updates are single threaded, as for every tree; the reads here take the
 * tree's own scratch and are not for concurrent callers.
 */
public class ContextTree extends RandomCutTree {

    /**
     * Fills a zeroed scratch vector with the columns of a stored point. Returns
     * false when the point is not a reference.
     */
    public interface Columns {
        boolean fill(int pointIndex, double[] into);
    }

    /**
     * Hears a leaf: its point index, its mass and its point, in the store's space.
     */
    public interface LeafSink {
        void accept(int pointIndex, int mass, float[] point);
    }

    /** A leaf, by its point index and mass, without its point. */
    public interface LeafIndexSink {
        void accept(int pointIndex, int mass);
    }

    private Columns columnsOf;
    private int columns;
    // at each internal node, one contiguous slice of columns + 1 doubles: the
    // sums of the columns of the references below, then their mass; the slice of
    // node n starts at n * (columns + 1)
    private double[] values;
    // one leaf's columns, read from its point
    private double[] leafColumns;
    private final int[] path;
    private final int[] stack;
    private final float[] pointScratch;
    private final ArrayBox rootBox;

    protected ContextTree(Builder builder) {
        super(builder);
        path = new int[numberOfLeaves + 1];
        stack = new int[2 * numberOfLeaves + 1];
        pointScratch = new float[pointStoreView.getDimensions()];
        rootBox = new ArrayBox(dimension);
    }

    /**
     * Attaches the columns and computes the sums of the whole tree once; from then
     * on they are kept.
     *
     * @param columns   the number of columns per reference
     * @param columnsOf the columns of each stored point
     */
    public void setColumns(int columns, Columns columnsOf) {
        checkArgument(columns > 0, "columns must be positive");
        checkNotNull(columnsOf, "columns must not be null");
        this.columns = columns;
        this.columnsOf = columnsOf;
        values = new double[Math.max(1, numberOfLeaves - 1) * (columns + 1)];
        leafColumns = new double[columns];
        recomputeAll();
    }

    public int getColumns() {
        return columns;
    }

    public boolean hasColumns() {
        return columnsOf != null;
    }

    @Override
    public Integer addPoint(Integer pointIndex, long sequenceIndex, UpdateHelper<Integer> helper) {
        Integer stored = super.addPoint(pointIndex, sequenceIndex, helper);
        if (columnsOf != null) {
            refreshPath(stored);
        }
        return stored;
    }

    @Override
    public Integer deletePoint(Integer pointIndex, long sequenceIndex, UpdateHelper helper) {
        // the point is read before the store may release it
        if (columnsOf != null) {
            pointStoreView.getNumericVectorInto(pointIndex, pointScratch);
        }
        Integer removed = super.deletePoint(pointIndex, sequenceIndex, helper);
        if (columnsOf != null && root != NodeStore.Null) {
            refreshPathOf(projectToTree(pointScratch));
        }
        return removed;
    }

    /**
     * Hands every leaf to the sink, in no order, with its point read into the given
     * array; reads only.
     */
    public void forEachLeaf(float[] point, LeafSink sink) {
        if (root == NodeStore.Null) {
            return;
        }
        int top = 0;
        stack[top++] = root;
        while (top > 0) {
            int node = stack[--top];
            if (isLeaf(node)) {
                int pointIndex = getPointIndex(node);
                pointStoreView.getNumericVectorInto(pointIndex, point);
                sink.accept(pointIndex, getLeafMass(node), point);
            } else {
                stack[top++] = nodeStore.getLeftIndex(node);
                stack[top++] = nodeStore.getRightIndex(node);
            }
        }
    }

    /**
     * Hands every leaf to the sink, in the order of forEachLeaf, by its point index
     * and mass; reads only, and reads no point.
     */
    public void forEachLeafIndex(LeafIndexSink sink) {
        if (root == NodeStore.Null) {
            return;
        }
        int top = 0;
        stack[top++] = root;
        while (top > 0) {
            int node = stack[--top];
            if (isLeaf(node)) {
                sink.accept(getPointIndex(node), getLeafMass(node));
            } else {
                stack[top++] = nodeStore.getLeftIndex(node);
                stack[top++] = nodeStore.getRightIndex(node);
            }
        }
    }

    /**
     * The leaf the point reaches along its path, as an insertion would follow it;
     * {@link NodeStore#Null} for an empty tree.
     */
    public int pathLeaf(float[] point) {
        if (root == NodeStore.Null) {
            return NodeStore.Null;
        }
        int depth = nodeStore.getPathInto(root, projectToTree(point), path);
        return path[depth - 1];
    }

    /** The point index of a leaf. */
    public int leafPoint(int leaf) {
        return getPointIndex(leaf);
    }

    /** The mass of a leaf: the copies of its point in the tree's sample. */
    public int leafMass(int leaf) {
        return getLeafMass(leaf);
    }

    /**
     * The columns of this stored point may have changed; a point this tree does not
     * hold is ignored.
     */
    public void refresh(int pointIndex) {
        if (columnsOf == null || root == NodeStore.Null) {
            return;
        }
        pointStoreView.getNumericVectorInto(pointIndex, pointScratch);
        int depth = nodeStore.getPathInto(root, projectToTree(pointScratch), path);
        int leaf = path[depth - 1];
        if (isLeaf(leaf) && getPointIndex(leaf) == pointIndex) {
            for (int i = depth - 1; i >= 0; i--) {
                if (isInternal(path[i])) {
                    recompute(path[i]);
                }
            }
        }
    }

    /** Recomputes the sums of the whole tree, as when the columns were attached. */
    public void refreshAll() {
        if (columnsOf != null) {
            recomputeAll();
        }
    }

    private void refreshPath(int pointIndex) {
        pointStoreView.getNumericVectorInto(pointIndex, pointScratch);
        refreshPathOf(projectToTree(pointScratch));
    }

    // the internal nodes on the point's path, bottom up
    private void refreshPathOf(float[] point) {
        if (root == NodeStore.Null) {
            return;
        }
        int depth = nodeStore.getPathInto(root, point, path);
        for (int i = depth - 1; i >= 0; i--) {
            if (isInternal(path[i])) {
                recompute(path[i]);
            }
        }
    }

    private void recomputeAll() {
        if (root == NodeStore.Null || !isInternal(root)) {
            return;
        }
        // children before parents: visit, then recompute in reverse order of visits
        int[] order = new int[numberOfLeaves - 1];
        int n = 0;
        order[n++] = root;
        for (int i = 0; i < n; i++) {
            int v = order[i];
            int l = nodeStore.getLeftIndex(v);
            int r = nodeStore.getRightIndex(v);
            if (isInternal(l)) {
                order[n++] = l;
            }
            if (isInternal(r)) {
                order[n++] = r;
            }
        }
        for (int i = n - 1; i >= 0; i--) {
            recompute(order[i]);
        }
    }

    // one internal node's slice from its children's: the left child's slice, then
    // the right child's added, each read once from start to end. A child that is
    // an internal node is its own slice of values; a leaf is its point's columns
    // times its mass, read once into leafColumns
    private void recompute(int node) {
        final int w = columns + 1;
        final int base = node * w;
        setChild(nodeStore.getLeftIndex(node), base);
        addChild(nodeStore.getRightIndex(node), base);
    }

    private void setChild(int child, int base) {
        final double[] v = values;
        final int w = columns + 1;
        if (isInternal(child)) {
            final int from = child * w;
            for (int c = 0; c < w; c++) {
                v[base + c] = 0.0 + v[from + c];
            }
            return;
        }
        Arrays.fill(leafColumns, 0.0);
        if (!columnsOf.fill(getPointIndex(child), leafColumns)) {
            Arrays.fill(v, base, base + w, 0.0);
            return;
        }
        final double[] x = leafColumns;
        final int mass = getLeafMass(child);
        final double f = mass;
        for (int c = 0; c < columns; c++) {
            v[base + c] = 0.0 + f * x[c];
        }
        v[base + columns] = mass;
    }

    private void addChild(int child, int base) {
        final double[] v = values;
        final int w = columns + 1;
        if (isInternal(child)) {
            final int from = child * w;
            for (int c = 0; c < w; c++) {
                v[base + c] += v[from + c];
            }
            return;
        }
        Arrays.fill(leafColumns, 0.0);
        if (!columnsOf.fill(getPointIndex(child), leafColumns)) {
            return;
        }
        final double[] x = leafColumns;
        final int mass = getLeafMass(child);
        final double f = mass;
        for (int c = 0; c < columns; c++) {
            v[base + c] += f * x[c];
        }
        v[base + columns] += mass;
    }

    // ------------------------------------------------------------------
    // reading, for a walk that follows the tree from its root
    // ------------------------------------------------------------------

    /** The root node, or {@link NodeStore#Null} for an empty tree. */
    public int rootNode() {
        return root;
    }

    public boolean isLeafNode(int node) {
        return isLeaf(node);
    }

    public int leftChild(int node) {
        return nodeStore.getLeftIndex(node);
    }

    public int rightChild(int node) {
        return nodeStore.getRightIndex(node);
    }

    /** Whether the point goes to the left child of an internal node. */
    public boolean goesLeft(int node, float[] point) {
        return nodeStore.leftOf(node, point);
    }

    /**
     * Whether some reference lies below an internal node; a leaf answers true and
     * its sums tell.
     */
    public boolean hasReferences(int node) {
        return !isInternal(node) || values[node * (columns + 1) + columns] > 0;
    }

    /**
     * Adds factor times the sums of the references below a node into row.
     *
     * @param work the reader's scratch, of {@link #getColumns()} entries
     */
    public void addSums(int node, double factor, double[] row, double[] work) {
        checkState(columnsOf != null, "no columns attached");
        if (isInternal(node)) {
            int base = node * (columns + 1);
            for (int c = 0; c < columns; c++) {
                row[c] += factor * values[base + c];
            }
            return;
        }
        // a leaf from its point, the factor with its mass first, as the sums were kept
        Arrays.fill(work, 0.0);
        if (!columnsOf.fill(getPointIndex(node), work)) {
            return;
        }
        double f = factor * getLeafMass(node);
        for (int c = 0; c < columns; c++) {
            row[c] += f * work[c];
        }
    }

    /**
     * The sum of the widths of the root's box, from the box cache when the root is
     * cached; 0 for an empty tree. Not for concurrent callers.
     */
    public double rootRange() {
        if (root == NodeStore.Null || isLeaf(root)) {
            return 0;
        }
        fillArrayBox(root, rootBox);
        return rootBox.getRangeSum();
    }

    public static class Builder extends RandomCutTree.Builder<Builder> {
        @Override
        public ContextTree build() {
            return new ContextTree(this);
        }
    }

    public static Builder builder() {
        return new Builder();
    }
}