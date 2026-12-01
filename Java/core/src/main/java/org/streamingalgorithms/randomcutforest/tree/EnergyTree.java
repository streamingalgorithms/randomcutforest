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
import java.util.List;

import it.unimi.dsi.fastutil.longs.Long2IntOpenHashMap;
import it.unimi.dsi.fastutil.longs.LongIterator;

/**
 * A random cut tree that keeps, at every internal node, the sum over the
 * reference copies below it of the columns a caller assigns to a copy by its
 * sequence index, and their number. These are the sums
 * {@link TreeReferenceSums} builds from a snapshot, kept current instead: an
 * insertion or a deletion recomputes the nodes on the point's path, as the
 * center of mass is kept, and a copy whose columns change (a mark that matures,
 * a mark that leaves the caller's window) is announced with
 * {@link #refresh(long)}, which recomputes its path. A leaf's sums are read
 * from its copies when asked; the affinity of a node is left to the reader,
 * which has the node's box on its walk.
 *
 * <p>
 * The tree changes nothing else: its cuts, its boxes and its random stream are
 * those of {@link RandomCutTree}. Without columns it is a RandomCutTree.
 * Updates are single threaded, as for every tree; reads take the reader's own
 * scratch and may run concurrently with each other, not with an update.
 */
public class EnergyTree extends RandomCutTree {

    private TreeReferenceSums.Columns columnsOf;
    private int columns;
    private double[] sum; // internal node * columns + c
    private int[] count; // references below each internal node
    private final Long2IntOpenHashMap pointOfSequence;
    // update scratch: updates are single threaded
    private double[] scratch;
    private final int[] path;
    private final float[] pointScratch;
    private final ArrayBox rootBox;

    protected EnergyTree(Builder builder) {
        super(builder);
        checkArgument(storeSequenceIndexesEnabled, "an energy tree keeps sequence indexes");
        pointOfSequence = new Long2IntOpenHashMap();
        pointOfSequence.defaultReturnValue(-1);
        path = new int[numberOfLeaves + 1];
        pointScratch = new float[pointStoreView.getDimensions()];
        rootBox = new ArrayBox(dimension);
    }

    /**
     * Attaches the columns and computes the sums of the whole tree once; from then
     * on they are kept.
     *
     * @param columns   the number of columns per reference
     * @param columnsOf the columns of each stored copy, by sequence index; false
     *                  when the copy is not a reference
     */
    public void setColumns(int columns, TreeReferenceSums.Columns columnsOf) {
        checkArgument(columns > 0, "columns must be positive");
        checkNotNull(columnsOf, "columns must not be null");
        this.columns = columns;
        this.columnsOf = columnsOf;
        sum = new double[(numberOfLeaves - 1) * columns];
        count = new int[numberOfLeaves - 1];
        scratch = new double[columns];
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
        pointOfSequence.put(sequenceIndex, (int) stored);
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
        pointOfSequence.remove(sequenceIndex);
        if (columnsOf != null && root != NodeStore.Null) {
            refreshPathOf(projectToTree(pointScratch));
        }
        return removed;
    }

    /**
     * Hears a stored copy: its sequence index and its point, in the store's space.
     */
    public interface CopySink {
        void accept(long sequenceIndex, float[] point);
    }

    /**
     * Hands every copy this tree stores to the sink, in no order, with its point
     * read into the given array; reads only.
     */
    public void forEachCopy(float[] point, CopySink sink) {
        LongIterator sequences = pointOfSequence.keySet().iterator();
        while (sequences.hasNext()) {
            long sequence = sequences.nextLong();
            pointStoreView.getNumericVectorInto(pointOfSequence.get(sequence), point);
            sink.accept(sequence, point);
        }
    }

    /**
     * The columns of the copy with this sequence index may have changed; a copy
     * this tree does not hold is ignored.
     */
    public void refresh(long sequenceIndex) {
        if (columnsOf == null) {
            return;
        }
        int pointIndex = pointOfSequence.get(sequenceIndex);
        if (pointIndex >= 0) {
            refreshPath(pointIndex);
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

    private void recompute(int node) {
        int base = node * columns;
        Arrays.fill(sum, base, base + columns, 0.0);
        count[node] = addChild(nodeStore.getLeftIndex(node), 1.0, sum, base, scratch)
                + addChild(nodeStore.getRightIndex(node), 1.0, sum, base, scratch);
    }

    // adds factor times the sums of a child into into[offset..), returns its count
    private int addChild(int child, double factor, double[] into, int offset, double[] work) {
        if (isInternal(child)) {
            int base = child * columns;
            for (int c = 0; c < columns; c++) {
                into[offset + c] += factor * sum[base + c];
            }
            return count[child];
        }
        return addLeaf(getPointIndex(child), factor, into, offset, work);
    }

    private int addLeaf(int pointIndex, double factor, double[] into, int offset, double[] work) {
        List<Long> copies = getSequenceList(pointIndex);
        if (copies == null) {
            return 0;
        }
        int n = 0;
        for (int i = 0; i < copies.size(); i++) {
            Arrays.fill(work, 0.0);
            if (columnsOf.fill(copies.get(i), work)) {
                for (int c = 0; c < columns; c++) {
                    into[offset + c] += factor * work[c];
                }
                n++;
            }
        }
        return n;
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
     * Whether some reference copy lies below an internal node; a leaf answers true
     * and its sums tell.
     */
    public boolean hasReferences(int node) {
        return !isInternal(node) || count[node] > 0;
    }

    /**
     * Adds factor times the sums of the references below a node into row.
     *
     * @param work the reader's scratch, of {@link #getColumns()} entries
     */
    public void addSums(int node, double factor, double[] row, double[] work) {
        checkState(columnsOf != null, "no columns attached");
        addChild(node, factor, row, 0, work);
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
        public EnergyTree build() {
            return new EnergyTree(this);
        }
    }

    public static Builder builder() {
        return new Builder();
    }
}