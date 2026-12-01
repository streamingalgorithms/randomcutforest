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
 *
 * This file is substantially modified from the file which had the following notice.
 *
 * Copyright 2020 Amazon.com, Inc. or its affiliates. All Rights Reserved.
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

import static java.lang.Math.*;
import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;
import static org.streamingalgorithms.randomcutforest.CommonUtils.checkNotNull;
import static org.streamingalgorithms.randomcutforest.CommonUtils.checkState;
import static org.streamingalgorithms.randomcutforest.sampler.CompactSampler.SEQUENCE_INDEX_NA;
import static org.streamingalgorithms.randomcutforest.tree.NodeStore.DEFAULT_STORE_PARENT;
import static org.streamingalgorithms.randomcutforest.tree.NodeStore.Null;
import static org.streamingalgorithms.randomcutforest.tree.VectorSupport.gapAttribution;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Optional;
import java.util.Random;

import org.streamingalgorithms.randomcutforest.*;
import org.streamingalgorithms.randomcutforest.config.Config;
import org.streamingalgorithms.randomcutforest.store.IPointStoreView;

import it.unimi.dsi.fastutil.ints.Int2IntOpenHashMap;
import lombok.Getter;

/**
 *
 * The offsets are encoded as follows: an offset greater or equal maxSize
 * corresponds to a leaf node of offset (offset - maxSize) otherwise the offset
 * corresponds to an internal node
 *
 */
public class RandomCutTree implements ITree<Integer, float[]> {

    /**
     * The index value used to represent the absence of a node. For example, when
     * the tree is created the root node index will be NULL. After a point is added
     * and a root node is created, the root node's parent will be NULL, and so on.
     */

    private Random testRandom;
    @Getter
    protected boolean storeSequenceIndexesEnabled;
    @Getter
    protected boolean centerOfMassEnabled;
    @Getter
    private long randomSeed;
    protected int root;
    protected IPointStoreView<float[]> pointStoreView;
    @Getter
    protected int numberOfLeaves;
    @Getter
    protected NodeStore nodeStore;
    @Getter
    protected double boundingBoxCacheFraction;
    @Getter
    protected int outputAfter;
    @Getter
    protected int dimension;
    protected final Int2IntOpenHashMap leafMass;
    protected double[] rangeSumData;
    protected float[] boundingBoxData;
    protected float[] pointSum;
    protected HashMap<Integer, List<Long>> sequenceMap;
    protected int basicCache;
    protected int limit;
    protected boolean multiRead;
    public static int MAX_BASIC_CACHE = Long.SIZE;

    // the following is a separation oracle that takes a bounding box and generates
    // a cut
    @FunctionalInterface
    public interface SeparationOracle {
        double computeGap(IBoundingBoxView box, double[] target);
    }

    protected RandomCutTree(Builder<?> builder) {
        pointStoreView = builder.pointStoreView;
        numberOfLeaves = builder.capacity;
        randomSeed = builder.randomSeed;
        testRandom = builder.random;
        outputAfter = builder.outputAfter.orElse(max(1, numberOfLeaves / 4));
        dimension = (builder.dimension != 0) ? builder.dimension : pointStoreView.getDimensions();
        nodeStore = (builder.nodeStore != null) ? builder.nodeStore
                : NodeStore.nodeStore(numberOfLeaves - 1, dimension, pointStoreView.getCapacity() + numberOfLeaves - 1L,
                        builder.storeParent, builder.storeCutDimensionProbability);

        this.boundingBoxCacheFraction = builder.boundingBoxCacheFraction;
        this.storeSequenceIndexesEnabled = builder.storeSequenceIndexesEnabled;
        this.centerOfMassEnabled = builder.centerOfMassEnabled;
        this.root = builder.root;
        leafMass = new Int2IntOpenHashMap();
        leafMass.defaultReturnValue(0);
        if (this.centerOfMassEnabled) {
            pointSum = new float[(numberOfLeaves - 1) * dimension];
        }
        if (this.storeSequenceIndexesEnabled) {
            sequenceMap = new HashMap<>();
        }
        resizeCache(boundingBoxCacheFraction);
    }

    @Override
    public <T> void setConfig(String name, T value, Class<T> clazz) {
        if (Config.BOUNDING_BOX_CACHE_FRACTION.equals(name)) {
            checkArgument(Double.class.isAssignableFrom(clazz), () -> "Setting " + name + " must be a double value");
            setBoundingBoxCacheFraction((Double) value);
        } else if (Config.MULTI_READ.equals(name)) {
            checkArgument(Boolean.class.isAssignableFrom(clazz), () -> "Setting " + name + " must be a boolean value");
            multiRead = (Boolean) value;
        } else {
            throw new IllegalArgumentException("Unsupported configuration setting: " + name);
        }
    }

    @Override
    public <T> T getConfig(String name, Class<T> clazz) {
        checkNotNull(clazz, "clazz must not be null");
        if (Config.BOUNDING_BOX_CACHE_FRACTION.equals(name)) {
            checkArgument(clazz.isAssignableFrom(Double.class),
                    () -> String.format("Setting '%s' must be a double value", name));
            return clazz.cast(boundingBoxCacheFraction);
        } else {
            throw new IllegalArgumentException("Unsupported configuration setting: " + name);
        }
    }

    // dynamically change the fraction of the new nodes which caches their bounding
    // boxes. However in prior releases, it was not made explicit that any value
    // other
    // than 0 or 1 would have changed state (i.e., writes, the essence of caching!)
    // 0 would mean less space usage, but slower throughput
    // 1 would imply larger space but better throughput
    // Note that switching the values is also a change of state
    // These two values {0,1} should not change state
    // We recommend considering 0.001 that provides a minimal data dependent
    // caching (which is one of the reasons for caching) and yet uses little space
    public void setBoundingBoxCacheFraction(double fraction) {
        checkArgument(0 <= fraction && fraction <= 1, "incorrect parameter");
        boundingBoxCacheFraction = fraction;
        resizeCache(fraction);
    }

    /**
     * SplitMix64 with the JDK's golden gamma -- bit-identical to
     * java.util.SplittableRandom(seed), which we cannot use directly because it
     * does not expose its internal state for serialization. See
     * RandomCutTreeRngTest#matchesSplittableRandom.
     *
     * It is possible to use more powerful RNG, however testability (reproducing
     * will be a challenge). If reproducibility is no longer an issue -- switch this
     * out
     */
    public static final long GOLDEN_GAMMA = 0x9E3779B97F4A7C15L;

    public static long mix64(long z) {
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        return z ^ (z >>> 31);
    }

    /**
     * Return a new {@link Cut}, which is chosen uniformly over the space of
     * possible cuts for a bounding box. Either the bounding box is non-trivial (not
     * a single point) or its union with a point has to be non-trivial -- otherwise
     * there is no cut. The point can be null, so that this single cut routine and
     * its logic can be used everywhere.
     *
     * @param factor between 0 and 1, (in infinite precision) indicates the cut
     * @param point  the point whose union is taken with the box (can be null)
     * @param box    A bounding box that we want to find a random cut for.
     * @param oracle A separation oracle; which can be null in which case we will
     *               use Max - Min in that coordinate, widened to double; the
     *               invariant must be that iff the float gap is non-zero then the
     *               gap computed must be non-zero (and nextAfter is defined)
     * @param output Cut corresponding to a random cut in the bounding box.
     */
    protected void randomCut(double factor, float[] point, ArrayBox box, double[] oracle, boolean union, Cut output) {
        checkArgument(box != null, "box cannot be null, can be a point");
        double range = 0.0;
        int dimension = box.getDimensions();
        if (union) {
            // point cannot be null
            // oracle has to be null -- because the oracle has no union
            for (int i = 0; i < dimension; i++) {
                range += max(point[i], box.values[i + box.offset])
                        + max(-point[i], box.values[i + box.offset + dimension]);
            }
        } else {
            if (oracle == null) {
                range = box.rangeSum;
            } else {
                checkArgument(oracle.length == dimension, "incorrect probability specification");
                for (int i = 0; i < dimension; i++) {
                    checkArgument(oracle[i] >= 0, "cannot be negative");
                    range += oracle[i];
                }
            }
        }

        checkArgument(range > 0, " the union is a single point or the box is inappropriate, box");

        double breakPoint = factor * range;

        for (int i = 0; i < dimension; i++) {
            double raw = box.values[i + box.offset] + box.values[i + box.offset + dimension];
            double gap = union
                    ? max(point[i], box.values[i + box.offset]) + max(-point[i], box.values[i + box.offset + dimension])
                    : (oracle != null) ? oracle[i] : raw;
            // the invariant we must maintain is that if the float values
            // are not the same then the gap must be non-zeor
            // double gap = maxValue - minValue;
            if (breakPoint <= gap && gap > 0) {
                float minValue = box.getMinValue(i);
                float maxValue = box.getMaxValue(i);
                if (union) {
                    minValue = min(minValue, point[i]);
                    maxValue = max(maxValue, point[i]);
                }
                double offset = (oracle == null) ? breakPoint : breakPoint / gap * raw;
                float cutValue = (float) (minValue + offset);

                // Random cuts have to take a value in the half-open interval [minValue,
                // maxValue) to ensure that a
                // Node has a valid left child and right child.
                if (cutValue >= maxValue) {
                    cutValue = Math.nextAfter((float) maxValue, minValue);
                }

                // the dimension was chosen with probability gap / range
                output.set(i, cutValue, gap / range);
                return;
            }
            breakPoint -= gap;
        }
        cleanup(factor, box, point, output);
    }

    /**
     * Cleanup fires for anomalous distributions -- it ignores all ranges and
     * performs a nontrivial cut in the first dimension it can cut in, starting
     * evenly from 0 or the box dimension-1
     *
     * @param factor random seed to control/reproduce behavior
     * @param box    the pathological box in question
     * @param point  can be null, non-null points are unioned
     * @param output the output cut
     */
    protected void cleanup(double factor, ArrayBox box, float[] point, Cut output) {

        // if we are here then factor is likely almost 1 and we have floating point
        // issues. we will randomize between the first and the last non-zero ranges
        // and choose the same cutValue as using nextAfter above -- we will use the
        // factor as a seed and not be optimizing this (either in execution or code)
        // to ensure easier debugging. this should be an anomaly - no pun intended.

        // this is an allocation, but this should be rare
        ArrayBox merged = (point != null) ? box.copy().addPoint(point) : box;
        Random rng = new Random((long) (factor * Long.MAX_VALUE / 2));
        if (rng.nextDouble() < 0.5) {
            for (int i = 0; i < merged.getDimensions(); i++) {
                float minValue = (float) merged.getMinValue(i);
                float maxValue = (float) merged.getMaxValue(i);
                if (maxValue > minValue) {
                    double cutValue = Math.nextAfter((float) maxValue, minValue);
                    output.set(i, cutValue);
                    return;
                }
            }
        } else {
            for (int i = merged.getDimensions() - 1; i >= 0; i--) {
                float minValue = (float) merged.getMinValue(i);
                float maxValue = (float) merged.getMaxValue(i);
                if (maxValue > minValue) {
                    double cutValue = Math.nextAfter((float) maxValue, minValue);
                    output.set(i, cutValue);
                    return;
                }
            }
        }

        // flag
        checkArgument(false, () -> "The break point did not lie inside the expected range; factor " + factor
                + ", point " + Arrays.toString(point) + " box " + box.toString());
    }

    // the following are just for testing and not to disturb the 100s of tests
    protected Cut randomCut(double factor, float[] point, BoundingBox box) {
        Cut output = new Cut(0, 0);
        randomCut(factor, point, new ArrayBox(box.minValues, box.maxValues), null, true, output);
        return output;
    }

    protected void randomCut(double factor, ArrayBox box, Cut output) {
        randomCut(factor, null, box, null, false, output);
    }

    /**
     * the following function adds a point to the tree
     *
     * @param pointIndex    the number corresponding to the point
     * @param sequenceIndex sequence index of the point
     * @return the value of the point index where the point was added; this is
     *         pointIndex if there are no duplicates; otherwise it is the value of
     *         the point being duplicated.
     */
    public Integer addPoint(Integer pointIndex, long sequenceIndex, UpdateHelper<Integer> helper) {
        checkState(!multiRead, "cannot update a tree while multiRead is enabled; disable multiRead before mutating");
        if (helper == null) {
            helper = new UpdateHelper<Integer>(dimension, numberOfLeaves);
        } else {
            helper.resize(numberOfLeaves); // should be a no-op
        }
        if (root == Null) {
            root = nodeStore.convertToLeaf(pointIndex);
            addLeaf(pointIndex, sequenceIndex);
            return pointIndex;
        }

        // updates are single threaded
        pointStoreView.getNumericVectorInto(pointIndex, helper.pointScratch);
        // the following is redundant, but left as a placeholder as
        // a starting place for any subsequent development
        float[] point = projectToTree(helper.pointScratch);
        int depth = nodeStore.getPathInto(root, point, helper.nodeScratch);
        int leafIdx = depth - 1;
        int leafNode = helper.nodeScratch[leafIdx];
        int leafPointIndex = getPointIndex(leafNode);

        if (pointStoreView.isEqual(leafPointIndex, helper.pointScratch)) {
            increaseLeafMass(leafNode);
            manageAncestorsAdd(leafIdx, helper.nodeScratch, point, true);
            addLeaf(leafPointIndex, sequenceIndex);
            return leafPointIndex;
        }
        pointStoreView.setAsSlice(leafPointIndex, helper.boxScratch.values, helper.boxScratch.offset);
        helper.boxScratch.rangeSum = 0;
        helper.updateBox.copyFrom(helper.boxScratch); // make a copy

        int savedIdx = leafIdx, savedDim = Integer.MAX_VALUE;
        float savedCutValue = 0f;
        float savedProbability = Float.NaN;

        long cursor = randomSeed;
        if (testRandom == null) {
            randomSeed = mix64(cursor += GOLDEN_GAMMA); // was: randomSeed = rng.nextLong()
        }
        /*
         * Random rng; if (testRandom == null) { rng = new Random(randomSeed);
         * randomSeed = rng.nextLong(); } else rng = testRandom;
         */
        int i = leafIdx;
        while (true) {
            double factor = (testRandom != null) ? testRandom.nextDouble()
                    : (mix64(cursor += GOLDEN_GAMMA) >>> 11) * 0x1.0p-53;
            // double factor = rng.nextDouble();
            randomCut(factor, point, helper.boxScratch, null, true, helper.cutScratch);
            int dim = helper.cutScratch.getDimension();
            float value = (float) helper.cutScratch.getValue();
            if ((point[dim] <= value && value < helper.boxScratch.getMinValue(dim))
                    || (point[dim] > value && value >= helper.boxScratch.getMaxValue(dim))) {
                savedCutValue = value;
                savedDim = dim;
                savedProbability = (float) helper.cutScratch.getDimensionProbability();
                savedIdx = i;
                helper.updateBox.copyFrom(helper.boxScratch);
                // discard prior (lower in the tree) update
            }
            if (helper.boxScratch.contains(point) || i == 0)
                break;
            growArrayBox(helper.boxScratch, pointStoreView,
                    nodeStore.getSibling(helper.nodeScratch[i], helper.nodeScratch[i - 1]));
            --i;
        }

        int savedNode = helper.nodeScratch[savedIdx];
        int savedParent = (savedIdx == 0) ? Null : helper.nodeScratch[savedIdx - 1];
        int childMassIfLeaf = isLeaf(savedNode) ? getLeafMass(savedNode) : 0;
        int mergedNode = nodeStore.addNode(savedParent, point, sequenceIndex, pointIndex, savedNode, childMassIfLeaf,
                savedDim, savedCutValue, savedProbability);
        addLeaf(pointIndex, sequenceIndex);
        int idx = translate(mergedNode);
        if (idx != Integer.MAX_VALUE) {
            copyArrayBoxToData(idx, helper.updateBox);
            rangeSumData[idx] = ArrayBox.addPointInPlace(boundingBoxData, 2 * idx * dimension, dimension, point, 0);
        }
        manageAncestorsAdd(savedIdx, helper.nodeScratch, point, false); // nodeScratch[0..savedIdx)
        if (pointSum != null)
            recomputePointSum(mergedNode);
        if (savedParent == Null)
            root = mergedNode;
        return pointIndex;

    }

    public void makeTree(int size, int[] indexList, int[] outputList, int[] pointList, long[] sequenceIndex,
            SeparationOracle oracle, long seed, double[] attributionScratch, UpdateHelper helper) {
        // this function allows a public call, which may be useful someday
        // that day is today ....
        if (size > 0 && size <= numberOfLeaves) {
            checkArgument(indexList.length <= size, "incorrect input buffer");
            checkArgument(outputList.length <= size, "incorrect output buffer");
            checkArgument(sequenceIndex == null || (pointList.length == sequenceIndex.length), "mismatched input");

            Random ring = new Random(seed);

            root = makeTreeInt(indexList, outputList, 0, size, pointList, 0, oracle, ring, attributionScratch, helper);
            // the cuts are specififed; now build tree
            // note the contents of the indexList will be permuted.
            for (int i = 0; i < size; i++) {
                long seq = (sequenceIndex != null) ? sequenceIndex[indexList[i]] : SEQUENCE_INDEX_NA;
                checkArgument(outputList[i] == addPointToPartialTree(pointList[indexList[i]], seq, helper),
                        "error in construction");
            }
            if (root != Null) {
                validateAndReconstruct(root, false, true, centerOfMassEnabled);
            }
        } else {
            root = Null;
        }
    }

    // the following takes an int[] chosen, which initially corresponds to entries
    // in pointlist
    // the function modifies the subarray [start,end), with the node position
    // firstFree
    // it uses thr scratch to perform a stable reordering;
    // at the end it returns that node position (internal or leaf) and reorders
    // chosen[]
    // the outputList is populated such that chosen[i] correponds to the inserted
    // point (which is revealed only after insertion)
    int makeTreeInt(int[] chosen, int[] output, int start, int end, int[] pointList, int firstFree,
            SeparationOracle vecBuild, Random ring, double[] attributionScratch, UpdateHelper helper) {

        if (end - start == 0)
            return Null;
        pointStoreView.getNumericVectorInto(pointList[chosen[start]], helper.pointScratch);
        helper.boxScratch.fromPoint(helper.pointScratch);

        // output is not written yet
        for (int i = start + 1; i < end; i++) {
            output[i] = pointList[chosen[i]];

        }
        helper.boxScratch.rangeSum = pointStoreView.addToSlice(helper.boxScratch.values, 0, output, start + 1, end);
        // pointStoreView.getNumericVectorInto(pointList[chosen[i]],
        // helper.pointScratch);
        // helper.boxScratch.addPoint(helper.pointScratch);
        // we will overwrite output now
        if (helper.boxScratch.getRangeSum() <= 0) {
            int rep = pointList[chosen[start]];
            // all of these points are now the same as rep
            // note chosen is not changed,
            for (int i = start; i < end; i++) {
                output[i] = rep;
            }
            return rep + nodeStore.getCapacity() + 1;
        }

        double factor = ring.nextDouble();
        if (vecBuild != null) {
            vecBuild.computeGap(helper.boxScratch, attributionScratch);
            randomCut(factor, null, helper.boxScratch, attributionScratch, false, helper.cutScratch);
        } else {
            randomCut(factor, null, helper.boxScratch, null, false, helper.cutScratch); // box-range path
        }

        float cutValue = (float) helper.cutScratch.getValue();
        int cutDimension = helper.cutScratch.getDimension();
        float cutProbability = (float) helper.cutScratch.getDimensionProbability();

        // stable in-place partition of [start, end):
        // lefts compacted into [start, mid); rights buffered in order, then written
        // into [mid, end)
        int write = start;
        int r = 0;
        for (int j = start; j < end; j++) {
            int v = chosen[j];
            if (pointStoreView.leftOf(pointList[v], cutValue, cutDimension)) {
                chosen[write++] = v;
            } else {
                helper.nodeScratch[r++] = v;
            }
        }
        int mid = write;
        for (int k = 0; k < r; k++) {
            chosen[mid + k] = helper.nodeScratch[k];
        }
        // scratch is no longer useful
        int idx = translate(firstFree);
        if (idx != Integer.MAX_VALUE) {
            copyArrayBoxToData(idx, helper.boxScratch);
        }
        // box and cut can be resued subsequently
        int leftCount = mid - start;
        int leftIndex = makeTreeInt(chosen, output, start, mid, pointList, firstFree + 1, vecBuild, ring,
                attributionScratch, helper);
        int rightIndex = makeTreeInt(chosen, output, mid, end, pointList, firstFree + leftCount, vecBuild, ring,
                attributionScratch, helper);
        nodeStore.addRecord(firstFree, min(leftIndex, numberOfLeaves - 1), min(rightIndex, numberOfLeaves - 1),
                cutValue, cutDimension, cutProbability);
        return firstFree;
    }

    // ------------------------------------------------------------------
    // a set read across the tree, by the recursion of makeTree
    // ------------------------------------------------------------------

    /**
     * Reads the tree, and a set of objects across it, by the recursion of makeTree,
     * into a {@link SetVisitor.Reading}. On the way down objects[0, size) is
     * partitioned in place and stably at every node by the visitor's side of its
     * cut, the left objects first, so the objects that reach a slot are contiguous,
     * those of a leaf in their order; on the way up every slot's box is the union
     * of its children's, a leaf's its point, and the visitor accepts the slot.
     * Every node is read, whether or not an object reaches it. With no visitor, the
     * tree alone is read. Single threaded, as every read of the tree.
     *
     * @param objects the caller's objects, permuted in place
     * @param size    the size of the set, objects[0, size); 0 without a visitor
     * @param visitor the sides and the values; may be null when size is 0
     * @param into    the reading to fill, reused; null for a new one
     * @return the reading
     */
    public SetVisitor.Reading readSet(int[] objects, int size, SetVisitor visitor, SetVisitor.Reading into) {
        checkArgument(size >= 0, "incorrect size");
        checkArgument(size == 0 || (visitor != null && objects != null && objects.length >= size),
                "a set needs its objects and a visitor");
        SetVisitor.Reading reading = (into != null) ? into : new SetVisitor.Reading();
        int width = (visitor == null) ? 0 : visitor.width();
        checkArgument(width >= 0, "incorrect width");
        int slots = 2 * numberOfLeaves + 1;
        reading.ensureSlots(slots, dimension);
        reading.ensureSet(slots, size, width);
        reading.objects = objects;
        if (root != Null) {
            float[] point = new float[pointStoreView.getDimensions()];
            readSlot(root, -1, 0, size, objects, visitor, reading, point);
        }
        return reading;
    }

    private int readSlot(int node, int parent, int from, int to, int[] objects, SetVisitor visitor,
            SetVisitor.Reading r, float[] point) {
        int s = r.count++;
        int d = r.dimension, w = r.width;
        r.node[s] = node;
        r.parent[s] = parent;
        r.start[s] = from;
        r.end[s] = to;
        if (isLeaf(node)) {
            int index = getPointIndex(node);
            r.left[s] = r.right[s] = -1;
            r.pointIndex[s] = index;
            r.mass[s] = getLeafMass(node);
            r.cutDimension[s] = -1;
            r.cutValue[s] = Float.NaN;
            pointStoreView.getNumericVectorInto(index, point);
            float[] p = projectToTree(point);
            System.arraycopy(p, 0, r.lower, s * d, d);
            System.arraycopy(p, 0, r.upper, s * d, d);
            r.range[s] = 0;
            visit(visitor, r, s, w);
            return s;
        }
        int dimension = nodeStore.getCutDimension(node);
        float cut = (float) nodeStore.getCutValue(node);
        r.cutDimension[s] = dimension;
        r.cutValue[s] = cut;
        // stable in-place partition of [from, to): lefts compacted into [from, mid);
        // rights buffered in order, then written into [mid, to), before going down
        int write = from;
        if (to > from) {
            int k = 0;
            for (int j = from; j < to; j++) {
                int v = objects[j];
                if (visitor.goesLeft(v, dimension, cut)) {
                    objects[write++] = v;
                } else {
                    r.scratch[k++] = v;
                }
            }
            System.arraycopy(r.scratch, 0, objects, write, k);
        }
        int a = readSlot(nodeStore.getLeftIndex(node), s, from, write, objects, visitor, r, point);
        int b = readSlot(nodeStore.getRightIndex(node), s, write, to, objects, visitor, r, point);
        r.left[s] = a;
        r.right[s] = b;
        r.pointIndex[s] = -1;
        r.mass[s] = nodeStore.getMass(node);
        double sum = 0;
        for (int j = 0; j < d; j++) {
            float lo = Math.min(r.lower[a * d + j], r.lower[b * d + j]);
            float hi = Math.max(r.upper[a * d + j], r.upper[b * d + j]);
            r.lower[s * d + j] = lo;
            r.upper[s * d + j] = hi;
            sum += (double) hi - lo;
        }
        r.range[s] = sum;
        visit(visitor, r, s, w);
        return s;
    }

    private static void visit(SetVisitor visitor, SetVisitor.Reading r, int s, int w) {
        if (visitor != null) {
            Arrays.fill(r.values, s * w, s * w + w, 0.0);
            r.showSlot(s);
            visitor.accept(r, r.values, s * w);
        }
    }

    private void manageAncestorsAdd(int count, int[] nodeScratch, float[] point, boolean boxesUnchanged) {
        boolean resolved = boxesUnchanged;
        for (int i = count - 1; i >= 0; i--) {
            int node = nodeScratch[i];
            nodeStore.increaseMassOfInternalNode(node);
            if (pointSum != null) {
                recomputePointSum(node);
            }
            if (!resolved) {
                resolved = growBoxOrResolve(node, point);
            }
        }
    }

    /**
     * Bottom-up box maintenance for an insertion. Children of index are already
     * current, so the only change to this subtree is the one new point: box_new =
     * box_old ∪ {point}.
     *
     * @return true iff box_old already contained point -- this box is unchanged,
     *         and by nesting so is every ancestor's, so the caller can stop doing
     *         box work.
     */
    private boolean growBoxOrResolve(int index, float[] point) {
        int idx = translate(index);
        if (idx == Integer.MAX_VALUE) {
            return false; // uncached: nothing to store, nothing proven
        }
        int base = 2 * idx * dimension;
        if (rangeSumData[idx] == 0.0) { // stale slot: contents are meaningless
            rangeSumData[idx] = buildInto(boundingBoxData, base, index, pointStoreView);
            return false; // rebuilt box trivially contains point; proves nothing above
        }
        if (containsPoint(base, point)) {
            return true;
        }
        rangeSumData[idx] = ArrayBox.addPointInPlace(boundingBoxData, base, dimension, point, 0);
        return false;
    }

    /** non-strict; values[0,d) are maxima, values[d,2d) are negated minima */
    private boolean containsPoint(int base, float[] point) {
        for (int i = 0; i < dimension; i++) {
            if (point[i] > boundingBoxData[base + i] || -point[i] > boundingBoxData[base + i + dimension]) {
                return false;
            }
        }
        return true;
    }

    /**
     * the following function is used to rebuild the tree structure. This function
     * does not create mass, auxiliary arrays, which should be performed using
     * validateAndReconstruct()
     *
     * @param pointIndex    index of point (in point store)
     * @param sequenceIndex sequence index (stored in sampler)
     */
    public int addPointToPartialTree(int pointIndex, long sequenceIndex, UpdateHelper<?> helper) {
        checkArgument(root != Null, " a null root is not a partial tree");

        // Single-threaded scratchpad reuse (Excellent for performance!)
        pointStoreView.getNumericVectorInto(pointIndex, helper.pointScratch);
        float[] point = projectToTree(helper.pointScratch);
        // checkArgument(point.length == dimension, () -> " incorrect projection at
        // index " + pointIndex);

        // --- ALLOCATION-FREE WALK ---
        int parentNode = Null;
        int leafNode = root;

        while (isInternal(leafNode)) {
            parentNode = leafNode;
            if (nodeStore.leftOf(leafNode, point)) {
                leafNode = nodeStore.getLeftIndex(leafNode);
            } else {
                leafNode = nodeStore.getRightIndex(leafNode);
            }
        }
        // -----------------------------

        if (!isLeaf(leafNode)) {
            if (parentNode == Null) {
                root = nodeStore.convertToLeaf(pointIndex);
            } else {
                nodeStore.assignInPartialTree(parentNode, point, nodeStore.convertToLeaf(pointIndex));
                addLeaf(pointIndex, sequenceIndex);
            }
            return pointIndex;
        }

        // Standard leaf insertion path
        int leafPointIndex = getPointIndex(leafNode);
        checkArgument(pointStoreView.isEqual(leafPointIndex, helper.pointScratch),
                () -> "incorrect state on adding " + pointIndex);

        increaseLeafMass(leafNode);
        addLeaf(leafPointIndex, sequenceIndex);
        return leafPointIndex;
    }

    public Integer deletePoint(Integer pointIndex, long sequenceIndex, UpdateHelper helper) {
        checkArgument(root != Null, " deleting from an empty tree");
        checkState(!multiRead, "cannot update a tree while multiRead is enabled; disable multiRead before mutating");
        if (helper == null) {
            helper = new UpdateHelper(dimension, numberOfLeaves);
        } else {
            helper.resize(numberOfLeaves); // should be a no-op
        }
        pointStoreView.getNumericVectorInto(pointIndex, helper.pointScratch);
        float[] point = projectToTree(helper.pointScratch);
        // --- PASS 1: descend, record ancestors, NO mutation ---
        int depth = 0;
        int current = root;
        while (!isLeaf(current)) {
            helper.nodeScratch[depth++] = current;
            current = nodeStore.leftOf(current, point) ? nodeStore.getLeftIndex(current)
                    : nodeStore.getRightIndex(current);
        }
        int leafNode = current;
        int leafPointIndex = getPointIndex(leafNode);
        if (leafPointIndex != pointIndex)
            throw new IllegalArgumentException(" deleting wrong node " + leafPointIndex + " instead of " + pointIndex);

        // ---- point of no return: validation passed, begin mutating ----
        removeLeaf(leafPointIndex, sequenceIndex);

        if (decreaseLeafMass(leafNode) != 0) {
            manageAncestors(depth, helper.nodeScratch, point, true); // duplicates remain: update all ancestors
            return leafPointIndex;
        }
        if (depth == 0) { // leaf was the root
            root = Null;
            return leafPointIndex;
        }

        int parent = helper.nodeScratch[depth - 1];
        int sibling = (nodeStore.getLeftIndex(parent) == leafNode) ? nodeStore.getRightIndex(parent)
                : nodeStore.getLeftIndex(parent);
        if (depth == 1) { // parent was the root
            root = sibling;
            nodeStore.detachAsRoot(sibling);
        } else {
            nodeStore.replaceParentBySibling(helper.nodeScratch[depth - 2], parent, leafNode);
        }

        nodeStore.deleteInternalNode(parent);
        if (pointSum != null) {
            invalidatePointSum(parent);
        }
        int idx = translate(parent);
        if (idx != Integer.MAX_VALUE) {
            rangeSumData[idx] = 0.0;
        }

        manageAncestors(depth - 1, helper.nodeScratch, point, false); // skip the deleted parent
        return leafPointIndex;
    }

    // processes pathScratch[count-1] down to pathNodes[0] (bottom-up)
    private void manageAncestors(int count, int[] nodeScratch, float[] point, boolean duplicate) {
        boolean resolved = duplicate;
        for (int i = count - 1; i >= 0; i--) {
            int node = nodeScratch[i];
            nodeStore.decreaseMassOfInternalNode(node);
            if (pointSum != null) {
                recomputePointSum(node);
            }
            if (!resolved) {
                resolved = checkContainsAndRebuildBox(node, point, pointStoreView);
            }
        }
    }

    //// leaf, nonleaf representations

    protected boolean isLeaf(int index) {
        // note that numberOfLeaves - 1 corresponds to an unspefied leaf in partial tree
        // 0 .. numberOfLeaves - 2 corresponds to internal nodes
        return index >= numberOfLeaves;
    }

    protected boolean isInternal(int index) {
        // note that numberOfLeaves - 1 corresponds to an unspefied leaf in partial tree
        // 0 .. numberOfLeaves - 2 corresponds to internal nodes
        return index < numberOfLeaves - 1 && index >= 0;
    }

    protected int getPointIndex(int index) {
        return nodeStore.translateIndex(index);
    }

    protected int getLeftChild(int index) {
        // checkArgument(isInternal(index), "incorrect call to get left Index ");
        return nodeStore.getLeftIndex(index);
    }

    protected int getRightChild(int index) {
        // checkArgument(isInternal(index), () -> "incorrect call to get right child " +
        // index);
        return nodeStore.getRightIndex(index);
    }

    protected int getCutDimension(int index) {
        // checkArgument(isInternal(index), () -> "incorrect call to get cut dimension "
        // + index);
        return nodeStore.getCutDimension(index);
    }

    protected double getCutValue(int index) {
        // checkArgument(isInternal(index), () -> "incorrect call to get cut value " +
        // index);
        return nodeStore.getCutValue(index);
    }

    /**
     * The probability with which the cut dimension of an internal node was chosen
     * when its cut was made, given the box the cut was drawn in (see
     * {@link Cut#getDimensionProbability()}); NaN when the tree does not keep them,
     * or for a cut whose probability is not known (one restored from a state that
     * did not keep them, or one made in a degenerate box).
     */
    public double getCutDimensionProbability(int index) {
        return nodeStore.getCutDimensionProbability(index);
    }

    /** True when the tree keeps the probability of every cut's dimension. */
    public boolean isCutDimensionProbabilityStored() {
        return nodeStore.isCutDimensionProbabilityStored();
    }

    ///// mass assignments; separating leafs and internal nodes

    protected int getMass(int index) {
        return (isLeaf(index)) ? getLeafMass(index) : nodeStore.getMass(index);
    }

    protected int getLeafMass(int index) {
        int y = (index - numberOfLeaves);
        int value = leafMass.get(y);
        return (value != 0) ? value + 1 : 1;
    }

    protected void increaseLeafMass(int index) {
        int y = (index - numberOfLeaves);
        leafMass.addTo(y, 1);
    }

    protected int decreaseLeafMass(int index) {
        int y = (index - numberOfLeaves);
        int value = leafMass.remove(y);
        if (value != 0) {
            if (value > 1) {
                leafMass.put(y, (value - 1));
                return value;
            } else {
                return 1;
            }
        } else {
            return 0;
        }
    }

    @Override
    public int getMass() {
        return root == Null ? 0 : isLeaf(root) ? getLeafMass(root) : nodeStore.getMass(root);
    }

    /////// Bounding box

    public void resizeCache(double fraction) {
        basicCache = min((int) (log(numberOfLeaves) / log(2.0)), MAX_BASIC_CACHE);
        limit = min(2 * basicCache + (int) Math.floor(fraction * (numberOfLeaves - 1)), numberOfLeaves - 1);
        if (limit == numberOfLeaves - 1 || fraction == 0) {
            // fracion is a hard signal
            basicCache = 0;
            nodeAt = null;
        } else {
            if (nodeAt == null) {
                nodeAt = new int[basicCache];
                mapSize = 0;
            }
        }
        if (fraction > 0) {
            rangeSumData = new double[limit];
            boundingBoxData = new float[limit * 2 * dimension];
        } else {
            limit = 0;
            rangeSumData = null;
            boundingBoxData = null;
        }
        boundingBoxCacheFraction = fraction;
    }

    /**
     * A full box cache that a batch reader owns and lends to one tree at a time
     * ({@link #lendCache}). The arrays grow to the largest tree seen and are then
     * reused, so reading a batch through many trees allocates once.
     */
    public static final class BoxLoan {
        private double[] rangeSum = new double[0];
        private float[] boxes = new float[0];
        // the borrower's own cache, put back by returnCache
        private double[] savedRangeSum;
        private float[] savedBoxes;
        private int[] savedNodeAt;
        private int savedLimit, savedBasicCache, savedMapSize;
        private double savedFraction;
        private boolean out;
    }

    /**
     * Reads of this tree use the loan as a full, initially empty box cache until
     * {@link #returnCache}: each box is built at most once, on first use, from the
     * boxes of its children. For a batch of queries against a tree whose own cache
     * is partial or absent; the tree's own cache is put aside untouched. The tree
     * must not be updated, nor read by another thread, while the loan is out.
     *
     * @return false, with nothing changed, if the tree already caches every box or
     *         is in multi-read
     */
    public boolean lendCache(BoxLoan loan) {
        int full = numberOfLeaves - 1;
        if (multiRead || loan.out || (rangeSumData != null && limit == full && basicCache == 0)) {
            return false;
        }
        if (loan.rangeSum.length < full) {
            loan.rangeSum = new double[full];
            loan.boxes = new float[full * 2 * dimension];
        } else {
            Arrays.fill(loan.rangeSum, 0, full, 0.0); // every slot stale
        }
        if (loan.boxes.length < full * 2 * dimension) {
            loan.boxes = new float[full * 2 * dimension];
        }
        loan.savedRangeSum = rangeSumData;
        loan.savedBoxes = boundingBoxData;
        loan.savedNodeAt = nodeAt;
        loan.savedLimit = limit;
        loan.savedBasicCache = basicCache;
        loan.savedMapSize = mapSize;
        loan.savedFraction = boundingBoxCacheFraction;
        loan.out = true;
        rangeSumData = loan.rangeSum;
        boundingBoxData = loan.boxes;
        nodeAt = null;
        limit = full;
        basicCache = 0;
        mapSize = 0;
        boundingBoxCacheFraction = 1.0;
        return true;
    }

    /** Ends a loan that lendCache granted: the tree's own cache is as it was. */
    public void returnCache(BoxLoan loan) {
        checkState(loan.out && rangeSumData == loan.rangeSum, "this tree does not hold the loan");
        rangeSumData = loan.savedRangeSum;
        boundingBoxData = loan.savedBoxes;
        nodeAt = loan.savedNodeAt;
        limit = loan.savedLimit;
        basicCache = loan.savedBasicCache;
        mapSize = loan.savedMapSize;
        boundingBoxCacheFraction = loan.savedFraction;
        loan.savedRangeSum = null;
        loan.savedBoxes = null;
        loan.savedNodeAt = null;
        loan.out = false;
    }

    protected int translate(int index) {
        if (rangeSumData == null)
            return Integer.MAX_VALUE;
        if (basicCache + index < limit)
            return basicCache + index; // fraction = 1 case
        int slot = slotOf(index);
        return slot >= 0 ? slot : Integer.MAX_VALUE;
    }

    private int[] nodeAt; // slot -> node, length basicCache; replaces smallMap + spareMap
    private int mapSize; // dense: live slots are 0..mapSize-1

    private int slotOf(int node) {
        for (int s = 0; s < mapSize; s++)
            if (nodeAt[s] == node)
                return s;
        return -1;
    }

    // caching will be bypassed for multiread
    void installCache(int[] nodeScratch, int count, int depth) {
        if (nodeAt == null || multiRead)
            return;
        final int n = count + depth;
        long claimed = 0L; // this is why MAX_BASIC_CACHE is Long.SIZE

        // phase 1: carry live entries, allocate fresh slots
        for (int i = 0; i < n; i++) {
            int node = (i < count) ? nodeScratch[i] : nodeScratch[numberOfLeaves - 1 - i + count];
            if (node + basicCache < limit)
                continue;
            int slot = slotOf(node);
            if (slot >= 0) {
                claimed |= 1L << slot; // carry valid box at its slot
            } else if (mapSize < basicCache) {
                int fresh = mapSize++; // dense invariant => next free slot
                nodeAt[fresh] = node;
                rangeSumData[fresh] = 0.0; // invalidate -> rebuild on first read
                claimed |= 1L << fresh;
            }
        }

        // phase 2: reclaim stale slots for whatever is left
        int scan = 0;
        for (int i = 0; i < n; i++) {
            int node = (i < count) ? nodeScratch[i] : nodeScratch[numberOfLeaves - 1 - i + count];
            if (node + basicCache < limit || slotOf(node) >= 0)
                continue;
            while (scan < mapSize && (claimed & (1L << scan)) != 0)
                scan++;
            if (scan == mapSize)
                break; // no stale slots: working set exceeds capacity
            nodeAt[scan] = node;
            rangeSumData[scan] = 0.0;
            claimed |= 1L << scan;
        }
        // phase 3 implicit: unclaimed slots still hold their own node, untouched and
        // valid
    }

    int addLeafPoints(int[] leafArray, int node, int firstEmpty) {
        if (isLeaf(node)) {
            leafArray[firstEmpty++] = getPointIndex(node);
            return firstEmpty;
        }
        return addLeafPoints(leafArray, getRightChild(node), addLeafPoints(leafArray, getLeftChild(node), firstEmpty));
    }

    void copyArrayBoxToData(int idx, ArrayBox box) {
        int base = 2 * idx * dimension;
        System.arraycopy(box.values, box.offset, boundingBoxData, base, 2 * dimension);
        rangeSumData[idx] = box.getRangeSum();
    }

    /**
     * Overwrite data[base .. base+2*dim) with index's box. Warms the cache slot if
     * index has one. Returns rangeSum.
     */
    double fillInto(float[] data, int base, int index, IPointStoreView<float[]> psv) {
        if (isLeaf(index)) {
            psv.setAsSlice(getPointIndex(index), data, base);
            return 0;
        }
        int idx = translate(index);
        if (idx == Integer.MAX_VALUE) {
            return buildInto(data, base, index, psv); // uncached, write-free
        }
        int slot = 2 * idx * dimension;
        if (rangeSumData[idx] == 0) {
            if (multiRead) {
                // cold slot under concurrent read: compute fresh into caller scratch, do NOT
                // fill the shared slot
                return buildInto(data, base, index, psv);
            }
            rangeSumData[idx] = buildInto(boundingBoxData, slot, index, psv);
        }
        if (data != boundingBoxData || base != slot) {
            System.arraycopy(boundingBoxData, slot, data, base, 2 * dimension);
        }
        return rangeSumData[idx];
    }

    /**
     * Rebuild index's box from its CHILDREN into data[base..). Never consults
     * index's own slot.
     */
    double buildInto(float[] data, int base, int index, IPointStoreView<float[]> psv) {
        fillInto(data, base, nodeStore.getLeftIndex(index), psv);
        return growInto(data, base, nodeStore.getRightIndex(index), psv);
    }

    /** Union sibling's box into data[base..). Returns updated rangeSum. */
    double growInto(float[] data, int base, int sibling, IPointStoreView<float[]> psv) {
        if (isLeaf(sibling))
            return psv.addToSlice(getPointIndex(sibling), data, base);
        int sidx = translate(sibling);
        if (sidx != Integer.MAX_VALUE) {
            int slot = 2 * sidx * dimension;
            if (rangeSumData[sidx] == 0) {
                if (multiRead) {
                    // cold: recurse into children write-free, union into caller data
                    growInto(data, base, nodeStore.getLeftIndex(sibling), psv);
                    return growInto(data, base, nodeStore.getRightIndex(sibling), psv);
                }
                rangeSumData[sidx] = buildInto(boundingBoxData, slot, sibling, psv);
            }
            return VectorSupport.addSlice(data, base, dimension, boundingBoxData, slot);
        }
        growInto(data, base, nodeStore.getLeftIndex(sibling), psv);
        return growInto(data, base, nodeStore.getRightIndex(sibling), psv);
    }

    void fillArrayBox(int index, ArrayBox aBox) {
        aBox.rangeSum = fillInto(aBox.values, aBox.offset, index, pointStoreView);
    }

    /**
     * The range sum of a node's box: from the cache when the node's slot is warm,
     * otherwise as {@link #fillArrayBox} gives it, into the scratch box.
     */
    double getRangeSum(int index, ArrayBox scratch) {
        if (isLeaf(index)) {
            return 0.0;
        }
        int idx = translate(index);
        if (idx != Integer.MAX_VALUE && rangeSumData[idx] != 0.0) {
            return rangeSumData[idx];
        }
        fillArrayBox(index, scratch);
        return scratch.rangeSum;
    }

    void growArrayBox(ArrayBox aBox, IPointStoreView<float[]> psv, int sibling) {
        checkArgument(aBox != null, "box cannot be null");
        aBox.rangeSum = growInto(aBox.values, aBox.offset, sibling, psv);
    }

    public ArrayBox getArrayBox(int index) {
        ArrayBox aBox = new ArrayBox(dimension);
        fillArrayBox(index, aBox);
        return aBox;
    }

    boolean checkContainsAndRebuildBox(int index, float[] point, IPointStoreView<float[]> psv) {
        int idx = translate(index);
        if (idx == Integer.MAX_VALUE) {
            return false;
        }
        int base = 2 * idx * dimension;
        if (rangeSumData[idx] == 0.0) {
            rangeSumData[idx] = buildInto(boundingBoxData, base, index, psv);
            return false;
        }
        boolean inside = true;
        for (int i = 0; i < dimension && inside; i++) {
            inside = (point[i] < boundingBoxData[base + i]) && (-point[i] < boundingBoxData[base + i + dimension]);
        }
        if (!inside) {
            rangeSumData[idx] = buildInto(boundingBoxData, base, index, psv);
            return false;
        }
        return true;
    }

    // the following is over 2*d space
    public double probabilityOfCutExpanded(int node, float[] expandedPoint, ArrayBox otherBox, float[] components,
            ArrayBox reusableBox, double[] out) {
        int nodeIdx = translate(node);
        if (nodeIdx != Integer.MAX_VALUE && rangeSumData[nodeIdx] != 0) {
            int base = 2 * nodeIdx * dimension;
            return gapAttribution(boundingBoxData, base, dimension, rangeSumData[nodeIdx], expandedPoint, 0, components,
                    out);
        } else if (otherBox != null) {
            return otherBox.probabilityOfCut(expandedPoint, components, out);
        } else {
            fillArrayBox(node, reusableBox);
            return reusableBox.probabilityOfCut(expandedPoint, components, out);
        }
    }

    /**
     * Weighted form of {@link #probabilityOfCutExpanded}. The rangeSumData shortcut
     * is gone on purpose: that cached scalar is the unweighted range sum.
     */
    public double probabilityOfCutExpandedWeighted(int node, float[] expandedPoint, ArrayBox otherBox,
            float[] components, ArrayBox reusableBox, float[] w, double[] out) {
        int nodeIdx = translate(node);
        if (nodeIdx != Integer.MAX_VALUE && rangeSumData[nodeIdx] != 0) {
            int base = 2 * nodeIdx * dimension;
            return VectorSupport.gapAttributionWeighted(boundingBoxData, base, dimension, expandedPoint, 0, components,
                    w, 0, out);
        } else if (otherBox != null) {
            return otherBox.probabilityOfCutWeighted(expandedPoint, components, w, out);
        } else {
            fillArrayBox(node, reusableBox);
            return reusableBox.probabilityOfCutWeighted(expandedPoint, components, w, out);
        }
    }

    /*
     * public double probabilityFromCache(int node, float[] expandedPoint, float[]
     * components, int bs, long[] mask) { int nodeIdx = translate(node); if (nodeIdx
     * == Integer.MAX_VALUE || rangeSumData[nodeIdx] == 0) { return Double.NaN; //
     * miss; no explanation offered } int base = 2 * nodeIdx * dimension; return
     * VectorSupport.gapAttributionPruned(boundingBoxData, base, dimension,
     * rangeSumData[nodeIdx], expandedPoint, 0, components, bs, mask); }
     */
    /// additional information at nodes

    public float[] getPointSum(int index) {
        checkArgument(centerOfMassEnabled, " enable center of mass");
        if (isLeaf(index)) {
            float[] point = projectToTree(pointStoreView.getNumericVector(getPointIndex(index)));
            checkArgument(point.length == dimension, () -> " incorrect projection");
            int mass = getMass(index);
            for (int i = 0; i < point.length; i++) {
                point[i] *= mass;
            }
            return point;
        } else {
            return Arrays.copyOfRange(pointSum, index * dimension, (index + 1) * dimension);
        }
    }

    public void invalidatePointSum(int index) {
        for (int i = 0; i < dimension; i++) {
            pointSum[index * dimension + i] = 0;
        }
    }

    public void recomputePointSum(int index) {
        float[] left = getPointSum(nodeStore.getLeftIndex(index));
        float[] right = getPointSum(nodeStore.getRightIndex(index));
        for (int i = 0; i < dimension; i++) {
            pointSum[index * dimension + i] = left[i] + right[i];
        }
    }

    public HashMap<Long, Integer> getSequenceMap(int index) {
        HashMap<Long, Integer> hashMap = new HashMap<>();
        List<Long> list = getSequenceList(index);
        for (Long e : list) {
            hashMap.merge(e, 1, Integer::sum);
        }
        return hashMap;
    }

    public List<Long> getSequenceList(int index) {
        return sequenceMap.get(index);
    }

    protected void addLeaf(int pointIndex, long sequenceIndex) {
        if (storeSequenceIndexesEnabled) {
            List<Long> leafList = sequenceMap.remove(pointIndex);
            if (leafList == null) {
                leafList = new ArrayList<>(1);
            }
            leafList.add(sequenceIndex);
            sequenceMap.put(pointIndex, leafList);
        }
    }

    public void removeLeaf(int leafPointIndex, long sequenceIndex) {
        if (storeSequenceIndexesEnabled) {
            List<Long> leafList = sequenceMap.remove(leafPointIndex);
            checkArgument(leafList != null, " leaf index not found in tree");
            checkArgument(leafList.remove(sequenceIndex), " sequence index not found in leaf");
            if (!leafList.isEmpty()) {
                sequenceMap.put(leafPointIndex, leafList);
            }
        }
    }

    //// validations

    public void validateAndReconstruct() {
        if (root != Null) {
            validateAndReconstruct(root, true, true, centerOfMassEnabled);
        }
    }

    /**
     * This function is supposed to validate the integrity of the tree and rebuild
     * internal data structures. At this moment the only internal structure is the
     * pointsum.
     *
     * @param index the node of a tree
     * @return a bounding box of the points
     */
    public ArrayBox validateAndReconstruct(int index, boolean retainBoxes, boolean rebuildMass, boolean recompute) {
        if (isLeaf(index)) {
            return (retainBoxes) ? getArrayBox(index) : null;
        } else {
            checkState(isInternal(index), "illegal state");
            int left = getLeftChild(index);
            int right = getRightChild(index);
            ArrayBox leftBox = validateAndReconstruct(left, retainBoxes, rebuildMass, recompute);
            ArrayBox rightBox = validateAndReconstruct(right, retainBoxes, rebuildMass, recompute);
            if (retainBoxes && (leftBox.getMaxValue(getCutDimension(index)) > getCutValue(index)
                    || rightBox.getMinValue(getCutDimension(index)) <= getCutValue(index))) {
                throw new IllegalStateException(" incorrect bounding state at index " + index + " cut value "
                        + getCutValue(index) + "cut dimension " + getCutDimension(index) + " left Box "
                        + leftBox.toString() + " right box " + rightBox.toString());
            }
            if (recompute) {
                recomputePointSum(index);
            }
            if (rebuildMass) {
                // post-order fold: same pass, no extra traversal, no up-the-path replay
                nodeStore.setMassOfInternalNode(index, getMass(left) + getMass(right));
            }
            if (retainBoxes) {
                rightBox.addBox(leftBox);
                int idx = translate(index);
                if (idx != Integer.MAX_VALUE) { // always add irrespective of rangesum
                    copyArrayBoxToData(idx, rightBox);
                }
                return rightBox;
            }
            return null;
        }
    }

    //// traversals

    /**
     * Starting from the root, traverse the canonical path to a leaf node and visit
     * the nodes along the path. The canonical path is determined by the input
     * point: at each interior node, we select the child node by comparing the
     * node's {@link Cut} to the corresponding coordinate value in the input point.
     * The method recursively traverses to the leaf node first and then invokes the
     * visitor on each node in reverse order. That is, if the path to the leaf node
     * determined by the input point is root, node1, node2, ..., node(N-1), nodeN,
     * leaf; then we will first invoke visitor::acceptLeaf on the leaf node, and
     * then we will invoke visitor::accept on the remaining nodes in the following
     * order: nodeN, node(N-1), ..., node2, node1, and root. The reusableTraverse
     * earns it place by reusing the same visitor -- instead of a factory method and
     * thereby saves on object allocation -- note that if a forest has 50 trees
     * (seems obvious, why else is it a forest and not a spiney) then this is 50x
     * less GC.
     *
     * @param point          A point which determines the traversal path from the
     *                       root to a leaf node.
     * @param visitorFactory A visitor that will be invoked for each node on the
     *                       path.
     * @param <R>            The return type of the Visitor.
     * @return the value of {@link Visitor#getResult()}} after the traversal.
     */
    @Override
    public <R> R traverse(float[] point, IVisitorFactory<R> visitorFactory) {
        checkArgument(root != Null, "this tree doesn't contain any nodes");
        checkNotNull(point, "point must not be null");
        checkNotNull(visitorFactory, "visitor must not be null");
        Visitor<R> visitor = visitorFactory.newVisitor(this, point);
        NodeView currentNodeView = new NodeView(this, pointStoreView, root, point);
        currentNodeView.rearm(this, root, visitor.needsGap());
        traversePathToLeafAndVisitNodes(point, visitor, currentNodeView, root, 0, 0);
        return visitorFactory.liftResult(this, visitor.getResult());
    }

    public <R> NodeView reusableTraverse(float[] point, IRFVisitor<R> v, NodeView view) {
        v.prepare(this, point); // self-arm: I supply my own projection + mass
        if (view == null)
            view = new NodeView(this, pointStoreView, root, point);
        else
            view.rearm(this, root, v.needsGap());
        traversePathToLeafAndVisitNodes(point, v, view, root, 0, 0);
        // result extracted from visitor; one can do v.getResult()
        // the viewing tower (not the view) passed along
        return view;
    }

    protected <R> void traversePathToLeafAndVisitNodes(float[] point, Visitor<R> visitor, NodeView currentNodeView,
            int node, int depthOfNode, int count) {
        if (isLeaf(node)) {
            currentNodeView.setCurrentNode(node, getPointIndex(node), true);
            visitor.acceptLeaf(currentNodeView, depthOfNode);
            // have all the nodes in the path in nodeScratch[0,depthOfnode)
            // will have nulled fields for boundingboxFraction=0
            installCache(currentNodeView.nodeScratch, count, depthOfNode);
        } else {
            checkState(isInternal(node), " incomplete state ");
            currentNodeView.nodeScratch[numberOfLeaves - 1 - depthOfNode] = node;
            int right = nodeStore.getRightIndex(node);
            int left = nodeStore.getLeftIndex(node);
            if (nodeStore.toLeft(point, node)) {
                if (isInternal(right)) {
                    currentNodeView.nodeScratch[count++] = right;
                }
                traversePathToLeafAndVisitNodes(point, visitor, currentNodeView, left, depthOfNode + 1, count);
                currentNodeView.updateToParent(node, right, !visitor.isConverged());
            } else {
                if (isInternal(left)) {
                    // overwrite
                    currentNodeView.nodeScratch[count++] = left;
                }
                traversePathToLeafAndVisitNodes(point, visitor, currentNodeView, right, depthOfNode + 1, count);
                currentNodeView.updateToParent(node, left, !visitor.isConverged());
            }
            visitor.accept(currentNodeView, depthOfNode);
        }
    }

    /**
     * This is a traversal method which follows the standard traversal path (defined
     * in {@link #traverse(float[], IVisitorFactory)}) but at Node in checks to see
     * whether the visitor should split. If a split is triggered, then independent
     * copies of the visitor are sent down each branch of the tree and then merged
     * before propagating the result.
     *
     * @param point          A point which determines the traversal path from the
     *                       root to a leaf node.
     * @param visitorFactory A visitor that will be invoked for each node on the
     *                       path.
     * @param <R>            The return type of the Visitor.
     * @return the value of {@link Visitor#getResult()}} after the traversal.
     */

    @Override
    public <R> R traverseMulti(float[] point, IMultiVisitorFactory<R> visitorFactory) {
        checkArgument(root != Null, "this tree doesn't contain any nodes");
        checkNotNull(point, "point must not be null");
        checkNotNull(visitorFactory, "visitor must not be null");
        MultiVisitor<R> visitor = visitorFactory.newVisitor(this, point);
        NodeView currentNodeView = new NodeView(this, pointStoreView, root, point);
        traverseTreeMulti(point, visitor, currentNodeView, root, 0);
        return visitor.getResult(); // liftResult was identity -> gone
    }

    public <R> NodeView reusableTraverseMulti(float[] point, IRFMultiVisitor<R> v, NodeView view) {
        v.prepare(this, point);
        if (view == null)
            view = new NodeView(this, pointStoreView, root, point);
        else
            view.rearm(this, root, v.needsGap());
        traverseTreeMulti(point, v, view, root, 0);
        return view; // result pulled off the slot by the caller
    }

    protected <R> void traverseTreeMulti(float[] point, MultiVisitor<R> visitor, NodeView currentNodeView, int node,
            int depthOfNode) {
        if (isLeaf(node)) {
            currentNodeView.setCurrentNode(node, getPointIndex(node), false);
            visitor.acceptLeaf(currentNodeView, depthOfNode);
        } else {
            checkState(isInternal(node), " incomplete state");
            currentNodeView.setCurrentNodeOnly(node);
            if (visitor.trigger(currentNodeView)) {
                traverseTreeMulti(point, visitor, currentNodeView, nodeStore.getLeftIndex(node), depthOfNode + 1);
                MultiVisitor<R> newVisitor = visitor.newPartialCopy();
                currentNodeView.setCurrentNodeOnly(nodeStore.getRightIndex(node));
                traverseTreeMulti(point, newVisitor, currentNodeView, nodeStore.getRightIndex(node), depthOfNode + 1);
                currentNodeView.updateToParent(node, nodeStore.getLeftIndex(node), false);
                visitor.combine(newVisitor);
            } else if (nodeStore.toLeft(point, node)) {
                traverseTreeMulti(point, visitor, currentNodeView, nodeStore.getLeftIndex(node), depthOfNode + 1);
                currentNodeView.updateToParent(node, nodeStore.getRightIndex(node), false);
            } else {
                traverseTreeMulti(point, visitor, currentNodeView, nodeStore.getRightIndex(node), depthOfNode + 1);
                currentNodeView.updateToParent(node, nodeStore.getLeftIndex(node), false);
            }
            visitor.accept(currentNodeView, depthOfNode);
        }
    }

    /**
     *
     * @return the root of the tree
     */
    public Integer getRoot() {
        return (int) root;
    }

    @Override
    public boolean isOutputReady() {
        return getMass() >= outputAfter;
    }

    public float[] projectToTree(float[] point) {
        // there is only one tree in the repo and this defensive copy
        // is perhaps not required and increasing GC
        // there is a risk of mutation, but the library is mature
        return point;
        // return Arrays.copyOf(point, point.length);
    }

    public float[] liftFromTree(float[] result) {
        // there is only one tree in the repo and this defensive copy
        // is perhaps not required and increasing GC
        // there is a risk of mutation, but the library is mature
        return result;
        // return Arrays.copyOf(result, result.length);
    }

    public double[] liftFromTree(double[] result) {
        // there is only one tree in the repo and this defensive copy
        // is perhaps not required and increasing GC
        // there is a risk of mutation, but the library is mature
        return result;
        // return Arrays.copyOf(result, result.length);
    }

    public int[] projectMissingIndices(int[] list) {
        return Arrays.copyOf(list, list.length);
    }

    public static class Builder<T extends Builder<T>> {
        protected boolean storeSequenceIndexesEnabled = RandomCutForest.DEFAULT_STORE_SEQUENCE_INDEXES_ENABLED;
        protected boolean centerOfMassEnabled = RandomCutForest.DEFAULT_CENTER_OF_MASS_ENABLED;
        protected double boundingBoxCacheFraction = RandomCutForest.DEFAULT_BOUNDING_BOX_CACHE_FRACTION;
        protected long randomSeed = new Random().nextLong();
        protected Random random = null;
        protected int capacity = RandomCutForest.DEFAULT_SAMPLE_SIZE;
        protected Optional<Integer> outputAfter = Optional.empty();
        protected int dimension;
        protected IPointStoreView<float[]> pointStoreView;
        protected NodeStore nodeStore;
        protected int root = Null;
        protected boolean storeParent = DEFAULT_STORE_PARENT;
        protected boolean storeCutDimensionProbability = false;

        public T capacity(int capacity) {
            this.capacity = capacity;
            return (T) this;
        }

        public T boundingBoxCacheFraction(double boundingBoxCacheFraction) {
            this.boundingBoxCacheFraction = boundingBoxCacheFraction;
            return (T) this;
        }

        public T pointStoreView(IPointStoreView<float[]> pointStoreView) {
            this.pointStoreView = pointStoreView;
            return (T) this;
        }

        public T nodeStore(NodeStore nodeStore) {
            this.nodeStore = nodeStore;
            return (T) this;
        }

        public T randomSeed(long randomSeed) {
            this.randomSeed = randomSeed;
            return (T) this;
        }

        public T random(Random random) {
            this.random = random;
            return (T) this;
        }

        public T outputAfter(int outputAfter) {
            this.outputAfter = Optional.of(outputAfter);
            return (T) this;
        }

        public T dimension(int dimension) {
            this.dimension = dimension;
            return (T) this;
        }

        public T setRoot(int root) {
            this.root = root;
            return (T) this;
        }

        public T storeParent(boolean storeParent) {
            this.storeParent = storeParent;
            return (T) this;
        }

        /**
         * True to keep, for every internal node, the probability with which its cut
         * dimension was chosen when the cut was made (false by default). Keeping it
         * changes no random draw, no cut and no score; it costs one float per internal
         * node. Ignored when a node store is given.
         */
        public T storeCutDimensionProbability(boolean storeCutDimensionProbability) {
            this.storeCutDimensionProbability = storeCutDimensionProbability;
            return (T) this;
        }

        public T storeSequenceIndexesEnabled(boolean storeSequenceIndexesEnabled) {
            this.storeSequenceIndexesEnabled = storeSequenceIndexesEnabled;
            return (T) this;
        }

        public T centerOfMassEnabled(boolean centerOfMassEnabled) {
            this.centerOfMassEnabled = centerOfMassEnabled;
            return (T) this;
        }

        public RandomCutTree build() {
            return new RandomCutTree(this);
        }
    }

    public static Builder builder() {
        return new Builder();
    }
}
