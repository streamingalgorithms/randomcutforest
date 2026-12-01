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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayDeque;
import java.util.Random;

import org.junit.jupiter.api.Test;
import org.streamingalgorithms.randomcutforest.config.Precision;
import org.streamingalgorithms.randomcutforest.state.Version;
import org.streamingalgorithms.randomcutforest.state.store.NodeStoreState;
import org.streamingalgorithms.randomcutforest.state.tree.CompactRandomCutTreeContext;
import org.streamingalgorithms.randomcutforest.state.tree.NodeStoreMapper;
import org.streamingalgorithms.randomcutforest.store.PointStore;

/**
 * The probability of each cut's dimension, kept by the node store on request:
 * keeping it changes nothing else, it is the probability with which the cut's
 * dimension was drawn, and it survives a state round trip; a state without it
 * (every 4.x state) restores a store without it.
 */
public class CutDimensionProbabilityTest {

    static final int DIMENSION = 5;
    static final int CAPACITY = 64;
    static final int POINTS = 600;

    static PointStore points(int n, long seed) {
        PointStore store = PointStore.builder().dimensions(DIMENSION).shingleSize(1).capacity(n).indexCapacity(n)
                .initialSize(n).build();
        Random r = new Random(seed);
        for (int i = 0; i < n; i++) {
            double[] p = new double[DIMENSION];
            for (int j = 0; j < DIMENSION; j++) {
                // unequal scales, so that the dimensions have unequal probabilities
                p[j] = (j + 1) * r.nextGaussian() + ((j == 2 && r.nextInt(20) == 0) ? 30 : 0);
            }
            assertEquals(i, store.add(p, i), "the store hands out indices in order");
        }
        return store;
    }

    static RandomCutTree tree(PointStore store, long seed, boolean keep) {
        return RandomCutTree.builder().capacity(CAPACITY).randomSeed(seed).pointStoreView(store).dimension(DIMENSION)
                .boundingBoxCacheFraction(1.0).storeCutDimensionProbability(keep).build();
    }

    // the probability with which a cut in this box chose dimension d: its range
    // there over its summed range
    static double boxProbability(ArrayBox box, int d) {
        return box.getRange(d) / box.getRangeSum();
    }

    @Test
    public void keepingTheProbabilitiesChangesNoCut() {
        PointStore store = points(POINTS, 1);
        RandomCutTree kept = tree(store, 17, true);
        RandomCutTree plain = tree(store, 17, false);
        assertTrue(kept.isCutDimensionProbabilityStored());
        assertTrue(!plain.isCutDimensionProbabilityStored());
        assertTrue(Double.isNaN(plain.getCutDimensionProbability(0)), "a store that does not keep them reads NaN");
        UpdateHelper<Integer> h1 = new UpdateHelper<>(DIMENSION, CAPACITY);
        UpdateHelper<Integer> h2 = new UpdateHelper<>(DIMENSION, CAPACITY);
        ArrayDeque<Integer> window = new ArrayDeque<>();
        for (int i = 0; i < POINTS; i++) {
            if (window.size() == CAPACITY) {
                int out = window.removeFirst();
                kept.deletePoint(out, out, h1);
                plain.deletePoint(out, out, h2);
            }
            kept.addPoint(i, i, h1);
            plain.addPoint(i, i, h2);
            window.addLast(i);
            assertEquals((int) plain.getRoot(), (int) kept.getRoot(), "the same root at step " + i);
        }
        NodeStore a = kept.getNodeStore(), b = plain.getNodeStore();
        assertArrayEquals(b.getCutValues(), a.getCutValues(), "the same cut values");
        for (int node = 0; node < a.getCapacity(); node++) {
            assertEquals(b.getCutDimension(node), a.getCutDimension(node), "the same cut dimension at " + node);
            assertEquals(b.getLeftIndex(node), a.getLeftIndex(node), "the same left child at " + node);
            assertEquals(b.getRightIndex(node), a.getRightIndex(node), "the same right child at " + node);
        }
        float[] query = new float[DIMENSION];
        int[] pathA = new int[CAPACITY + 1], pathB = new int[CAPACITY + 1];
        for (int i = 0; i < 50; i++) {
            float[] p = store.getNumericVector(POINTS - 1 - i);
            for (int j = 0; j < DIMENSION; j++) {
                query[j] = p[j] + 0.5f;
            }
            int depthA = a.getPathInto(kept.getRoot(), query, pathA);
            int depthB = b.getPathInto(plain.getRoot(), query, pathB);
            assertEquals(depthB, depthA, "the same depth for query " + i);
            assertEquals(pathB[depthB - 1], pathA[depthA - 1], "the same leaf for query " + i);
        }
    }

    @Test
    public void anInsertionKeepsTheProbabilityOfItsCut() {
        PointStore store = points(POINTS, 2);
        RandomCutTree tree = tree(store, 23, true);
        UpdateHelper<Integer> helper = new UpdateHelper<>(DIMENSION, CAPACITY);
        NodeStore nodes = tree.getNodeStore();
        int[] path = new int[CAPACITY + 1];
        ArrayDeque<Integer> window = new ArrayDeque<>();
        int checked = 0;
        for (int i = 0; i < POINTS; i++) {
            if (window.size() == CAPACITY) {
                int out = window.removeFirst();
                tree.deletePoint(out, out, helper);
            }
            tree.addPoint(i, i, helper);
            window.addLast(i);
            if (i == 0) {
                continue;
            }
            // the new point's leaf hangs from the node the insertion made, whose box is
            // the box its cut was drawn in: the old subtree's box and the new point
            float[] point = store.getNumericVector(i);
            int depth = nodes.getPathInto(tree.getRoot(), point, path);
            int made = path[depth - 2];
            int d = nodes.getCutDimension(made);
            double expected = boxProbability(tree.getArrayBox(made), d);
            double stored = tree.getCutDimensionProbability(made);
            assertEquals(expected, stored, 1e-6 * Math.max(1, expected), "the probability of the cut made at " + i);
            assertTrue(stored > 0 && stored <= 1, "a probability, at " + i);
            checked++;
        }
        assertEquals(POINTS - 1, checked);
    }

    @Test
    public void aBuiltTreeKeepsTheProbabilityOfEveryCut() {
        PointStore store = points(CAPACITY, 3);
        RandomCutTree tree = tree(store, 29, true);
        int size = CAPACITY;
        int[] index = new int[size], output = new int[size], pointList = new int[size];
        for (int i = 0; i < size; i++) {
            index[i] = i;
            pointList[i] = i;
        }
        tree.makeTree(size, index, output, pointList, null, null, 31, new double[DIMENSION],
                new UpdateHelper<>(DIMENSION, CAPACITY));
        NodeStore nodes = tree.getNodeStore();
        // nothing changed since the build: every internal node's box is the box its
        // cut was drawn in
        ArrayDeque<Integer> open = new ArrayDeque<>();
        open.add(tree.getRoot());
        int internal = 0;
        while (!open.isEmpty()) {
            int node = open.removeFirst();
            if (!nodes.isInternal(node)) {
                continue;
            }
            internal++;
            double expected = boxProbability(tree.getArrayBox(node), nodes.getCutDimension(node));
            assertEquals(expected, tree.getCutDimensionProbability(node), 1e-6, "the probability at node " + node);
            open.add(nodes.getLeftIndex(node));
            open.add(nodes.getRightIndex(node));
        }
        assertEquals(size - 1, internal, "every internal node read");
    }

    @Test
    public void theProbabilitiesSurviveAStateRoundTrip() {
        PointStore store = points(POINTS, 4);
        for (boolean keep : new boolean[] { true, false }) {
            RandomCutTree tree = tree(store, 37, keep);
            UpdateHelper<Integer> helper = new UpdateHelper<>(DIMENSION, CAPACITY);
            ArrayDeque<Integer> window = new ArrayDeque<>();
            for (int i = 0; i < POINTS; i++) {
                if (window.size() == CAPACITY) {
                    int out = window.removeFirst();
                    tree.deletePoint(out, out, helper);
                }
                tree.addPoint(i, i, helper);
                window.addLast(i);
            }
            NodeStore nodes = tree.getNodeStore();
            NodeStoreMapper mapper = new NodeStoreMapper();
            mapper.setRoot(tree.getRoot());
            NodeStoreState state = mapper.toState(nodes);
            assertEquals(keep ? Version.V6_0 : Version.V3_0, state.getVersion(), "the version of the state");
            assertEquals(keep, state.getCutDimensionProbabilityData() != null, "the optional field");

            CompactRandomCutTreeContext context = new CompactRandomCutTreeContext();
            context.setPointStore(store);
            context.setDimension(DIMENSION);
            context.setMaxSize(CAPACITY);
            context.setPrecision(Precision.FLOAT_32);
            NodeStoreMapper reader = new NodeStoreMapper();
            reader.setRoot(tree.getRoot());
            NodeStore restored = reader.toModel(state, context);
            assertEquals(keep, restored.isCutDimensionProbabilityStored(), "the option survives");

            // the state numbers the internal nodes breadth first from the root
            int[] map = new int[nodes.getCapacity()];
            int size = nodes.reorderNodesInBreadthFirstOrder(map, tree.getRoot(), nodes.getCapacity());
            assertEquals(state.getSize(), size);
            for (int m = 0; m < size; m++) {
                assertEquals(nodes.getCutValue(map[m]), restored.getCutValue(m), 0.0, "the cut value of node " + m);
                if (keep) {
                    assertEquals(nodes.getCutDimensionProbability(map[m]), restored.getCutDimensionProbability(m), 0.0,
                            "the probability of node " + m);
                } else {
                    assertTrue(Double.isNaN(restored.getCutDimensionProbability(m)));
                }
            }
        }
    }

    @Test
    public void aStateWithoutTheFieldRestoresAStoreWithoutIt() {
        PointStore store = points(CAPACITY, 5);
        RandomCutTree tree = tree(store, 41, true);
        UpdateHelper<Integer> helper = new UpdateHelper<>(DIMENSION, CAPACITY);
        for (int i = 0; i < CAPACITY; i++) {
            tree.addPoint(i, i, helper);
        }
        NodeStoreMapper mapper = new NodeStoreMapper();
        mapper.setRoot(tree.getRoot());
        NodeStoreState state = mapper.toState(tree.getNodeStore());
        // as a 4.x state: no field, the version of before
        state.setCutDimensionProbabilityData(null);
        state.setVersion(Version.V3_0);
        CompactRandomCutTreeContext context = new CompactRandomCutTreeContext();
        context.setPointStore(store);
        context.setDimension(DIMENSION);
        context.setMaxSize(CAPACITY);
        NodeStoreMapper reader = new NodeStoreMapper();
        reader.setRoot(tree.getRoot());
        NodeStore restored = reader.toModel(state, context);
        assertTrue(!restored.isCutDimensionProbabilityStored(), "no probabilities from a 4.x state");
        // an empty tree that keeps them keeps them through its state
        RandomCutTree empty = tree(store, 43, true);
        NodeStoreMapper emptyMapper = new NodeStoreMapper();
        emptyMapper.setRoot(empty.getRoot());
        NodeStoreState emptyState = emptyMapper.toState(empty.getNodeStore());
        assertEquals(0, emptyState.getCutDimensionProbabilityData().length);
        NodeStoreMapper emptyReader = new NodeStoreMapper();
        emptyReader.setRoot(empty.getRoot());
        assertTrue(emptyReader.toModel(emptyState, context).isCutDimensionProbabilityStored());
    }
}
