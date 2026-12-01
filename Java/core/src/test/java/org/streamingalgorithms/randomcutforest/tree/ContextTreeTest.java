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

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.Test;
import org.streamingalgorithms.randomcutforest.ComponentList;
import org.streamingalgorithms.randomcutforest.RandomCutForest;
import org.streamingalgorithms.randomcutforest.executor.PointStoreCoordinator;
import org.streamingalgorithms.randomcutforest.executor.SamplerPlusTree;
import org.streamingalgorithms.randomcutforest.sampler.CompactSampler;
import org.streamingalgorithms.randomcutforest.store.ContextStore;

/**
 * The sums a forest of ContextTrees keeps on a ContextStore, against the sums
 * read leaf by leaf: after every update, with the contexts that matured
 * announced, the root of every tree holds the mass-weighted columns of its
 * mature leaves.
 */
public class ContextTreeTest {

    static final int SHINGLE = 4, HORIZON = 3, TREES = 6, SAMPLE = 32;

    @Test
    public void keptSumsAreTheLeaves() {
        ContextStore store = ContextStore.builder().dimensions(SHINGLE).shingleSize(SHINGLE)
                .capacity(SAMPLE * TREES + 1).initialSize(2 * SAMPLE).horizon(HORIZON).build();
        List<Integer> stored = new ArrayList<>(); // the index each time took, -1 for none
        PointStoreCoordinator<float[]> coordinator = new PointStoreCoordinator<float[]>(store) {
            @Override
            public Integer initUpdate(float[] point, long sequenceNumber, boolean updateShingleOnly) {
                Integer index = super.initUpdate(point, sequenceNumber, updateShingleOnly);
                stored.add(index == null ? -1 : index);
                return index;
            }
        };
        Random random = new Random(5);
        ComponentList<Integer, float[]> components = new ComponentList<>(TREES);
        List<ContextTree> trees = new ArrayList<>();
        for (int i = 0; i < TREES; i++) {
            ContextTree tree = ContextTree.builder().capacity(SAMPLE).randomSeed(random.nextLong())
                    .pointStoreView(store).storeSequenceIndexesEnabled(false).outputAfter(1).build();
            trees.add(tree);
            components.add(new SamplerPlusTree<>(CompactSampler.builder().capacity(SAMPLE).timeDecay(0.01)
                    .randomSeed(random.nextLong()).storeSequenceIndexesEnabled(false).build(), tree));
        }
        RandomCutForest forest = new RandomCutForest(
                RandomCutForest.builder().dimensions(SHINGLE).shingleSize(SHINGLE).internalShinglingEnabled(true)
                        .numberOfTrees(TREES).sampleSize(SAMPLE).storeSequenceIndexesEnabled(false),
                coordinator, components, random);
        // columns: one, and the first and last marks
        ContextTree.Columns columns = (point, into) -> {
            if (!store.isLive(point) || !store.isMature(point)) {
                return false;
            }
            into[0] = 1;
            into[1] = store.continuationAt(point, 0, 0);
            into[2] = store.continuationAt(point, HORIZON - 1, 0);
            return true;
        };
        for (ContextTree tree : trees) {
            tree.setColumns(3, columns);
        }
        Random data = new Random(9);
        int checks = 0;
        for (int t = 0; t < 3000; t++) {
            // repeated values make duplicate shingles
            double value = (t % 200 < 40) ? 1.0 : data.nextInt(5);
            forest.update(new double[] { value });
            // the context whose continuation ended now has matured
            int time = t - HORIZON;
            if (time >= 0 && stored.get(time) >= 0 && store.isLive(stored.get(time))
                    && store.getSequence(stored.get(time)) == time) {
                for (ContextTree tree : trees) {
                    tree.refresh(stored.get(time));
                }
            }
            if (t % 37 == 0) {
                for (ContextTree tree : trees) {
                    compare(tree);
                    checks++;
                }
            }
        }
        assertTrue(checks > 0);
    }

    // the root's sums against the leaves', read one by one
    static void compare(ContextTree tree) {
        int root = tree.rootNode();
        if (root == NodeStore.Null) {
            return;
        }
        double[] kept = new double[3];
        tree.addSums(root, 1.0, kept, new double[3]);
        double[] direct = new double[3];
        double[] work = new double[3];
        float[] point = new float[SHINGLE];
        int[] mass = new int[1];
        tree.forEachLeaf(point, (index, m, p) -> {
            work[0] = work[1] = work[2] = 0;
            if (index >= 0 && fill(tree, index, work)) {
                for (int c = 0; c < 3; c++) {
                    direct[c] += m * work[c];
                }
                mass[0] += m;
            }
        });
        for (int c = 0; c < 3; c++) {
            assertEquals(direct[c], kept[c], 1e-6 * (1 + Math.abs(direct[c])));
        }
        if (!tree.isLeafNode(root)) {
            assertEquals(mass[0] > 0, tree.hasReferences(root));
        }
    }

    // the columns of a leaf, through the tree's own attached columns
    static boolean fill(ContextTree tree, int index, double[] work) {
        // a single leaf's sums are its columns times its mass; read them through
        // addSums on a one-leaf view is not possible, so the test recomputes them
        // with the same rule as the columns above
        ContextStore store = (ContextStore) tree.pointStoreView;
        if (!store.isLive(index) || !store.isMature(index)) {
            return false;
        }
        work[0] = 1;
        work[1] = store.continuationAt(index, 0, 0);
        work[2] = store.continuationAt(index, HORIZON - 1, 0);
        return true;
    }
}
