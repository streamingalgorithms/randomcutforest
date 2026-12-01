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

import java.util.Random;

import org.junit.jupiter.api.Test;
import org.streamingalgorithms.randomcutforest.RandomCutForest;

/**
 * RandomCutTree.readSet with a SetVisitor: every node read once in pre-order,
 * the set partitioned stably along each point's own path, the boxes and masses
 * those of the tree, and the visitor's values bottom up.
 */
public class SetVisitorTest {

    /**
     * Points by index; two values per node: how many points reach it (from the
     * children, combinable) and the sum of their first coordinates (over the node's
     * points, the general form).
     */
    static SetVisitor counting(float[][] q) {
        return new SetVisitor() {
            @Override
            public int width() {
                return 2;
            }

            @Override
            public boolean goesLeft(int object, int dimension, float cut) {
                return q[object][dimension] <= cut;
            }

            @Override
            public void accept(SetVisitor.Node node, double[] values, int offset) {
                if (node.isLeaf()) {
                    values[offset] = node.end() - node.start();
                } else {
                    values[offset] = node.childValue(0, 0) + node.childValue(1, 0);
                }
                for (int p = node.start(); p < node.end(); p++) {
                    values[offset + 1] += q[node.objects()[p]][0];
                }
            }
        };
    }

    private static RandomCutForest forest(double cacheFraction) {
        RandomCutForest forest = RandomCutForest.builder().numberOfTrees(8).sampleSize(128).dimensions(3).randomSeed(5)
                .boundingBoxCacheFraction(cacheFraction).build();
        Random random = new Random(1);
        for (int i = 0; i < 1500; i++) {
            // some duplicates, so that leaves have masses above one
            int c = random.nextInt(4);
            forest.update(new float[] { (float) (c + 0.3 * random.nextGaussian()),
                    (i % 7 == 0) ? 1f : (float) random.nextGaussian(), (float) (5 * random.nextDouble()) });
        }
        return forest;
    }

    @Test
    public void readsEveryNodeWithTheSetOnItsPaths() {
        for (double cache : new double[] { 1.0, 0.0 }) {
            RandomCutForest forest = forest(cache);
            Random random = new Random(2);
            float[][] q = new float[60][];
            for (int i = 0; i < q.length; i++) {
                q[i] = new float[] { (float) (4 * random.nextGaussian()), (float) random.nextGaussian(),
                        (float) (6 * random.nextDouble() - 0.5) };
            }
            SetVisitor.Reading reading = null;
            for (RandomCutTree tree : TreeReferenceSums.trees(forest)) {
                int[] chosen = new int[q.length];
                for (int i = 0; i < q.length; i++) {
                    chosen[i] = i;
                }
                reading = tree.readSet(chosen, q.length, counting(q), reading);
                double[] values = reading.getValues();
                int count = reading.getCount();
                assertEquals(2 * leaves(tree, tree.root) - 1, count);
                assertEquals(0, reading.start(0));
                assertEquals(q.length, reading.end(0));
                ArrayBox box = new ArrayBox(3);
                for (int s = 0; s < count; s++) {
                    int node = reading.node(s);
                    assertEquals(reading.end(s) - reading.start(s), values[2 * s], 0.0);
                    double first = 0;
                    for (int p = reading.start(s); p < reading.end(s); p++) {
                        first += q[chosen[p]][0];
                    }
                    assertEquals(first, values[2 * s + 1], 1e-9 * (1 + Math.abs(first)));
                    if (reading.isLeaf(s)) {
                        // stable: the points of a leaf keep their order
                        for (int p = reading.start(s) + 1; p < reading.end(s); p++) {
                            assertTrue(chosen[p - 1] < chosen[p]);
                        }
                        assertEquals(tree.getLeafMass(node), reading.mass(s));
                        assertEquals(tree.getPointIndex(node), reading.pointIndex(s));
                        assertEquals(0.0, reading.range(s), 0.0);
                        continue;
                    }
                    int a = reading.left(s), b = reading.right(s);
                    assertTrue(a == s + 1 && b > a, "pre-order, left subtree first");
                    assertEquals(tree.nodeStore.getLeftIndex(node), reading.node(a));
                    assertEquals(tree.nodeStore.getRightIndex(node), reading.node(b));
                    assertEquals(tree.nodeStore.getMass(node), reading.mass(s));
                    assertEquals(reading.mass(a) + reading.mass(b), reading.mass(s));
                    assertEquals(reading.end(a), reading.start(b));
                    assertEquals(reading.start(s), reading.start(a));
                    assertEquals(reading.end(s), reading.end(b));
                    for (int p = reading.start(a); p < reading.end(a); p++) {
                        assertTrue(tree.nodeStore.leftOf(node, q[chosen[p]]));
                    }
                    for (int p = reading.start(b); p < reading.end(b); p++) {
                        assertTrue(!tree.nodeStore.leftOf(node, q[chosen[p]]));
                    }
                    tree.fillArrayBox(node, box);
                    double range = 0;
                    for (int j = 0; j < 3; j++) {
                        assertEquals(box.getMinValue(j), reading.lower(s, j), 0.0f);
                        assertEquals(box.getMaxValue(j), reading.upper(s, j), 0.0f);
                        range += (double) box.getMaxValue(j) - box.getMinValue(j);
                    }
                    assertEquals(range, reading.range(s), 1e-12 * (1 + range));
                }
                // routed again through the reading alone, by its cuts: the same ranges and
                // values; and a down pass that carries the depth from the root
                SetVisitor.Reading again = reading.share();
                int[] chosen2 = new int[q.length];
                for (int i = 0; i < q.length; i++) {
                    chosen2[i] = i;
                }
                again.route(chosen2, q.length, counting(q));
                for (int s = 0; s < count; s++) {
                    assertEquals(reading.start(s), again.start(s));
                    assertEquals(reading.end(s), again.end(s));
                    assertEquals(values[2 * s], again.getValues()[2 * s], 0.0);
                    assertEquals(values[2 * s + 1], again.getValues()[2 * s + 1], 0.0);
                    if (!reading.isLeaf(s)) {
                        assertEquals(reading.parent(reading.left(s)), s);
                        assertEquals(reading.parent(reading.right(s)), s);
                    }
                }
                assertEquals(-1, reading.parent(0));
                again.down(new SetVisitor() {
                    public int width() {
                        return 1;
                    }

                    public boolean goesLeft(int object, int dimension, float cut) {
                        return false;
                    }

                    public void enter(SetVisitor.Node node, double[] v, int offset) {
                        v[offset] = (node.index() == 0) ? 0 : node.parentValue(0) + 1;
                    }

                    public void accept(SetVisitor.Node node, double[] v, int offset) {
                    }
                });
                for (int s = 1; s < count; s++) {
                    assertEquals(again.getValues()[again.parent(s)] + 1, again.getValues()[s], 0.0);
                }
                // with no set: the same slots
                SetVisitor.Reading alone = tree.readSet(null, 0, null, null);
                assertEquals(0, alone.getWidth());
                assertEquals(count, alone.getCount());
                for (int s = 0; s < count; s++) {
                    assertEquals(reading.node(s), alone.node(s));
                    assertEquals(reading.range(s), alone.range(s), 0.0);
                    assertEquals(0, alone.end(s));
                }
            }
        }
    }

    private static int leaves(RandomCutTree tree, int node) {
        return tree.isLeaf(node) ? 1
                : leaves(tree, tree.nodeStore.getLeftIndex(node)) + leaves(tree, tree.nodeStore.getRightIndex(node));
    }
}
