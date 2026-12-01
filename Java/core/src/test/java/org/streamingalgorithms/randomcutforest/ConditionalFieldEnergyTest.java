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

package org.streamingalgorithms.randomcutforest;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.Test;
import org.streamingalgorithms.randomcutforest.returntypes.ConditionalTreeSample;

/**
 * The partition energy the conditional field carries for each tree: the range
 * of the smallest box on the walk holding the completed query and its leaf. It
 * is at least the L1 distance between the two, 0 when they coincide, and
 * duplicates keep the least.
 */
public class ConditionalFieldEnergyTest {

    static RandomCutForest forest(Random random, List<float[]> stored) {
        RandomCutForest forest = RandomCutForest.builder().dimensions(3).sampleSize(64).numberOfTrees(20).randomSeed(7)
                .build();
        for (int t = 0; t < 500; t++) {
            float[] p = { (float) random.nextGaussian(), (float) random.nextGaussian(),
                    (float) (3 * random.nextGaussian()) };
            forest.update(p);
            stored.add(p);
        }
        return forest;
    }

    @Test
    public void theEnergyIsAtLeastTheDistance() {
        Random random = new Random(1);
        RandomCutForest forest = forest(random, new ArrayList<>());
        for (int trial = 0; trial < 50; trial++) {
            float[] q = { (float) random.nextGaussian(), (float) random.nextGaussian(), 0 };
            int[] missing = { 2 };
            double[] distances = forest.getConditionalFieldDistances(q, missing, 1.0);
            double[] energies = forest.getConditionalFieldEnergies(q, missing, 1.0);
            assertEquals(20, distances.length);
            assertEquals(20, energies.length);
            // the field is collected tree by tree, in the same order for both
            for (int t = 0; t < energies.length; t++) {
                assertTrue(Double.isFinite(energies[t]) && energies[t] >= 0, "energy " + energies[t]);
                assertTrue(energies[t] >= distances[t] - 1e-5 * (1 + distances[t]),
                        "energy " + energies[t] + " below distance " + distances[t]);
            }
        }
    }

    @Test
    public void aStoredPointFoundExactlyHasNoEnergy() {
        Random random = new Random(2);
        List<float[]> stored = new ArrayList<>();
        RandomCutForest forest = forest(random, stored);
        int exact = 0;
        for (int trial = 0; trial < 50; trial++) {
            float[] q = stored.get(stored.size() - 1 - trial).clone();
            int[] missing = { 2 };
            double[] distances = forest.getConditionalFieldDistances(q, missing, 1.0);
            double[] energies = forest.getConditionalFieldEnergies(q, missing, 1.0);
            for (int t = 0; t < energies.length; t++) {
                if (distances[t] == 0) {
                    assertEquals(0, energies[t], 0, "a leaf equal to the completed query");
                    exact++;
                }
            }
        }
        assertTrue(exact > 0, "no tree found a stored point exactly");
    }

    @Test
    public void duplicatesKeepTheLeastEnergy() {
        ConditionalTreeSample a = new ConditionalTreeSample(5, null, 1.0, null);
        a.energy = 3;
        ConditionalTreeSample b = new ConditionalTreeSample(5, null, 1.0, null);
        b.energy = 1;
        ConditionalTreeSample c = new ConditionalTreeSample(9, null, 2.0, null);
        c.energy = 4;
        List<ConditionalTreeSample> list = new ArrayList<>(List.of(a, b, c));
        List<ConditionalTreeSample> kept = ConditionalTreeSample.dedup(list);
        assertEquals(2, kept.size());
        assertEquals(1, kept.get(0).energy, 0);
        assertEquals(2, kept.get(0).weight, 0);
        assertEquals(4, kept.get(1).energy, 0);
    }
}
