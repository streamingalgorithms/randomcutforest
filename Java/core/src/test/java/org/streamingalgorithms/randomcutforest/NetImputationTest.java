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

import java.util.Random;

import org.junit.jupiter.api.Test;
import org.streamingalgorithms.randomcutforest.imputation.ImputeConfig;
import org.streamingalgorithms.randomcutforest.imputation.ImputeConfig.Combination;

/**
 * A block of two missing values that lie on a circle whatever the visible
 * value: the per-coordinate medians fall inside the circle, a coherent fill
 * near it.
 */
public class NetImputationTest {

    static RandomCutForest circle() {
        RandomCutForest forest = RandomCutForest.builder().dimensions(3).sampleSize(128).numberOfTrees(50)
                .randomSeed(11).build();
        Random random = new Random(3);
        for (int t = 0; t < 2000; t++) {
            double angle = 2 * Math.PI * random.nextDouble();
            forest.update(new float[] { (float) random.nextGaussian(), (float) (5 * Math.cos(angle)),
                    (float) (5 * Math.sin(angle)) });
        }
        return forest;
    }

    static double radius(float[] p) {
        return Math.hypot(p[1], p[2]);
    }

    @Test
    public void theNetFillIsCoherent() {
        RandomCutForest forest = circle();
        int[] missing = { 1, 2 };
        Random random = new Random(5);
        double median = 0, net = 0, energy = 0;
        int trials = 20;
        for (int trial = 0; trial < trials; trial++) {
            float[] q = { (float) random.nextGaussian(), 0, 0 };
            median += radius(forest.imputeMissingValues(q, missing));
            float[] p = forest.imputeMissingValues(q, missing, null, ImputeConfig.of(Combination.NET));
            assertEquals(q[0], p[0], 0, "a visible value is kept");
            net += radius(p);
            energy += radius(forest.imputeMissingValues(q, missing, null, ImputeConfig.of(Combination.ENERGY_NET)));
        }
        median /= trials;
        net /= trials;
        energy /= trials;
        assertTrue(net > 3.5, "net radius " + net);
        assertTrue(energy > 3.5, "energy net radius " + energy);
        assertTrue(net > median + 1, "net radius " + net + ", median radius " + median);
    }

    @Test
    public void theForestKeepsNoCombination() {
        // a combination is passed with the call: the next call without one is the
        // median again
        RandomCutForest forest = circle();
        int[] missing = { 1, 2 };
        float[] q = { 0.5f, 0, 0 };
        float[] median = forest.imputeMissingValues(q, missing);
        forest.imputeMissingValues(q, missing, null, ImputeConfig.of(Combination.TYPICAL));
        forest.imputeMissingValues(q, missing, null, ImputeConfig.of(Combination.NET));
        float[] again = forest.imputeMissingValues(q, missing);
        for (int i = 0; i < median.length; i++) {
            assertEquals(median[i], again[i], 0, "coordinate " + i);
        }
    }
}
