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
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;

import org.junit.jupiter.api.Test;
import org.streamingalgorithms.randomcutforest.RandomCutForest;
import org.streamingalgorithms.randomcutforest.interpolation.ReferenceSums;
import org.streamingalgorithms.randomcutforest.returntypes.Escape;

public class TreeReferenceSumsTest {

    private static RandomCutForest forest(boolean sequences) {
        RandomCutForest forest = RandomCutForest.builder().dimensions(3).numberOfTrees(10).sampleSize(64).randomSeed(5)
                .storeSequenceIndexesEnabled(sequences).build();
        Random random = new Random(7);
        for (int i = 0; i < 500; i++) {
            forest.update(new float[] { (float) random.nextGaussian(), (float) random.nextGaussian(),
                    (float) random.nextGaussian() });
        }
        return forest;
    }

    @Test
    public void aWideScaleWeighsEveryStoredCopyOnce() {
        RandomCutForest forest = forest(true);
        // affinities exp(-R/h) are 1 to within 1e-9 at this scale, so the row counts
        // the
        // references of each tree: its whole sample
        ReferenceSums sums = TreeReferenceSums.build(forest, 2, 1e12, false, (sequence, into) -> {
            into[0] = 1;
            into[1] = sequence;
            return true;
        });
        Escape escape = forest.getEscape(new float[][] { { 9, 9, 9 } }, sums).get(0);
        assertEquals(64, escape.getRow(0), 1e-6);
        // the stored copies are the last 64 updates or older ones the sampler kept
        assertTrue(escape.getRow(1) / escape.getRow(0) > 0);
    }

    @Test
    public void copiesWithoutColumnsAreNotReferences() {
        RandomCutForest forest = forest(true);
        ReferenceSums sums = TreeReferenceSums.build(forest, 1, 1e12, true, (sequence, into) -> {
            into[0] = 1;
            return sequence % 2 == 0;
        });
        Escape escape = forest.getEscape(new float[][] { { 0, 0, 0 } }, sums).get(0);
        assertTrue(escape.getRow(0) > 0 && escape.getRow(0) < 64);
    }

    @Test
    public void theTreesMustKeepSequenceIndexes() {
        RandomCutForest forest = forest(false);
        assertThrows(IllegalStateException.class,
                () -> TreeReferenceSums.build(forest, 1, 1.0, true, (sequence, into) -> true));
    }

    @Test
    public void medianRootRangeIsPositive() {
        assertTrue(TreeReferenceSums.medianRootRange(forest(true)) > 0);
    }
}