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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Arrays;
import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.Test;
import org.streamingalgorithms.randomcutforest.imputation.ConditionalSampleSummarizer;
import org.streamingalgorithms.randomcutforest.imputation.ImputeConfig;
import org.streamingalgorithms.randomcutforest.imputation.ImputeConfig.Combination;
import org.streamingalgorithms.randomcutforest.returntypes.ConditionalTreeSample;
import org.streamingalgorithms.randomcutforest.returntypes.RangeVector;

/**
 * The combinations of {@link ImputeConfig} as the forest's imputation and
 * extrapolation apply them.
 */
public class RandomCutForestImputeConfigTest {

    private static final int BLOCK = 2;
    private static final int SHINGLE = 6;
    private static final int DIMENSIONS = BLOCK * SHINGLE;

    private static RandomCutForest forest(boolean internal, boolean rotation, boolean parallel) {
        RandomCutForest.Builder<?> builder = RandomCutForest.builder().dimensions(DIMENSIONS).shingleSize(SHINGLE)
                .numberOfTrees(30).sampleSize(64).randomSeed(17).internalShinglingEnabled(internal)
                .internalRotationEnabled(rotation).parallelExecutionEnabled(parallel);
        if (parallel) {
            builder.threadPoolSize(2);
        }
        return builder.build();
    }

    // a noisy two-coordinate cycle; with internal shingling the forest is given the
    // blocks, otherwise the shingles; returns the last shingle
    private static float[] feed(RandomCutForest forest, int steps) {
        Random random = new Random(5);
        float[] shingle = new float[DIMENSIONS];
        for (int t = 0; t < steps; t++) {
            float[] block = new float[BLOCK];
            for (int j = 0; j < BLOCK; j++) {
                block[j] = (float) (10 * Math.sin(t / 7.0 + j) + random.nextGaussian());
            }
            System.arraycopy(shingle, BLOCK, shingle, 0, DIMENSIONS - BLOCK);
            System.arraycopy(block, 0, shingle, DIMENSIONS - BLOCK, BLOCK);
            forest.update(forest.isInternalShinglingEnabled() ? block : shingle.clone());
        }
        return forest.isInternalShinglingEnabled() ? forest.lastShingledPoint() : shingle;
    }

    private static void assertSameRanges(RangeVector expected, RangeVector actual) {
        assertArrayEquals(expected.values, actual.values);
        assertArrayEquals(expected.lower, actual.lower);
        assertArrayEquals(expected.upper, actual.upper);
    }

    @Test
    public void theOverloadsWithoutAConfigurationAreTheDefault() {
        for (boolean internal : new boolean[] { true, false }) {
            RandomCutForest forest = forest(internal, false, false);
            float[] query = feed(forest, 300);
            for (boolean cyclic : new boolean[] { false, true }) {
                for (double centrality : new double[] { 1.0, 0.4 }) {
                    RangeVector plain = forest.extrapolateWithRanges(query, 5, BLOCK, cyclic, cyclic ? 2 : 0,
                            centrality);
                    RangeVector configured = forest.extrapolateWithRanges(query, 5, BLOCK, cyclic, cyclic ? 2 : 0,
                            centrality, ImputeConfig.DEFAULT);
                    assertSameRanges(plain, configured);
                }
            }
            int[] missing = { 1, DIMENSIONS - 1 };
            float[] imputed = forest.imputeMissingValues(query, missing);
            assertArrayEquals(imputed, forest.imputeMissingValues(query, missing, null, ImputeConfig.DEFAULT));
            float[] buffer = new float[DIMENSIONS];
            assertSame(buffer, forest.imputeMissingValues(query, missing, buffer, ImputeConfig.DEFAULT));
            assertArrayEquals(imputed, buffer);
        }
    }

    @Test
    public void theMedianIsTheSameOnEveryPath() {
        // the sequential forest reads the median from the leaves its walks settle on;
        // with multiRead and with parallel execution it is read from the summary
        RandomCutForest sequential = forest(true, false, false);
        RandomCutForest parallel = forest(true, false, true);
        float[] query = feed(sequential, 300);
        assertArrayEquals(query, feed(parallel, 300));
        for (boolean cyclic : new boolean[] { false, true }) {
            RangeVector reused = sequential.extrapolateWithRanges(query, 6, BLOCK, cyclic, cyclic ? 4 : 0, 1.0);
            sequential.setMultiRead(true);
            RangeVector summarized = sequential.extrapolateWithRanges(query, 6, BLOCK, cyclic, cyclic ? 4 : 0, 1.0);
            sequential.setMultiRead(false);
            assertSameRanges(reused, summarized);
            assertSameRanges(reused, parallel.extrapolateWithRanges(query, 6, BLOCK, cyclic, cyclic ? 4 : 0, 1.0));
        }
        int[] missing = { 0, 5, DIMENSIONS - 2 };
        float[] reused = sequential.imputeMissingValues(query, missing);
        sequential.setMultiRead(true);
        assertArrayEquals(reused, sequential.imputeMissingValues(query, missing));
        sequential.setMultiRead(false);
        assertArrayEquals(reused, parallel.imputeMissingValues(query, missing));
    }

    @Test
    public void eachCombinationFillsAsItsCompletionReads() {
        RandomCutForest forest = forest(false, false, false);
        float[] query = feed(forest, 300);
        int[] missing = { 3, DIMENSIONS - 1 };
        for (Combination combination : Combination.values()) {
            // the completion the configuration names, built from the forest's own field
            ConditionalSampleSummarizer summarizer = new ConditionalSampleSummarizer(missing, query, 1.0, false, 1, 0,
                    1, forest.stateCoordinator.getStore());
            List<ConditionalTreeSample> field = forest.getConditionalField(query, missing, 1.0);
            float[] expected = ImputeConfig.complete(combination, summarizer, field).values;
            float[] imputed = forest.imputeMissingValues(query, missing, null, ImputeConfig.of(combination));
            for (int i : missing) {
                assertTrue(expected[i] == imputed[i], combination + " at " + i);
            }
            for (int i = 0; i < DIMENSIONS; i++) {
                if (i != missing[0] && i != missing[1]) {
                    // NET and ENERGY_NET average the rows, whose known values are the query's
                    assertEquals(query[i], imputed[i], 1e-5f * (1 + Math.abs(query[i])), "known value " + i);
                }
            }
        }
    }

    @Test
    public void theCombinationsDifferFromTheMedian() {
        RandomCutForest forest = forest(true, false, false);
        float[] query = feed(forest, 400);
        RangeVector median = forest.extrapolateWithRanges(query, 8, BLOCK, false, 0, 1.0);
        for (Combination combination : new Combination[] { Combination.TYPICAL, Combination.NET,
                Combination.ENERGY_NET }) {
            RangeVector other = forest.extrapolateWithRanges(query, 8, BLOCK, false, 0, 1.0,
                    ImputeConfig.of(combination));
            assertFalse(Arrays.equals(median.values, other.values), combination + " reads the median");
            for (int i = 0; i < other.values.length; i++) {
                assertTrue(Float.isFinite(other.values[i]));
                assertTrue(other.lower[i] <= other.upper[i]);
            }
        }
    }

    @Test
    public void aCombinationDoesNotStayWithTheForest() {
        RandomCutForest forest = forest(true, false, false);
        float[] query = feed(forest, 300);
        RangeVector before = forest.extrapolateWithRanges(query, 5, BLOCK, false, 0, 1.0);
        forest.extrapolateWithRanges(query, 5, BLOCK, false, 0, 1.0, ImputeConfig.of(Combination.NET));
        forest.imputeMissingValues(query, new int[] { 2 }, null, ImputeConfig.of(Combination.TYPICAL));
        assertSameRanges(before, forest.extrapolateWithRanges(query, 5, BLOCK, false, 0, 1.0));
    }

    @Test
    public void rotatedAndCyclicShinglesAreFilledInPlace() {
        RandomCutForest forest = forest(true, true, false);
        float[] query = feed(forest, 300);
        for (Combination combination : Combination.values()) {
            // blocks at coordinates 2, 6, 10 (wrapping to 0 and 1) and 2 again
            RangeVector wrapped = forest.extrapolateWithRanges(query, 4, BLOCK * 2, true, 2, 1.0,
                    ImputeConfig.of(combination));
            for (int i = 0; i < wrapped.values.length; i++) {
                assertTrue(Float.isFinite(wrapped.values[i]), combination + " at " + i);
            }
        }
    }

    @Test
    public void aForestThatIsNotReadyFillsZeros() {
        RandomCutForest forest = forest(true, false, false);
        float[] query = new float[DIMENSIONS];
        Arrays.fill(query, 3f);
        for (Combination combination : Combination.values()) {
            RangeVector forecast = forest.extrapolateWithRanges(query, 3, BLOCK, false, 0, 1.0,
                    ImputeConfig.of(combination));
            assertArrayEquals(new float[3 * BLOCK], forecast.values);
        }
    }

    @Test
    public void aConfigurationIsRequired() {
        RandomCutForest forest = forest(true, false, false);
        float[] query = feed(forest, 100);
        assertThrows(NullPointerException.class,
                () -> forest.extrapolateWithRanges(query, 2, BLOCK, false, 0, 1.0, null));
        assertThrows(NullPointerException.class, () -> forest.imputeMissingValues(query, new int[] { 1 }, null, null));
    }
}
