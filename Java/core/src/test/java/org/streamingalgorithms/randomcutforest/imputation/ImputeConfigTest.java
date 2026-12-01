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

package org.streamingalgorithms.randomcutforest.imputation;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Arrays;
import java.util.Random;

import org.junit.jupiter.api.Test;
import org.streamingalgorithms.randomcutforest.imputation.ImputeConfig.Combination;
import org.streamingalgorithms.randomcutforest.returntypes.RangeVector;
import org.streamingalgorithms.randomcutforest.returntypes.SampleSummary;

public class ImputeConfigTest {

    @Test
    public void theDefaultIsTheMedian() {
        assertEquals(Combination.MEDIAN, ImputeConfig.DEFAULT.getCombination());
        assertTrue(ImputeConfig.DEFAULT.isMedian());
        assertSame(ImputeConfig.DEFAULT, ImputeConfig.of(Combination.MEDIAN));
        for (Combination c : Combination.values()) {
            ImputeConfig config = ImputeConfig.of(c);
            assertEquals(c, config.getCombination());
            assertEquals(c == Combination.MEDIAN, config.isMedian());
            assertEquals(new ImputeConfig(c), config);
            assertEquals(new ImputeConfig(c).hashCode(), config.hashCode());
        }
        assertNotEquals(ImputeConfig.DEFAULT, ImputeConfig.of(Combination.NET));
        assertThrows(IllegalArgumentException.class, () -> new ImputeConfig(null));
    }

    // the picks as the summary makes them: the sorted values, each of weight one,
    // and the first whose running weight reaches the target
    private static float[] reference(float[] values, int n, double percentile) {
        float[] sorted = Arrays.copyOf(values, n);
        Arrays.sort(sorted);
        double[] targets = { n * (1.0 - percentile), n / 2.0, n * percentile };
        float[] out = new float[3];
        for (int p = 0; p < 3; p++) {
            double cumulative = 0;
            out[p] = sorted[n - 1];
            for (int t = 0; t < n; t++) {
                cumulative += 1.0f;
                if (cumulative >= targets[p]) {
                    out[p] = sorted[t];
                    break;
                }
            }
        }
        return out;
    }

    @Test
    public void theQuantilesArePickedAsTheSummaryPicksThem() {
        Random random = new Random(7);
        long[] keys = new long[100];
        float[] out = new float[3];
        float[] ones = new float[100];
        Arrays.fill(ones, 1f);
        float[] old = new float[3];
        for (int trial = 0; trial < 2000; trial++) {
            int n = 1 + random.nextInt(100);
            float[] values = new float[n];
            for (int k = 0; k < n; k++) {
                // ties and signed zeros as well as spread values
                values[k] = (random.nextInt(4) == 0) ? (random.nextBoolean() ? 0.0f : -0.0f)
                        : (float) Math.round(random.nextGaussian() * 4) / 2;
            }
            double percentile = (trial % 3 == 0) ? SampleSummary.DEFAULT_PERCENTILE : 0.5 + 0.49 * random.nextDouble();
            ImputeConfig.quantiles(values, n, percentile, keys, out);
            assertArrayEquals(reference(values, n, percentile), out);
            SampleSummary.pickUnitWeights(values, n, percentile, keys, ones, old);
            assertArrayEquals(out, old);
            assertTrue(out[0] <= out[1] && out[1] <= out[2]);
        }
    }

    @Test
    public void theQuantilesRefuseValuesThatAreNotFinite() {
        long[] keys = new long[3];
        float[] out = new float[3];
        assertThrows(IllegalArgumentException.class,
                () -> ImputeConfig.quantiles(new float[] { 1, Float.NaN, 2 }, 3, 0.9, keys, out));
        assertThrows(IllegalArgumentException.class,
                () -> ImputeConfig.quantiles(new float[] { 1, Float.POSITIVE_INFINITY }, 2, 0.9, keys, out));
        assertThrows(IllegalArgumentException.class, () -> ImputeConfig.quantiles(new float[0], 0, 0.9, keys, out));
    }

    @Test
    public void aBlockIsCopiedIntoTheQueryAndTheRanges() {
        float[] values = { 1, 2, 3, 4 };
        float[] lower = { -1, -2, -3, -4 };
        float[] upper = { 10, 20, 30, 40 };
        float[] query = new float[6];
        RangeVector result = new RangeVector(5);
        ImputeConfig.copyBlock(values, lower, upper, 1, 2, query, 4, result, 3);
        assertArrayEquals(new float[] { 0, 0, 0, 0, 2, 3 }, query);
        assertArrayEquals(new float[] { 0, 0, 0, 2, 3 }, result.values);
        assertArrayEquals(new float[] { 0, 0, 0, -2, -3 }, result.lower);
        assertArrayEquals(new float[] { 0, 0, 0, 20, 30 }, result.upper);
    }

    @Test
    public void theTypicalReadingIsTheHeaviestRepresentative() {
        SampleSummary summary = new SampleSummary(2);
        summary.summaryPoints = new float[][] { { 1, 1 }, { 2, 2 }, { 3, 3 } };
        summary.relativeWeight = new float[] { 0.2f, 0.5f, 0.3f };
        assertArrayEquals(new float[] { 2, 2 }, ImputeConfig.typical(summary));
        summary.summaryPoints = new float[0][];
        assertNull(ImputeConfig.typical(summary));
        summary.summaryPoints = null;
        assertNull(ImputeConfig.typical(summary));
        assertFalse(ImputeConfig.of(Combination.TYPICAL).isMedian());
    }
}
