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

package org.streamingalgorithms.randomcutforest.summarization;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;

import org.junit.jupiter.api.Test;

public class EpsilonNetTest {

    static void near(float[] expected, float[] actual, double tolerance) {
        assertEquals(expected.length, actual.length);
        for (int j = 0; j < expected.length; j++) {
            assertEquals(expected[j], actual[j], tolerance, "coordinate " + j);
        }
    }

    @Test
    public void theHeavierGroupIsAveraged() {
        float[][] rows = { { 0, 0 }, { 0.2f, 0 }, { 0, 0.2f }, { 10, 10 }, { 10.2f, 10 } };
        double[] weights = { 1, 1, 1, 1, 1 };
        float[] mean = EpsilonNet.heaviestCellMean(rows, weights, 5);
        near(new float[] { 0.2f / 3, 0.2f / 3 }, mean, 1e-6f);
    }

    @Test
    public void weightsDecideTheHeavierGroup() {
        float[][] rows = { { 0, 0 }, { 0.2f, 0 }, { 0, 0.2f }, { 10, 10 }, { 10.2f, 10 } };
        double[] weights = { 1, 1, 1, 4, 4 };
        float[] mean = EpsilonNet.heaviestCellMean(rows, weights, 5);
        near(new float[] { 10.1f, 10 }, mean, 1e-5f);
    }

    @Test
    public void anOutlierIsLeftOut() {
        float[][] rows = { { 1 }, { 1.1f }, { 0.9f }, { 1.05f }, { 50 } };
        double[] weights = { 1, 1, 1, 1, 1 };
        float[] mean = EpsilonNet.heaviestCellMean(rows, weights, 5);
        // the medoid is 1.05 and the radius 0.05, the weighted median distance to it:
        // its cell is 1, 1.05 and 1.1; 0.9 is a cell of its own, and so is 50
        assertEquals(1.05f, mean[0], 1e-5f);
    }

    @Test
    public void identicalRowsAreTheirValue() {
        float[][] rows = { { 3, -2 }, { 3, -2 }, { 3, -2 } };
        float[] mean = EpsilonNet.heaviestCellMean(rows, new double[] { 1, 2, 3 }, 3);
        near(new float[] { 3, -2 }, mean, 0);
    }

    @Test
    public void noWeightNoMean() {
        float[][] rows = { { 1 }, { 2 } };
        assertNull(EpsilonNet.heaviestCellMean(rows, new double[] { 0, 0 }, 2));
        assertNull(EpsilonNet.heaviestCellMean(rows, new double[] { 1, 1 }, 0));
    }
}
