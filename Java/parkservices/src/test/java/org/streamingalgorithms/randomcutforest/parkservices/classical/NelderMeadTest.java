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

package org.streamingalgorithms.randomcutforest.parkservices.classical;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

public class NelderMeadTest {

    @Test
    public void findsTheMinimumOfAQuadraticAndCanBeReused() {
        NelderMead optimizer = new NelderMead(2);
        NelderMead.Objective f = v -> (v[0] - 1) * (v[0] - 1) + 10 * (v[1] + 2) * (v[1] + 2);
        for (int round = 0; round < 2; round++) {
            double[] point = { 0, 0 };
            optimizer.minimize(f, point, 1.0, 1000, 1e-14);
            assertArrayEquals(new double[] { 1, -2 }, point, 1e-4);
        }
    }

    @Test
    public void findsTheMinimumOfTheRosenbrockValley() {
        NelderMead optimizer = new NelderMead(2);
        NelderMead.Objective f = v -> 100 * Math.pow(v[1] - v[0] * v[0], 2) + Math.pow(1 - v[0], 2);
        double[] point = { -1.2, 1 };
        optimizer.minimize(f, point, 0.5, 5000, 1e-16);
        assertArrayEquals(new double[] { 1, 1 }, point, 1e-3);
    }

    @Test
    public void worksInOneAndInThreeDimensions() {
        // exp(x) - 2x is least at log 2; a symmetric objective can stop early, see
        // stopsWhenTheVerticesStraddleASymmetricMinimum
        double[] x = { 3 };
        new NelderMead(1).minimize(v -> Math.exp(v[0]) - 2 * v[0], x, 1.0, 1000, 1e-14);
        assertEquals(Math.log(2), x[0], 1e-4);
        double[] y = { 0, 0, 0 };
        new NelderMead(3).minimize(v -> Math.pow(v[0] - 1, 2) + Math.pow(v[1] - 2, 2) + Math.pow(v[2] + 1, 2), y, 1.0,
                2000, 1e-14);
        assertArrayEquals(new double[] { 1, 2, -1 }, y, 1e-4);
    }

    @Test
    public void neverReturnsAWorsePointThanTheStart() {
        NelderMead optimizer = new NelderMead(2);
        NelderMead.Objective f = v -> Math.sin(3 * v[0]) * Math.cos(2 * v[1]) + 0.01 * (v[0] * v[0] + v[1] * v[1]);
        for (double s = -2; s <= 2; s += 0.5) {
            double[] start = { s, -s };
            double before = f.value(start);
            optimizer.minimize(f, start, 0.3, 20, 1e-12);
            assertTrue(f.value(start) <= before);
        }
    }

    @Test
    public void stopsWhenTheVerticesStraddleASymmetricMinimum() {
        // the documented limitation: from 10 with a step of 1, |x - 3.5| reaches the
        // vertices 3 and 4, whose values agree, and the search stops at one of them
        double[] x = { 10 };
        new NelderMead(1).minimize(v -> Math.abs(v[0] - 3.5), x, 1.0, 1000, 1e-14);
        assertEquals(0.5, Math.abs(x[0] - 3.5), 1e-12);
    }

    @Test
    public void stopsAfterTheIterationBound() {
        int[] calls = { 0 };
        NelderMead.Objective f = v -> {
            calls[0]++;
            return v[0] * v[0] + v[1] * v[1];
        };
        new NelderMead(2).minimize(f, new double[] { 5, 5 }, 1.0, 10, 0);
        // d + 1 at the start, then at most d + 1 per iteration (a shrink)
        assertTrue(calls[0] <= 3 + 10 * 3, "calls " + calls[0]);
    }
}
