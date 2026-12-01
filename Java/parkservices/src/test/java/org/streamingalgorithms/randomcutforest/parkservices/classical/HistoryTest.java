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

import org.junit.jupiter.api.Test;

public class HistoryTest {

    @Test
    public void readsBackwardsAcrossTheWrap() {
        History h = new History(4);
        for (int t = 0; t < 10; t++) {
            h.add(t);
        }
        assertEquals(10, h.count);
        assertEquals(9, h.back(0), 0);
        assertEquals(6, h.back(3), 0);
    }

    @Test
    public void lastWritesTheNewestValuesOldestFirst() {
        History h = new History(4);
        for (int t = 0; t < 10; t++) {
            h.add(t);
        }
        double[] last = new double[4];
        h.last(3, last);
        assertArrayEquals(new double[] { 7, 8, 9, 0 }, last, 0);
        h.last(4, last);
        assertArrayEquals(new double[] { 6, 7, 8, 9 }, last, 0);
    }

    @Test
    public void beforeItIsFullItReadsWhatItHas() {
        History h = new History(5);
        h.add(1.5);
        h.add(2.5);
        assertEquals(2.5, h.back(0), 0);
        assertEquals(1.5, h.back(1), 0);
        double[] last = new double[2];
        h.last(2, last);
        assertArrayEquals(new double[] { 1.5, 2.5 }, last, 0);
    }
}
