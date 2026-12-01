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

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.Random;

import org.junit.jupiter.api.Test;

public class SeasonalStreamTest {

    @Test
    public void periodicIsTheShapeInNoise() {
        // the formula of the comparisons' harness, value for value
        double[] y = SeasonalStream.periodic(24.0, 500, 1.0, new Random(11));
        Random noise = new Random(11);
        for (int t = 0; t < y.length; t++) {
            double a = 2 * Math.PI * t / 24.0;
            assertEquals(10 + 5 * Math.sin(a) + 2 * Math.sin(2 * a + 1) + noise.nextGaussian(), y[t], 0);
        }
        double[] quiet = SeasonalStream.periodic(24.6, 100, 0, new Random(1));
        for (int t = 0; t < quiet.length; t++) {
            assertEquals(SeasonalStream.shape(2 * Math.PI * t / 24.6), quiet[t], 0);
        }
    }

    @Test
    public void calendarMonthsRestartTheShapeEachMonth() {
        int[] lengths = { 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31 };
        double[] y = SeasonalStream.calendarMonths(800, 1.0, new Random(12));
        Random noise = new Random(12);
        int month = 0, day = 0;
        for (int t = 0; t < y.length; t++) {
            double a = 2 * Math.PI * day / lengths[month];
            assertEquals(10 + 5 * Math.sin(a) + 2 * Math.sin(2 * a + 1) + noise.nextGaussian(), y[t], 0);
            if (++day == lengths[month]) {
                day = 0;
                month = (month + 1) % 12;
            }
        }
        double[] quiet = SeasonalStream.calendarMonths(400, 0, new Random(1));
        assertEquals(SeasonalStream.shape(0), quiet[31], 0); // February 1
        assertEquals(SeasonalStream.shape(0), quiet[365], 0); // the next January 1
    }
}
