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

package org.streamingalgorithms.randomcutforest.parkservices.calibration;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.Test;
import org.streamingalgorithms.randomcutforest.returntypes.RangeVector;

public class QuantileErrorHandlerTest {

    @Test
    public void builderChecksItsArguments() {
        assertThrows(IllegalArgumentException.class, () -> QuantileErrorHandler.builder().build());
        assertThrows(IllegalArgumentException.class,
                () -> QuantileErrorHandler.builder().forecastHorizon(2).inputLength(0).build());
        assertThrows(IllegalArgumentException.class,
                () -> QuantileErrorHandler.builder().forecastHorizon(2).lowerProbability(0).build());
        assertThrows(IllegalArgumentException.class, () -> QuantileErrorHandler.builder().forecastHorizon(2)
                .lowerProbability(0.5).upperProbability(0.5).build());
        assertThrows(IllegalArgumentException.class,
                () -> QuantileErrorHandler.builder().forecastHorizon(2).adaptationRate(-0.1).build());
        assertThrows(IllegalArgumentException.class,
                () -> QuantileErrorHandler.builder().forecastHorizon(2).errorHorizon(10).minimumErrors(11).build());
        QuantileErrorHandler handler = QuantileErrorHandler.builder().forecastHorizon(2).build();
        assertThrows(IllegalArgumentException.class, () -> handler.issue(new float[3]));
        assertThrows(IllegalArgumentException.class, () -> handler.update(new float[2], true));
        assertThrows(IllegalArgumentException.class,
                () -> handler.issue(new float[2], new float[] { 1, 0 }, new RangeVector(2)));
    }

    // errors 1 .. 100 in a shuffled order, against projections of 0
    static QuantileErrorHandler hundredErrors(boolean shift) {
        QuantileErrorHandler handler = QuantileErrorHandler.builder().forecastHorizon(1).errorHorizon(100)
                .shiftToMedian(shift).build();
        List<Integer> order = new ArrayList<>();
        for (int i = 1; i <= 100; i++) {
            order.add(i);
        }
        Collections.shuffle(order, new Random(3));
        handler.issue(new float[] { 0 });
        for (int e : order) {
            handler.update(e);
            handler.issue(new float[] { 0 });
        }
        return handler;
    }

    @Test
    public void bandsAreTheQuantilesOfTheErrors() {
        QuantileErrorHandler handler = hundredErrors(false);
        assertEquals(100, handler.getErrorCount(0, 0));
        assertEquals(10.9, handler.quantile(0, 0, 0.1), 1e-5);
        assertEquals(50.5, handler.quantile(0, 0, 0.5), 1e-5);
        assertEquals(90.1, handler.quantile(0, 0, 0.9), 1e-5);
        assertEquals(1, handler.quantile(0, 0, 0), 1e-6);
        assertEquals(100, handler.quantile(0, 0, 1), 1e-6);
        RangeVector band = new RangeVector(1);
        handler.issue(new float[] { 5 }, null, band);
        // the projection is kept, and the band is stretched to hold it
        assertEquals(5, band.values[0], 1e-6);
        assertEquals(5, band.lower[0], 1e-6);
        assertEquals(95.1, band.upper[0], 1e-4);
    }

    @Test
    public void theMedianShiftMovesThePointAndNotTheBand() {
        QuantileErrorHandler handler = hundredErrors(true);
        RangeVector band = new RangeVector(1);
        handler.issue(new float[] { 5 }, null, band);
        assertEquals(55.5, band.values[0], 1e-4);
        assertEquals(15.9, band.lower[0], 1e-4);
        assertEquals(95.1, band.upper[0], 1e-4);
    }

    @Test
    public void theOldestErrorLeavesAFullWindow() {
        QuantileErrorHandler handler = hundredErrors(false);
        for (int i = 1; i <= 50; i++) {
            handler.update(1000 + i);
            handler.issue(new float[] { 0 });
        }
        // 50 of the first errors are left, then 1001 .. 1050
        assertEquals(100, handler.getErrorCount(0, 0));
        assertEquals(1050, handler.quantile(0, 0, 1), 1e-6);
        for (int i = 51; i <= 100; i++) {
            handler.update(1000 + i);
            handler.issue(new float[] { 0 });
        }
        assertEquals(1001, handler.quantile(0, 0, 0), 1e-6);
        assertEquals(1100, handler.quantile(0, 0, 1), 1e-6);
        assertEquals(1050.5, handler.quantile(0, 0, 0.5), 1e-4);
    }

    // the actual at time t is t; the projection of step k made at t is t + k + 1
    // + 10 (k + 1), wrong by 10 (k + 1)
    @Test
    public void eachStepIsSettledAgainstItsOwnActual() {
        int H = 3;
        QuantileErrorHandler handler = QuantileErrorHandler.builder().forecastHorizon(H).errorHorizon(50)
                .minimumErrors(10).shiftToMedian(true).build();
        RangeVector band = new RangeVector(H);
        for (int t = 0; t < 100; t++) {
            handler.update(t);
            float[] projection = new float[H];
            for (int k = 0; k < H; k++) {
                projection[k] = t + k + 1 + 10 * (k + 1);
            }
            handler.issue(projection, null, band);
            if (t >= 20) {
                for (int k = 0; k < H; k++) {
                    assertTrue(handler.isCalibrated(k, 0));
                    assertEquals(-10.0 * (k + 1), handler.quantile(k, 0, 0.5), 1e-6);
                    assertEquals(t + k + 1, band.values[k], 1e-4);
                }
            }
        }
        // step k first settles after k + 1 issues
        QuantileErrorHandler fresh = QuantileErrorHandler.builder().forecastHorizon(H).build();
        fresh.issue(new float[H]);
        fresh.update(0);
        assertEquals(1, fresh.getErrorCount(0, 0));
        assertEquals(0, fresh.getErrorCount(1, 0));
        assertEquals(0, fresh.getErrorCount(2, 0));
    }

    @Test
    public void anExcludedActualSettlesNothing() {
        QuantileErrorHandler handler = hundredErrors(false);
        double low = handler.quantile(0, 0, 0.1);
        for (int i = 0; i < 10; i++) {
            handler.update(new float[] { 1e6f }, false);
            handler.issue(new float[] { 0 });
        }
        assertEquals(low, handler.quantile(0, 0, 0.1), 1e-9);
        assertEquals(100, handler.quantile(0, 0, 1), 1e-6);
        handler.update(new float[] { Float.NaN }, true);
        assertEquals(100, handler.quantile(0, 0, 1), 1e-6);
    }

    @Test
    public void uncalibratedBandsHaveNoWidth() {
        QuantileErrorHandler handler = QuantileErrorHandler.builder().forecastHorizon(1).minimumErrors(5).build();
        RangeVector band = new RangeVector(1);
        handler.issue(new float[] { 2 }, null, band);
        for (int i = 0; i < 4; i++) {
            handler.update(i);
            handler.issue(new float[] { 2 }, null, band);
            assertFalse(handler.isCalibrated(0, 0));
            assertEquals(band.lower[0], band.upper[0]);
        }
        handler.update(10);
        handler.issue(new float[] { 2 }, null, band);
        assertTrue(handler.isCalibrated(0, 0));
        assertTrue(band.upper[0] > band.lower[0]);
    }

    @Test
    public void scaledErrorsGiveScaledBands() {
        QuantileErrorHandler handler = QuantileErrorHandler.builder().forecastHorizon(1).errorHorizon(100)
                .shiftToMedian(true).build();
        float[] two = { 2 };
        RangeVector band = new RangeVector(1);
        handler.issue(new float[] { 0 }, two, band);
        for (int i = 1; i <= 100; i++) {
            handler.update(2 * i);
            handler.issue(new float[] { 0 }, two, band);
        }
        // the windows hold error / scale: 1 .. 100
        assertEquals(10.9, handler.quantile(0, 0, 0.1), 1e-5);
        handler.issue(new float[] { 0 }, new float[] { 3 }, band);
        assertEquals(3 * 50.5, band.values[0], 1e-4);
        assertEquals(3 * 10.9, band.lower[0], 1e-4);
        assertEquals(3 * 90.1, band.upper[0], 1e-4);
    }

    @Test
    public void fixedLevelsMissAtTheirRates() {
        QuantileErrorHandler handler = QuantileErrorHandler.builder().forecastHorizon(2).build();
        Random random = new Random(7);
        handler.issue(new float[2]);
        for (int t = 0; t < 20000; t++) {
            handler.update(random.nextGaussian());
            handler.issue(new float[2]);
        }
        for (int k = 0; k < 2; k++) {
            assertEquals(0.1, handler.getMissRateBelow(k, 0), 0.02);
            assertEquals(0.1, handler.getMissRateAbove(k, 0), 0.02);
        }
    }

    // the errors grow threefold half way through; the adapted levels keep each
    // side's misses near its probability
    @Test
    public void adaptedLevelsFollowAChangeOfScale() {
        QuantileErrorHandler adapted = QuantileErrorHandler.builder().forecastHorizon(1).lowerProbability(0.05)
                .upperProbability(0.05).adaptationRate(0.01).build();
        Random random = new Random(11);
        adapted.issue(new float[1]);
        for (int t = 0; t < 40000; t++) {
            double e = ((t < 20000) ? 1 : 3) * random.nextGaussian();
            adapted.update(e);
            adapted.issue(new float[1]);
        }
        assertEquals(0.05, adapted.getMissRateBelow(0, 0), 0.02);
        assertEquals(0.05, adapted.getMissRateAbove(0, 0), 0.02);
        double[] levels = adapted.getLevels(0, 0);
        assertTrue(levels[0] >= 0 && levels[0] < levels[1] && levels[1] <= 1);
    }

    @Test
    public void coordinatesAreKeptApart() {
        QuantileErrorHandler handler = QuantileErrorHandler.builder().inputLength(2).forecastHorizon(2).errorHorizon(20)
                .minimumErrors(5).build();
        RangeVector band = new RangeVector(4);
        handler.issue(new float[4], null, band);
        for (int t = 0; t < 30; t++) {
            handler.update(new float[] { 1, -1 }, true);
            handler.issue(new float[4], null, band);
        }
        // index = step * inputLength + coordinate
        assertArrayEquals(new float[] { 1, -1, 1, -1 },
                new float[] { (float) handler.quantile(0, 0, 0.5), (float) handler.quantile(0, 1, 0.5),
                        (float) handler.quantile(1, 0, 0.5), (float) handler.quantile(1, 1, 0.5) },
                1e-6f);
        assertEquals(1, band.upper[0], 1e-6);
        assertEquals(0, band.lower[0], 1e-6);
        assertEquals(0, band.upper[1], 1e-6);
        assertEquals(-1, band.lower[1], 1e-6);
    }
}
