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
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.streamingalgorithms.randomcutforest.parkservices.classical.ExtrapolatorChecks.H;

import java.util.function.IntToDoubleFunction;

import org.junit.jupiter.api.Test;

public class ProphetFormTest {

    static ProphetForm daily() {
        return new ProphetForm(new double[] { 24 }, new int[] { 3 }, 240, 24);
    }

    @Test
    public void recoversAConstantOnceItHasTheLongestPeriodTwice() {
        // ready at max(3 x 24, 2 x 24) = 72 values
        ProphetForm f = daily();
        assertEquals("Prophet form", f.name());
        for (int t = 0; t < 71; t++) {
            f.update(7);
            assertFalse(f.ready());
        }
        f.update(7);
        assertTrue(f.ready());
        for (double v : f.extrapolate(H)) {
            assertEquals(7, v, 1e-4);
        }
    }

    @Test
    public void recoversADeclaredSinusoid() {
        IntToDoubleFunction y = t -> 10 * Math.sin(2 * Math.PI * t / 24);
        int n = 240;
        ExtrapolatorChecks.assertFuture(ExtrapolatorChecks.feed(daily(), y, n), y, n, 0.5);
    }

    @Test
    public void recoversTwoDeclaredSeasonalities() {
        IntToDoubleFunction y = t -> 20 + 4 * Math.sin(2 * Math.PI * t / 24) + 2 * Math.cos(2 * Math.PI * t / 168);
        int n = 4 * 168;
        ProphetForm f = new ProphetForm(new double[] { 24, 168 }, new int[] { 3, 3 }, n, 24);
        ExtrapolatorChecks.assertFuture(ExtrapolatorChecks.feed(f, y, n), y, n, 0.5);
    }

    @Test
    public void extendsALinearTrend() {
        IntToDoubleFunction y = t -> 100 + 0.2 * t + 3 * Math.sin(2 * Math.PI * t / 24);
        int n = 240;
        ExtrapolatorChecks.assertFuture(ExtrapolatorChecks.feed(daily(), y, n), y, n, 0.5);
    }

    @Test
    public void scalesWithItsInput() {
        IntToDoubleFunction y = t -> 20 + 0.05 * t + 3 * Math.sin(2 * Math.PI * t / 24) + Math.cos(t);
        int n = 240;
        double[] once = ExtrapolatorChecks.feed(daily(), y, n);
        double[] thrice = ExtrapolatorChecks.feed(daily(), t -> 3 * y.applyAsDouble(t), n);
        for (int h = 0; h < H; h++) {
            assertEquals(3 * once[h], thrice[h], 1e-5 * Math.abs(3 * once[h]));
        }
    }

    @Test
    public void keepsItsOwnCopiesOfThePeriodsAndOrders() {
        double[] periods = { 24 };
        int[] orders = { 3 };
        ProphetForm f = new ProphetForm(periods, orders, 240, 24);
        periods[0] = 7;
        orders[0] = 1;
        IntToDoubleFunction y = t -> 10 * Math.sin(2 * Math.PI * t / 24);
        ExtrapolatorChecks.assertFuture(ExtrapolatorChecks.feed(f, y, 240), y, 240, 0.5);
    }

    @Test
    public void projectionsAreConsistentAndTwinsAgree() {
        double[] y = ExtrapolatorChecks.noisy(480, 1, 29);
        ExtrapolatorChecks.assertProjectionsConsistent(daily(), y);
        ExtrapolatorChecks.assertTwinsAgree(ProphetFormTest::daily, y);
        ExtrapolatorChecks.assertStaysReady(daily(), y);
    }

    @Test
    public void rejectsInconsistentSettings() {
        assertThrows(IllegalArgumentException.class,
                () -> new ProphetForm(new double[] { 24 }, new int[] { 3, 2 }, 240, 24));
        assertThrows(IllegalArgumentException.class,
                () -> new ProphetForm(new double[] { 0 }, new int[] { 3 }, 240, 24));
        assertThrows(IllegalArgumentException.class,
                () -> new ProphetForm(new double[] { 24 }, new int[] { -1 }, 240, 24));
        assertThrows(IllegalArgumentException.class,
                () -> new ProphetForm(new double[] { 24 }, new int[] { 3 }, 1, 24));
        assertThrows(IllegalArgumentException.class,
                () -> new ProphetForm(new double[] { 24 }, new int[] { 3 }, 240, 0));
    }
}
