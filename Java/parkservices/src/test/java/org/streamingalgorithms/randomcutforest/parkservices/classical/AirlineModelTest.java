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
import static org.streamingalgorithms.randomcutforest.parkservices.classical.ExtrapolatorChecks.M;

import java.util.Random;

import org.junit.jupiter.api.Test;

public class AirlineModelTest {

    @Test
    public void isReadyAfterFourSeasons() {
        AirlineModel f = new AirlineModel(M, 10 * M, M);
        assertEquals("airline SARIMA", f.name());
        for (int t = 0; t < 4 * M - 1; t++) {
            f.update(ExtrapolatorChecks.trendAndSeason(t));
            assertFalse(f.ready());
        }
        f.update(ExtrapolatorChecks.trendAndSeason(4 * M - 1));
        assertTrue(f.ready());
    }

    @Test
    public void projectsATrendAndASeasonExactly() {
        // (1 - B)(1 - B^m) removes a linear trend and a season, whatever the season
        int n = 10 * M + 5;
        double[] p = ExtrapolatorChecks.feed(new AirlineModel(M, 10 * M, M), ExtrapolatorChecks::trendAndSeason, n);
        ExtrapolatorChecks.assertFuture(p, ExtrapolatorChecks::trendAndSeason, n, 1e-6);
    }

    @Test
    public void theBoundMapsOntoTheOpenIntervalAndBack() {
        for (double x : new double[] { -0.98, -0.5, 0, 0.3, 0.97 }) {
            assertEquals(x, AirlineModel.bound(AirlineModel.unbound(x)), 1e-12);
        }
        assertTrue(Math.abs(AirlineModel.bound(50)) <= 0.99);
        assertTrue(Math.abs(AirlineModel.bound(-50)) <= 0.99);
    }

    @Test
    public void recoversTheParametersOfASimulatedAirlineProcess() {
        // (1 - B)(1 - B^m) y = (1 - 0.5 B)(1 - 0.7 B^m) e, with m = 12, fitted on a
        // long window; the conditional sum of squares is consistent
        int m = 12, n = 3000;
        double theta = -0.5, seasonal = -0.7;
        Random random = new Random(42);
        double[] e = new double[n], y = new double[n];
        for (int t = 0; t < n; t++) {
            e[t] = random.nextGaussian();
            double w = e[t] + ((t >= 1) ? theta * e[t - 1] : 0) + ((t >= m) ? seasonal * e[t - m] : 0)
                    + ((t >= m + 1) ? theta * seasonal * e[t - m - 1] : 0);
            y[t] = w + ((t >= 1) ? y[t - 1] : 0) + ((t >= m) ? y[t - m] : 0) - ((t >= m + 1) ? y[t - m - 1] : 0);
        }
        AirlineModel f = new AirlineModel(m, 2400, 100);
        for (double v : y) {
            f.update(v);
        }
        assertEquals(theta, f.getTheta(), 0.06);
        assertEquals(seasonal, f.getSeasonalTheta(), 0.06);
    }

    @Test
    public void refitsDoNotStayAtTheCornerAfterSpikes() {
        // a fixed season plus white noise is over-differenced, and its fit is near
        // theta = Theta = -1; from the previous parameters alone, 7 of these 25
        // streams stay at the corner and end at an RMSE of 4.6 to 26
        for (long seed = 1; seed <= 25; seed++) {
            double rmse = ExtrapolatorChecks.spikedOneStepRmse(new AirlineModel(24, 240, 24), seed);
            assertTrue(rmse < 3, "seed " + seed + ": " + rmse);
        }
    }

    @Test
    public void projectionsAreConsistentAndTwinsAgree() {
        double[] y = ExtrapolatorChecks.noisy(30 * M, 1, 23);
        ExtrapolatorChecks.assertProjectionsConsistent(new AirlineModel(M, 10 * M, M), y);
        ExtrapolatorChecks.assertTwinsAgree(() -> new AirlineModel(M, 10 * M, M), y);
        ExtrapolatorChecks.assertStaysReady(new AirlineModel(M, 10 * M, M), y);
    }

    @Test
    public void rejectsWindowsItCannotFit() {
        assertThrows(IllegalArgumentException.class, () -> new AirlineModel(0, 10, 1));
        assertThrows(IllegalArgumentException.class, () -> new AirlineModel(M, 2 * M + 1, M));
        assertThrows(IllegalArgumentException.class, () -> new AirlineModel(M, 10 * M, 0));
    }

    @Test
    public void longerHorizonsThanBeforeGrowTheBuffers() {
        AirlineModel f = new AirlineModel(M, 10 * M, M);
        for (double v : ExtrapolatorChecks.noisy(10 * M, 1, 2)) {
            f.update(v);
        }
        double[] shortFirst = f.extrapolate(2);
        double[] longer = f.extrapolate(5 * H);
        assertEquals(5 * H, longer.length);
        assertEquals(shortFirst[0], longer[0], 0);
        assertEquals(shortFirst[1], longer[1], 0);
    }
}
